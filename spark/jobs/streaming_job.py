import json

from datetime import datetime, timezone

import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark.jobs.config import (
    get_config,
    create_checkpoint_directory
)

from spark.jobs.kafka_reader import read_kafka_stream

from spark.jobs.event_parser import (
    build_event_schema,
    parse_events
)

from spark.jobs.event_validator import validate_events

from spark.jobs.feature_builder import prepare_model_features

from spark.jobs.model_loader import load_model

from spark.jobs.prediction_writer import (
    write_json_records
)


def classify_risk(probability, config):

    if probability < config["low_threshold"]:
        return "LOW"

    if probability < config["high_threshold"]:
        return "MEDIUM"

    return "HIGH"


def main():

    # --------------------------------------------------
    # 1. Load configuration
    # --------------------------------------------------

    config = get_config()

    create_checkpoint_directory(config)

    # --------------------------------------------------
    # 2. Load MLflow model once
    # --------------------------------------------------

    (
        model,
        feature_names,
        positive_class_index,
        model_uri,
        signature
    ) = load_model(config)

    # --------------------------------------------------
    # 3. Start Spark
    # --------------------------------------------------

    spark = (
        SparkSession.builder

        .appName("ContinuousCreditScoring")

        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    # --------------------------------------------------
    # 4. Build event schema
    # --------------------------------------------------

    event_schema = build_event_schema(
        feature_names,
        signature
    )

    # --------------------------------------------------
    # 5. Read Kafka events
    # --------------------------------------------------

    kafka_stream = read_kafka_stream(
        spark,
        config
    )

    # --------------------------------------------------
    # 6. Parse JSON events
    # --------------------------------------------------

    parsed_events = parse_events(
        kafka_stream,
        event_schema
    )

    # --------------------------------------------------
    # 7. Validate events
    # --------------------------------------------------

    checked_events = validate_events(
        parsed_events,
        feature_names
    )

    # --------------------------------------------------
    # 8. Process each micro-batch
    # --------------------------------------------------

    def process_micro_batch(batch_df, batch_id):

        if batch_df.isEmpty():
            print(f"Batch {batch_id}: no events")
            return

        print("=" * 60)
        print(f"PROCESSING BATCH: {batch_id}")
        print("=" * 60)

        # ----------------------------------------------
        # 8.1 Separate invalid events
        # ----------------------------------------------

        invalid_df = batch_df.filter(
            F.col("_invalid") == True
        )

        invalid_records = []

        for row in invalid_df.select(
            "event_id",
            "raw_value",
            "_rejection_reason"
        ).toLocalIterator():

            dlq_event = {
                "event_id": row["event_id"],
                "raw_event": row["raw_value"],
                "rejection_reason": row["_rejection_reason"],
                "batch_id": int(batch_id),
                "failed_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }

            invalid_records.append((
                str(row["event_id"] or "unknown"),
                json.dumps(dlq_event, default=str)
            ))

        # Send invalid events to DLQ
        write_json_records(
            spark,
            invalid_records,
            config["kafka_bootstrap"],
            config["dlq_topic"]
        )

        # ----------------------------------------------
        # 8.2 Keep valid events
        # ----------------------------------------------

        valid_df = batch_df.filter(
            F.col("_invalid") == False
        )

        # Avoid duplicate event IDs inside this batch
        valid_df = valid_df.dropDuplicates(
            ["event_id"]
        )

        # ----------------------------------------------
        # 8.3 Prepare model features
        # ----------------------------------------------

        features_df = prepare_model_features(
            valid_df,
            feature_names
        )

        # ----------------------------------------------
        # 8.4 Convert bounded batch to Pandas
        # ----------------------------------------------

        pandas_df = features_df.toPandas()

        if pandas_df.empty:
            print(
                f"Batch {batch_id}: "
                "no valid events to score"
            )
            return

        model_input = pandas_df[
            feature_names
        ].copy()

        # ----------------------------------------------
        # 8.5 Run ML prediction
        # ----------------------------------------------

        probabilities = model.predict_proba(
            model_input
        )[:, positive_class_index]

        # ----------------------------------------------
        # 8.6 Build prediction events
        # ----------------------------------------------

        prediction_records = []

        for index, probability in enumerate(probabilities):

            probability = float(probability)

            source_event = pandas_df.iloc[index]

            risk_level = classify_risk(
                probability,
                config
            )

            prediction = {
                "prediction_id": (
                    f"{source_event['event_id']}"
                    f"-model-{config['model_version']}"
                ),

                "event_id": str(
                    source_event["event_id"]
                ),

                "customer_id": str(
                    source_event["customer_id"]
                ),

                "default_probability": probability,

                "risk_level": risk_level,

                "model_name": config["model_name"],

                "model_version": str(
                    config["model_version"]
                ),

                "model_uri": model_uri,

                "prediction_timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),

                "batch_id": int(batch_id)
            }

            prediction_records.append((
                str(source_event["customer_id"]),
                json.dumps(prediction)
            ))

        # ----------------------------------------------
        # 8.7 Publish predictions to Kafka
        # ----------------------------------------------

        write_json_records(
            spark,
            prediction_records,
            config["kafka_bootstrap"],
            config["output_topic"]
        )

        print(
            f"Batch {batch_id} completed: "
            f"{len(prediction_records)} predictions, "
            f"{len(invalid_records)} invalid events."
        )

    # --------------------------------------------------
    # 9. Start Structured Streaming
    # --------------------------------------------------

    query = (
        checked_events

        .writeStream

        .foreachBatch(process_micro_batch)

        .option(
            "checkpointLocation",
            config["checkpoint"]
        )

        .trigger(
            processingTime=config["trigger"]
        )

        .start()
    )

    print("Streaming job started successfully.")

    print(f"Input:  {config['input_topic']}")
    print(f"Output: {config['output_topic']}")
    print(f"DLQ:    {config['dlq_topic']}")

    query.awaitTermination()


if __name__ == "__main__":
    main()