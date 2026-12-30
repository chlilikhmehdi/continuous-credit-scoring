
import json

from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# MySQL persistence
from app.database.connection import (
    check_connection,
    create_tables
)

from app.database.prediction_writer import (
    persist_predictions_batch
)

# Project configuration
from spark.jobs.config import (
    get_config,
    create_checkpoint_directory
)

# Kafka
from spark.jobs.kafka_reader import read_kafka_stream

# Event processing
from spark.jobs.event_parser import (
    build_event_schema,
    parse_events
)

from spark.jobs.event_validator import validate_events

# Feature engineering
from spark.jobs.feature_builder import prepare_model_features

# MLflow model
from spark.jobs.model_loader import load_model

# Kafka output writer
from spark.jobs.prediction_writer import write_json_records


# ======================================================
# 1. RISK CLASSIFICATION
# ======================================================

def classify_risk(probability, config):

    if probability < config["low_threshold"]:
        return "LOW"

    if probability < config["high_threshold"]:
        return "MEDIUM"

    return "HIGH"


# ======================================================
# 2. PROCESS MICRO-BATCH
# ======================================================

def process_micro_batch(
    batch_df,
    batch_id,
    spark,
    config,
    model,
    feature_names,
    positive_class_index,
    model_uri
):

    # ----------------------------------------------
    # 2.1 Check empty batch
    # ----------------------------------------------

    if batch_df.isEmpty():

        print(f"Batch {batch_id}: no events")
        return

    print("=" * 60)
    print(f"PROCESSING BATCH: {batch_id}")
    print("=" * 60)

    # Initialize batch-specific collections
    prediction_records = []
    prediction_payloads = []
    invalid_records = []

    # ----------------------------------------------
    # 2.2 Separate invalid events
    # ----------------------------------------------

    invalid_df = batch_df.filter(
        F.col("_invalid") == True
    )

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

    # ----------------------------------------------
    # 2.3 Keep valid events
    # ----------------------------------------------

    valid_df = batch_df.filter(
        F.col("_invalid") == False
    )

    valid_df = valid_df.dropDuplicates(
        ["event_id"]
    )

    # ----------------------------------------------
    # 2.4 Prepare model features
    # ----------------------------------------------

    features_df = prepare_model_features(
        valid_df,
        feature_names
    )

    # ----------------------------------------------
    # 2.5 Convert bounded batch to Pandas
    # ----------------------------------------------

    pandas_df = features_df.toPandas()

    if not pandas_df.empty:

        model_input = pandas_df[
            feature_names
        ].copy()

        # ------------------------------------------
        # 2.6 Run ML prediction
        # ------------------------------------------

        probabilities = model.predict_proba(
            model_input
        )[:, positive_class_index]

        # ------------------------------------------
        # 2.7 Build prediction events
        # ------------------------------------------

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

            prediction_payloads.append(prediction)

            prediction_records.append((
                str(source_event["customer_id"]),
                json.dumps(prediction)
            ))

    # ----------------------------------------------
    # 2.8 Extract valid events for MySQL
    # ----------------------------------------------

    event_payloads = []

    for row in valid_df.select(
        "event_id",
        "customer_id",
        "event_type",
        "event_timestamp",
        "raw_value"
    ).toLocalIterator():

        event_payloads.append({

            "event_id": row["event_id"],

            "customer_id": row["customer_id"],

            "event_type": row["event_type"],

            "event_timestamp": row["event_timestamp"],

            "raw_value": row["raw_value"]
        })

    # ----------------------------------------------
    # 2.9 Persist predictions and events in MySQL
    # ----------------------------------------------

    persist_predictions_batch(
        predictions=prediction_payloads,
        events=event_payloads,
        batch_id=batch_id
    )

    print(
        f"Batch {batch_id}: MySQL persistence successful."
    )

    # ----------------------------------------------
    # 2.10 Publish invalid events to Kafka DLQ
    # ----------------------------------------------

    if invalid_records:

        write_json_records(
            spark,
            invalid_records,
            config["kafka_bootstrap"],
            config["dlq_topic"]
        )

    # ----------------------------------------------
    # 2.11 Publish predictions to Kafka
    # ----------------------------------------------

    if prediction_records:

        write_json_records(
            spark,
            prediction_records,
            config["kafka_bootstrap"],
            config["output_topic"]
        )

    # ----------------------------------------------
    # 2.12 Batch summary
    # ----------------------------------------------

    print(
        f"Batch {batch_id} completed: "
        f"{len(event_payloads)} valid events, "
        f"{len(prediction_records)} predictions, "
        f"{len(invalid_records)} invalid events."
    )


# ======================================================
# 3. MAIN
# ======================================================

def main():

    # ----------------------------------------------
    # 3.1 Load configuration
    # ----------------------------------------------

    config = get_config()

    # ----------------------------------------------
    # 3.2 Initialize MySQL persistence
    # ----------------------------------------------

    check_connection()

    create_tables()

    print("MySQL connection established.")
    print("Database tables initialized.")

    # ----------------------------------------------
    # 3.3 Create checkpoint directory
    # ----------------------------------------------

    create_checkpoint_directory(config)

    # ----------------------------------------------
    # 3.4 Load MLflow model once
    # ----------------------------------------------

    (
        model,
        feature_names,
        positive_class_index,
        model_uri,
        signature
    ) = load_model(config)

    # ----------------------------------------------
    # 3.5 Start Spark
    # ----------------------------------------------

    spark = (
        SparkSession.builder
        .appName("ContinuousCreditScoring")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    # ----------------------------------------------
    # 3.6 Build event schema
    # ----------------------------------------------

    event_schema = build_event_schema(
        feature_names,
        signature
    )

    # ----------------------------------------------
    # 3.7 Read Kafka events
    # ----------------------------------------------

    kafka_stream = read_kafka_stream(
        spark,
        config
    )

    # ----------------------------------------------
    # 3.8 Parse JSON events
    # ----------------------------------------------

    parsed_events = parse_events(
        kafka_stream,
        event_schema
    )

    # ----------------------------------------------
    # 3.9 Validate events
    # ----------------------------------------------

    checked_events = validate_events(
        parsed_events,
        feature_names
    )

    # ----------------------------------------------
    # 3.10 Process each micro-batch
    # ----------------------------------------------

    def batch_handler(batch_df, batch_id):

        process_micro_batch(
            batch_df=batch_df,
            batch_id=batch_id,
            spark=spark,
            config=config,
            model=model,
            feature_names=feature_names,
            positive_class_index=positive_class_index,
            model_uri=model_uri
        )

    # ----------------------------------------------
    # 3.11 Start Structured Streaming
    # ----------------------------------------------

    query = (
        checked_events
        .writeStream
        .foreachBatch(batch_handler)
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

    # ----------------------------------------------
    # 3.12 Wait for termination
    # ----------------------------------------------

    query.awaitTermination()


# ======================================================
# 4. ENTRY POINT
# ======================================================

if __name__ == "__main__":

    main()
