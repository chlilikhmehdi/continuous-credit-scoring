
import threading
import json
import time
import os

from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ======================================================
# MONITORING
# ======================================================

from src.monitoring.metrics import (
    record_kafka_consumed,
    record_spark_batch,
    record_spark_events,
    record_prediction,
    set_model_info,
    record_mysql_persistence_error,
    set_service_status,
)

from src.monitoring.prometheus_exporter import (
    start_metrics_server,
    collect_system_metrics,
)

from src.monitoring.health_check import run_health_checks


# ======================================================
# MYSQL PERSISTENCE
# ======================================================

from app.database.connection import (
    check_connection,
    create_tables,
)

from app.database.prediction_writer import (
    persist_predictions_batch,
)


# ======================================================
# PROJECT CONFIGURATION
# ======================================================

from spark.jobs.config import (
    get_config,
    create_checkpoint_directory,
)


# ======================================================
# KAFKA
# ======================================================

from spark.jobs.kafka_reader import read_kafka_stream


# ======================================================
# EVENT PROCESSING
# ======================================================

from spark.jobs.event_parser import (
    build_event_schema,
    parse_events,
)

from spark.jobs.event_validator import validate_events


# ======================================================
# FEATURE ENGINEERING
# ======================================================

from spark.jobs.feature_builder import prepare_model_features


# ======================================================
# MLFLOW MODEL
# ======================================================

from spark.jobs.model_loader import load_model


# ======================================================
# KAFKA OUTPUT WRITER
# ======================================================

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
    model_uri,
):

    batch_start_time = time.perf_counter()

    try:

        # ----------------------------------------------
        # 2.1 Check empty batch
        # ----------------------------------------------

        if batch_df.isEmpty():

            print(f"Batch {batch_id}: no events")

            return

        print("=" * 60)
        print(f"PROCESSING BATCH: {batch_id}")
        print("=" * 60)

        # ----------------------------------------------
        # 2.2 Initialize collections
        # ----------------------------------------------

        prediction_records = []
        prediction_payloads = []
        invalid_records = []

        # ----------------------------------------------
        # 2.3 Separate invalid events
        # ----------------------------------------------

        invalid_df = batch_df.filter(
            F.col("_invalid") == True
        )

        for row in invalid_df.select(
            "event_id",
            "raw_value",
            "_rejection_reason",
        ).toLocalIterator():

            dlq_event = {

                "event_id": row["event_id"],

                "raw_event": row["raw_value"],

                "rejection_reason": row["_rejection_reason"],

                "batch_id": int(batch_id),

                "failed_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            invalid_records.append((
                str(row["event_id"] or "unknown"),
                json.dumps(dlq_event, default=str),
            ))

        rejected_count = len(invalid_records)

        # ----------------------------------------------
        # 2.4 Keep valid events
        # ----------------------------------------------

        valid_df = batch_df.filter(
            F.col("_invalid") == False
        )

        valid_df = valid_df.dropDuplicates(
            ["event_id"]
        )

        # ----------------------------------------------
        # 2.5 Prepare model features
        # ----------------------------------------------

        features_df = prepare_model_features(
            valid_df,
            feature_names,
        )

        # ----------------------------------------------
        # 2.6 Convert bounded batch to Pandas
        # ----------------------------------------------

        pandas_df = features_df.toPandas()

        # ----------------------------------------------
        # 2.7 Run ML predictions
        # ----------------------------------------------

        if not pandas_df.empty:

            model_input = pandas_df[
                feature_names
            ].copy()

            probabilities = model.predict_proba(
                model_input
            )[:, positive_class_index]

            # ------------------------------------------
            # 2.8 Build prediction events
            # ------------------------------------------

            for index, probability in enumerate(probabilities):

                probability = float(probability)

                source_event = pandas_df.iloc[index]

                risk_level = classify_risk(
                    probability,
                    config,
                )

                # Monitoring: prediction metrics
                record_prediction(
                    probability=probability,
                    risk_level=risk_level,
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

                    "batch_id": int(batch_id),
                }

                prediction_payloads.append(prediction)

                prediction_records.append((
                    str(source_event["customer_id"]),
                    json.dumps(prediction),
                ))

        # ----------------------------------------------
        # 2.9 Extract valid events for MySQL
        # ----------------------------------------------

        event_payloads = []

        for row in valid_df.select(
            "event_id",
            "customer_id",
            "event_type",
            "event_timestamp",
            "raw_value",
        ).toLocalIterator():

            event_payloads.append({

                "event_id": row["event_id"],

                "customer_id": row["customer_id"],

                "event_type": row["event_type"],

                "event_timestamp": row["event_timestamp"],

                "raw_value": row["raw_value"],
            })

        valid_count = len(event_payloads)
        prediction_count = len(prediction_payloads)

        # ----------------------------------------------
        # 2.10 Update event metrics
        # ----------------------------------------------

        record_spark_events(
            processed=valid_count,
            rejected=rejected_count,
        )

        record_kafka_consumed(
            valid_count + rejected_count
        )

        # ----------------------------------------------
        # 2.11 Persist events and predictions in MySQL
        # ----------------------------------------------

        try:

            persist_predictions_batch(
                predictions=prediction_payloads,
                events=event_payloads,
                batch_id=batch_id,
            )

            print(
                f"Batch {batch_id}: "
                "MySQL persistence successful."
            )

        except Exception:

            record_mysql_persistence_error()

            raise

        # ----------------------------------------------
        # 2.12 Publish invalid events to Kafka DLQ
        # ----------------------------------------------

        if invalid_records:

            write_json_records(
                spark,
                invalid_records,
                config["kafka_bootstrap"],
                config["dlq_topic"],
            )

        # ----------------------------------------------
        # 2.13 Publish predictions to Kafka
        # ----------------------------------------------

        if prediction_records:

            write_json_records(
                spark,
                prediction_records,
                config["kafka_bootstrap"],
                config["output_topic"],
            )

        # ----------------------------------------------
        # 2.14 Record successful micro-batch metrics
        # ----------------------------------------------

        batch_duration = (
            time.perf_counter() - batch_start_time
        )

        record_spark_batch(
            batch_duration
        )

        collect_system_metrics()

        # ----------------------------------------------
        # 2.15 Batch summary
        # ----------------------------------------------

        print(
            f"Batch {batch_id} completed: "
            f"{valid_count} valid events, "
            f"{prediction_count} predictions, "
            f"{rejected_count} invalid events."
        )

        print(
            f"Monitoring - Batch duration: "
            f"{batch_duration:.3f} seconds"
        )

    except Exception:

        print(
            f"ERROR: Batch {batch_id} processing failed."
        )

        raise


# ======================================================
# 3. MAIN
# ======================================================

def monitor_services(query, stop_event, interval=15):
    """Refresh service and system metrics periodically."""

    while not stop_event.is_set():
        try:
            for service, available in run_health_checks().items():
                if service != "overall":
                    set_service_status(service, available)

            set_service_status("spark", query.isActive)
            collect_system_metrics()

        except Exception as error:
            print(f"Monitoring error: {error}")

        stop_event.wait(interval)


def main():

    # ----------------------------------------------
    # 3.1 Load configuration
    # ----------------------------------------------

    config = get_config()

    # ----------------------------------------------
    # 3.2 Start Prometheus exporter
    # ----------------------------------------------

    prometheus_port = int(
        os.getenv(
            "PROMETHEUS_PORT",
            "8001",
        )
    )

    start_metrics_server(
        port=prometheus_port
    )

    print(
        f"Prometheus exporter: "
        f"http://localhost:{prometheus_port}/metrics"
    )

    # ----------------------------------------------
    # 3.3 Initialize MySQL persistence
    # ----------------------------------------------

    check_connection()

    create_tables()

    print("MySQL connection established.")
    print("Database tables initialized.")

    # ----------------------------------------------
    # 3.4 Check service health
    # ----------------------------------------------

    health_results = run_health_checks()

    for service, available in health_results.items():

        if service == "overall":
            continue

        set_service_status(
            service,
            available,
        )

        print(
            f"Health check - {service}: "
            f"{'UP' if available else 'DOWN'}"
        )

    # ----------------------------------------------
    # 3.5 Create checkpoint directory
    # ----------------------------------------------

    create_checkpoint_directory(config)

    # ----------------------------------------------
    # 3.6 Load MLflow model once
    # ----------------------------------------------

    (
        model,
        feature_names,
        positive_class_index,
        model_uri,
        signature,
    ) = load_model(config)

    set_model_info(
        model_name=config["model_name"],
        model_version=config["model_version"],
    )

    print(
        f"MLflow model loaded: "
        f"{config['model_name']} "
        f"version {config['model_version']}"
    )

    # ----------------------------------------------
    # 3.7 Create Spark session
    # ----------------------------------------------

    spark = (
        SparkSession.builder
        .appName("ContinuousCreditScoring")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    # ----------------------------------------------
    # 3.8 Build event schema
    # ----------------------------------------------

    event_schema = build_event_schema(
        feature_names,
        signature,
    )

    # ----------------------------------------------
    # 3.9 Read Kafka events
    # ----------------------------------------------

    kafka_stream = read_kafka_stream(
        spark,
        config,
    )

    # ----------------------------------------------
    # 3.10 Parse JSON events
    # ----------------------------------------------

    parsed_events = parse_events(
        kafka_stream,
        event_schema,
    )

    # ----------------------------------------------
    # 3.11 Validate events
    # ----------------------------------------------

    checked_events = validate_events(
        parsed_events,
        feature_names,
    )

    # ----------------------------------------------
    # 3.12 Process each micro-batch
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
            model_uri=model_uri,
        )

    # ----------------------------------------------
    # 3.13 Start Structured Streaming
    # ----------------------------------------------

    query = (
        checked_events
        .writeStream
        .foreachBatch(batch_handler)
        .option(
            "checkpointLocation",
            config["checkpoint"],
        )
        .trigger(
            processingTime=config["trigger"],
        )
        .start()
    )

    print("Streaming job started successfully.")

    print(f"Input:  {config['input_topic']}")
    print(f"Output: {config['output_topic']}")
    print(f"DLQ:    {config['dlq_topic']}")

    # ----------------------------------------------
    # 3.14 Wait for termination
    # ----------------------------------------------

    stop_monitoring = threading.Event()
    monitor_thread = threading.Thread(
        target=monitor_services,
        args=(query, stop_monitoring),
        daemon=True,
    )
    monitor_thread.start()

    try:

        query.awaitTermination()

    finally:

        stop_monitoring.set()
        monitor_thread.join(timeout=10)

        set_service_status(
            "spark",
            False,
        )

        spark.stop()


# ======================================================
# 4. ENTRY POINT
# ======================================================

if __name__ == "__main__":

    main()
