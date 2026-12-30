
from prometheus_client import Counter, Gauge, Histogram


# ======================================================
# KAFKA METRICS
# ======================================================

KAFKA_MESSAGES_PUBLISHED = Counter(
    "credit_kafka_messages_published",
    "Number of Kafka messages successfully published",
    ["topic"],
)

KAFKA_MESSAGES_CONSUMED = Counter(
    "credit_kafka_messages_consumed",
    "Number of Kafka messages consumed by the streaming pipeline",
)

KAFKA_PUBLISH_ERRORS = Counter(
    "credit_kafka_publish_errors",
    "Number of Kafka publishing errors",
    ["topic"],
)

KAFKA_CONSUMER_LAG = Gauge(
    "credit_kafka_consumer_lag",
    "Kafka consumer lag in messages",
    ["topic"],
)


# ======================================================
# SPARK STREAMING METRICS
# ======================================================

SPARK_MICROBATCHES = Counter(
    "credit_spark_microbatches",
    "Number of Spark micro-batches processed",
)

SPARK_BATCH_DURATION = Histogram(
    "credit_spark_batch_duration_seconds",
    "Spark micro-batch processing duration",
    buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, float("inf")),
)

SPARK_EVENTS_PROCESSED = Counter(
    "credit_spark_events_processed",
    "Number of valid events processed by Spark",
)

SPARK_EVENTS_REJECTED = Counter(
    "credit_spark_events_rejected",
    "Number of invalid events rejected by Spark",
)


# ======================================================
# MACHINE LEARNING METRICS
# ======================================================

ML_PREDICTIONS = Counter(
    "credit_ml_predictions",
    "Number of credit scoring predictions",
    ["risk_level"],
)

ML_PREDICTION_PROBABILITY = Histogram(
    "credit_ml_prediction_probability",
    "Distribution of predicted default probabilities",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

ML_MODEL_INFO = Gauge(
    "credit_ml_model_info",
    "Currently loaded ML model information",
    ["model_name", "model_version"],
)


# ======================================================
# DATABASE METRICS
# ======================================================

MYSQL_PERSISTENCE_ERRORS = Counter(
    "credit_mysql_persistence_errors",
    "Number of MySQL batch persistence errors",
)


# ======================================================
# INFRASTRUCTURE METRICS
# ======================================================

SYSTEM_CPU_PERCENT = Gauge(
    "credit_system_cpu_percent",
    "System CPU usage percentage",
)

SYSTEM_MEMORY_PERCENT = Gauge(
    "credit_system_memory_percent",
    "System memory usage percentage",
)

SYSTEM_DISK_PERCENT = Gauge(
    "credit_system_disk_percent",
    "Disk usage percentage",
)


# ======================================================
# SERVICE AVAILABILITY
# ======================================================

SERVICE_AVAILABLE = Gauge(
    "credit_service_available",
    "Service availability: 1 means available, 0 means unavailable",
    ["service"],
)


# ======================================================
# HELPER FUNCTIONS
# ======================================================

def record_kafka_published(topic: str, count: int = 1):
    KAFKA_MESSAGES_PUBLISHED.labels(topic=topic).inc(count)


def record_kafka_consumed(count: int = 1):
    KAFKA_MESSAGES_CONSUMED.inc(count)


def record_kafka_publish_error(topic: str):
    KAFKA_PUBLISH_ERRORS.labels(topic=topic).inc()


def set_kafka_consumer_lag(topic: str, lag: int):
    KAFKA_CONSUMER_LAG.labels(topic=topic).set(lag)


def record_spark_batch(duration: float):
    SPARK_MICROBATCHES.inc()
    SPARK_BATCH_DURATION.observe(max(0.0, duration))


def record_spark_events(processed: int = 0, rejected: int = 0):
    SPARK_EVENTS_PROCESSED.inc(max(0, processed))
    SPARK_EVENTS_REJECTED.inc(max(0, rejected))


def record_prediction(probability: float, risk_level: str):
    ML_PREDICTIONS.labels(risk_level=risk_level).inc()
    ML_PREDICTION_PROBABILITY.observe(
        min(1.0, max(0.0, float(probability)))
    )


def set_model_info(model_name: str, model_version: str):
    ML_MODEL_INFO.labels(
        model_name=str(model_name),
        model_version=str(model_version),
    ).set(1)


def record_mysql_persistence_error():
    MYSQL_PERSISTENCE_ERRORS.inc()


def update_system_metrics(
    cpu_percent: float,
    memory_percent: float,
    disk_percent: float,
):
    SYSTEM_CPU_PERCENT.set(cpu_percent)
    SYSTEM_MEMORY_PERCENT.set(memory_percent)
    SYSTEM_DISK_PERCENT.set(disk_percent)


def set_service_status(service: str, available: bool):
    SERVICE_AVAILABLE.labels(service=service).set(
        1 if available else 0
    )
