
from src.monitoring.metrics import (
    record_kafka_published,
    record_kafka_consumed,
    record_kafka_publish_error,
    record_spark_batch,
    record_spark_events,
    record_prediction,
    set_model_info,
    set_service_status,
    update_system_metrics,
    KAFKA_MESSAGES_PUBLISHED,
    KAFKA_MESSAGES_CONSUMED,
    KAFKA_PUBLISH_ERRORS,
    SPARK_MICROBATCHES,
    SPARK_EVENTS_PROCESSED,
    SPARK_EVENTS_REJECTED,
    ML_PREDICTIONS,
    ML_MODEL_INFO,
    SERVICE_AVAILABLE,
    SYSTEM_CPU_PERCENT,
)


def test_kafka_metrics():
    before = KAFKA_MESSAGES_PUBLISHED.labels(
        topic="test-topic"
    )._value.get()

    record_kafka_published("test-topic", 2)

    after = KAFKA_MESSAGES_PUBLISHED.labels(
        topic="test-topic"
    )._value.get()

    assert after - before == 2

    before = KAFKA_MESSAGES_CONSUMED._value.get()

    record_kafka_consumed(3)

    after = KAFKA_MESSAGES_CONSUMED._value.get()

    assert after - before == 3


def test_kafka_error_metric():
    before = KAFKA_PUBLISH_ERRORS.labels(
        topic="test-topic"
    )._value.get()

    record_kafka_publish_error("test-topic")

    after = KAFKA_PUBLISH_ERRORS.labels(
        topic="test-topic"
    )._value.get()

    assert after - before == 1


def test_spark_metrics():
    batches_before = SPARK_MICROBATCHES._value.get()

    processed_before = SPARK_EVENTS_PROCESSED._value.get()
    rejected_before = SPARK_EVENTS_REJECTED._value.get()

    record_spark_batch(1.5)
    record_spark_events(processed=10, rejected=2)

    assert SPARK_MICROBATCHES._value.get() - batches_before == 1
    assert SPARK_EVENTS_PROCESSED._value.get() - processed_before == 10
    assert SPARK_EVENTS_REJECTED._value.get() - rejected_before == 2


def test_prediction_metric():
    before = ML_PREDICTIONS.labels(
        risk_level="HIGH"
    )._value.get()

    record_prediction(0.85, "HIGH")

    after = ML_PREDICTIONS.labels(
        risk_level="HIGH"
    )._value.get()

    assert after - before == 1


def test_model_info():
    set_model_info("CreditScoringModel", "2")

    assert ML_MODEL_INFO.labels(
        model_name="CreditScoringModel",
        model_version="2",
    )._value.get() == 1


def test_infrastructure_metrics():
    update_system_metrics(
        cpu_percent=45.0,
        memory_percent=60.0,
        disk_percent=70.0,
    )

    assert SYSTEM_CPU_PERCENT._value.get() == 45.0


def test_service_status():
    set_service_status("kafka", True)

    assert SERVICE_AVAILABLE.labels(
        service="kafka"
    )._value.get() == 1

    set_service_status("kafka", False)

    assert SERVICE_AVAILABLE.labels(
        service="kafka"
    )._value.get() == 0
