from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark.jobs.event_validator import validate_events


def test_spark_initialization():

    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("Phase07-Test")
        .getOrCreate()
    )

    assert spark.version.startswith("4.2")

    spark.stop()


def test_event_validation():

    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("Phase07-Validation-Test")
        .getOrCreate()
    )

    data = [
        (
            "EVT-001",
            "CUST-001",
            "PAYMENT",
            "2026-12-29 10:00:00",
            1200.0
        ),

        (
            "EVT-002",
            None,
            "PAYMENT",
            "2026-12-29 10:00:00",
            900.0
        )
    ]

    columns = [
        "event_id",
        "customer_id",
        "event_type",
        "event_timestamp",
        "loan_amount"
    ]

    df = spark.createDataFrame(
        data,
        columns
    )

    df = df.withColumn(
        "event_timestamp",
        F.to_timestamp("event_timestamp")
    )

    result = validate_events(
        df,
        ["loan_amount"]
    )

    rows = result.collect()

    assert rows[0]["_invalid"] is False
    assert rows[1]["_invalid"] is True

    spark.stop()