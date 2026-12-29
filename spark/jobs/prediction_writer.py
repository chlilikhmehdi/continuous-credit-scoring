import json

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType
)


def write_json_records(
    spark,
    records,
    bootstrap_servers,
    topic
):

    if not records:
        return

    schema = StructType([
        StructField("key", StringType(), False),
        StructField("value", StringType(), False)
    ])

    output_df = spark.createDataFrame(
        records,
        schema=schema
    )

    (
        output_df

        .selectExpr(
            "CAST(key AS STRING) AS key",
            "CAST(value AS STRING) AS value"
        )

        .write

        .format("kafka")

        .option(
            "kafka.bootstrap.servers",
            bootstrap_servers
        )

        .option(
            "topic",
            topic
        )

        .save()
    )


def serialize_prediction(prediction):

    return json.dumps(
        prediction,
        default=str
    )