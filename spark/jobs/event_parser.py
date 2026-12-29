from pyspark.sql import functions as F

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    LongType,
    IntegerType,
    BooleanType
)


def get_spark_type(mlflow_type):

    value = str(mlflow_type).lower()

    if "long" in value or "int64" in value:
        return LongType()

    if "integer" in value or "int32" in value:
        return IntegerType()

    if "double" in value or "float64" in value:
        return DoubleType()

    if "float" in value:
        return DoubleType()

    if "boolean" in value or "bool" in value:
        return BooleanType()

    return StringType()


def build_event_schema(feature_names, signature):

    fields = [
        StructField("event_id", StringType(), True),
        StructField("customer_id", StringType(), True),
        StructField("loan_id", StringType(), True),
        StructField("event_type", StringType(), True),
        StructField("amount", DoubleType(), True),
        StructField("currency", StringType(), True),
        StructField("event_timestamp", StringType(), True),
        StructField("source", StringType(), True),
        StructField("event_version", StringType(), True)
    ]

    existing_names = {
        field.name for field in fields
    }

    for name in feature_names:

        if name in existing_names:
            continue

        column = next(
            item
            for item in signature.inputs
            if item.name == name
        )

        fields.append(
            StructField(
                name,
                get_spark_type(column.type),
                True
            )
        )

    return StructType(fields)


def parse_events(kafka_df, event_schema):

    parsed = (
        kafka_df

        .select(
            F.col("key").cast("string").alias("kafka_key"),

            F.col("value").cast("string").alias("raw_value"),

            F.from_json(
                F.col("value").cast("string"),
                event_schema
            ).alias("event")
        )

        .select(
            "kafka_key",
            "raw_value",
            "event.*"
        )

        .withColumn(
            "event_timestamp",
            F.to_timestamp("event_timestamp")
        )
    )

    return parsed