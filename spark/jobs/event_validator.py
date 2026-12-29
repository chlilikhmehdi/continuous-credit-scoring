from pyspark.sql import functions as F


def validate_events(events, feature_names):

    required_columns = [
        "event_id",
        "customer_id",
        "event_type",
        "event_timestamp"
    ]

    conditions = [
        F.col(column).isNull()
        for column in required_columns
    ]

    conditions.extend([
        F.col(feature).isNull()
        for feature in feature_names
    ])

    invalid_condition = conditions[0]

    for condition in conditions[1:]:
        invalid_condition = (
            invalid_condition | condition
        )

    result = (
        events

        .withColumn(
            "_invalid",
            invalid_condition
        )

        .withColumn(
            "_rejection_reason",

            F.when(
                F.col("event_id").isNull(),
                "missing_event_id"
            )

            .when(
                F.col("customer_id").isNull(),
                "missing_customer_id"
            )

            .when(
                F.col("event_type").isNull(),
                "missing_event_type"
            )

            .when(
                F.col("event_timestamp").isNull(),
                "invalid_event_timestamp"
            )
        )
    )

    for feature in feature_names:

        result = result.withColumn(
            "_rejection_reason",

            F.when(
                F.col(feature).isNull(),
                F.concat(
                    F.lit("missing_or_invalid_feature:"),
                    F.lit(feature)
                )
            ).otherwise(
                F.col("_rejection_reason")
            )
        )

    return result