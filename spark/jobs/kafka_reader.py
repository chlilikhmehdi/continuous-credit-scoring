from pyspark.sql import SparkSession


def read_kafka_stream(spark, config):

    kafka_stream = (
        spark.readStream

        .format("kafka")

        .option(
            "kafka.bootstrap.servers",
            config["kafka_bootstrap"]
        )

        .option(
            "subscribe",
            config["input_topic"]
        )

        .option(
            "startingOffsets",
            config["starting_offsets"]
        )

        .option(
            "maxOffsetsPerTrigger",
            config["max_offsets"]
        )

        .option(
            "failOnDataLoss",
            "true"
        )

        .load()
    )

    return kafka_stream