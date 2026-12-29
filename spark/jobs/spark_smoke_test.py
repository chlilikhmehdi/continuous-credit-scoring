from pyspark.sql import SparkSession


def main():

    # Start Spark locally
    spark = (
        SparkSession.builder
        .appName("CreditScoring-Phase07")
        .master("local[*]")
        .getOrCreate()
    )

    print("=" * 60)
    print("PHASE 07 - SPARK INITIALIZATION")
    print("=" * 60)

    # Display Spark version
    print(f"Spark version: {spark.version}")

    # Create a small test DataFrame
    data = [
        ("CUST-001", 1500.0),
        ("CUST-002", 2500.0),
        ("CUST-003", 800.0),
    ]

    columns = ["customer_id", "amount"]

    df = spark.createDataFrame(data, columns)

    # Display test data
    df.show()

    print("Spark initialization successful!")

    # Stop Spark
    spark.stop()


if __name__ == "__main__":
    main()