
import json
import argparse

from confluent_kafka import Consumer


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--topic",
        default="credit-events",
    )

    parser.add_argument(
        "--count",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    consumer = Consumer({
        "bootstrap.servers": "localhost:29092",
        "group.id": "credit-scoring-test-consumer",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })

    consumer.subscribe([args.topic])

    received = 0

    print(f"Listening to {args.topic}...")

    try:

        while received < args.count:

            message = consumer.poll(1)

            if message is None:
                continue

            if message.error():
                print("Kafka error:", message.error())
                continue

            event = json.loads(
                message.value().decode("utf-8")
            )

            print(
                f"Partition={message.partition()} "
                f"Offset={message.offset()} "
                f"Event={event}"
            )

            received += 1

    except KeyboardInterrupt:
        print("Consumer stopped")

    finally:
        consumer.close()


if __name__ == "__main__":
    main()
