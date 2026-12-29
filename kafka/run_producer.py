
import argparse
import logging

from kafka.producers.event_generator import generate_events
from kafka.producers.producer import FinancialKafkaProducer
from kafka.producers.deduplication import EventDeduplicator


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--count",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    # Generate financial events
    events = generate_events(
        count=args.count,
        seed=args.seed,
    )

    # Initialize Kafka producer
    producer = FinancialKafkaProducer()

    # Initialize event deduplicator
    deduplicator = EventDeduplicator()

    logging.info(
        "Starting publishing of %s events",
        len(events),
    )

    # Publish events
    for event in events:

        if deduplicator.is_duplicate(
            event["event_id"]
        ):
            logging.warning(
                "Duplicate event skipped: %s",
                event["event_id"],
            )
            continue

        producer.publish_event(event)

    # Wait for all messages to be delivered
    delivered = producer.flush()

    # Display publishing statistics
    producer.print_stats()

    # Verify that all messages were delivered
    if not delivered:
        raise RuntimeError(
            "Some messages were not delivered"
        )


if __name__ == "__main__":
    main()
