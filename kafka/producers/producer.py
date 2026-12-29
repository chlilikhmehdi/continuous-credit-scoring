
import logging
import time

from collections import Counter
from typing import Dict

from confluent_kafka import Producer

from kafka.config.kafka_config import (
    PRODUCER_CONFIG,
    CREDIT_EVENTS_TOPIC,
    CREDIT_DLQ_TOPIC,
    MAX_APPLICATION_RETRIES,
)

from kafka.producers.event_serializer import (
    serialize_event,
    validate_event,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class FinancialKafkaProducer:

    def __init__(self):

        self.producer = Producer(PRODUCER_CONFIG)

        self.stats = Counter()

    def _delivery_callback(self, err, message):

        if err is not None:

            logger.error(
                "Delivery failed: %s",
                err,
            )

            self.stats["failed"] += 1

        else:

            logger.debug(
                "Delivered topic=%s partition=%s offset=%s",
                message.topic(),
                message.partition(),
                message.offset(),
            )

            self.stats["delivered"] += 1

    def _publish(
        self,
        topic: str,
        event: Dict,
    ) -> bool:

        payload = serialize_event(event)

        key = event["customer_id"].encode("utf-8")

        for attempt in range(MAX_APPLICATION_RETRIES):

            try:

                self.producer.produce(
                    topic=topic,
                    key=key,
                    value=payload,
                    on_delivery=self._delivery_callback,
                )

                self.producer.poll(0)

                return True

            except BufferError:

                logger.warning(
                    "Producer queue full. Waiting..."
                )

                self.producer.poll(1)

            except Exception as exc:

                logger.error(
                    "Publishing error: %s",
                    exc,
                )

                if attempt < MAX_APPLICATION_RETRIES - 1:
                    time.sleep(1)

        return False

    def publish_event(self, event: Dict) -> bool:

        try:

            validate_event(event)

            return self._publish(
                CREDIT_EVENTS_TOPIC,
                event,
            )

        except Exception as exc:

            logger.error(
                "Invalid event: %s",
                exc,
            )

            self.publish_to_dlq(
                event,
                str(exc),
            )

            self.stats["invalid"] += 1

            return False

    def publish_to_dlq(
        self,
        event: Dict,
        error: str,
    ) -> bool:

        import json

        dlq_message = {
            "original_event": event,
            "error": error,
            "failed_at": time.time(),
        }

        payload = json.dumps(
            dlq_message,
            default=str,
        ).encode("utf-8")

        customer_id = str(
            event.get("customer_id", "UNKNOWN")
        )

        try:

            self.producer.produce(
                topic=CREDIT_DLQ_TOPIC,
                key=customer_id.encode("utf-8"),
                value=payload,
                on_delivery=self._delivery_callback,
            )

            self.producer.poll(0)

            return True

        except Exception as exc:

            logger.error(
                "DLQ publishing failed: %s",
                exc,
            )

            self.stats["dlq_failed"] += 1

            return False

    def flush(self):

        remaining = self.producer.flush(120)

        if remaining > 0:
            logger.error(
                "%s messages were not confirmed",
                remaining,
            )
            return False

        logger.info(
            "All queued messages have been delivered"
        )

        return True

    def print_stats(self):

        logger.info("Producer statistics: %s", dict(self.stats))
