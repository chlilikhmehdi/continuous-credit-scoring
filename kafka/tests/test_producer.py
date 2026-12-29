
from unittest.mock import Mock

from kafka.producers.producer import FinancialKafkaProducer


def test_producer_initialization():

    producer = FinancialKafkaProducer()

    assert producer.producer is not None


def test_delivery_callback_success():

    producer = FinancialKafkaProducer()

    message = Mock()

    message.topic.return_value = "credit-events"
    message.partition.return_value = 0
    message.offset.return_value = 10

    producer._delivery_callback(None, message)

    assert producer.stats["delivered"] == 1


def test_delivery_callback_failure():

    producer = FinancialKafkaProducer()

    producer._delivery_callback(
        Exception("Connection failed"),
        None,
    )

    assert producer.stats["failed"] == 1
