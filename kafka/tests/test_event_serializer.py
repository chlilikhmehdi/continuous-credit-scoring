
import pytest

from kafka.producers.event_serializer import (
    validate_event,
    serialize_event,
    deserialize_event,
)


@pytest.fixture
def valid_event():

    return {
        "event_id": "evt-001",
        "event_type": "payment_received",
        "customer_id": "CUST-1001",
        "loan_id": "LOAN-2001",
        "amount": 2500.0,
        "currency": "MAD",
        "event_timestamp": "2026-12-29T15:00:00+00:00",
    }


def test_valid_event(valid_event):

    validate_event(valid_event)


def test_missing_field(valid_event):

    del valid_event["customer_id"]

    with pytest.raises(ValueError):
        validate_event(valid_event)


def test_negative_amount(valid_event):

    valid_event["amount"] = -100

    with pytest.raises(ValueError):
        validate_event(valid_event)


def test_invalid_event_type(valid_event):

    valid_event["event_type"] = "unknown"

    with pytest.raises(ValueError):
        validate_event(valid_event)


def test_serialization(valid_event):

    payload = serialize_event(valid_event)

    assert isinstance(payload, bytes)


def test_deserialization(valid_event):

    payload = serialize_event(valid_event)

    result = deserialize_event(payload)

    assert result["event_id"] == valid_event["event_id"]


def test_invalid_json():

    with pytest.raises(ValueError):
        deserialize_event(b"invalid-json")
