
import pytest

from kafka.producers.event_generator import (
    generate_event,
    generate_events,
)


def test_generate_event():

    event = generate_event(
        customer_id="CUST-1001",
        loan_id="LOAN-2001",
    )

    assert event["customer_id"] == "CUST-1001"
    assert event["loan_id"] == "LOAN-2001"
    assert event["amount"] >= 100
    assert event["currency"] == "MAD"


def test_generate_multiple_events():

    events = generate_events(
        count=100,
        seed=42,
    )

    assert len(events) == 100


def test_unique_event_ids():

    events = generate_events(
        count=100,
    )

    ids = [
        event["event_id"]
        for event in events
    ]

    assert len(ids) == len(set(ids))


def test_invalid_count():

    with pytest.raises(ValueError):
        generate_events(count=0)
