
import json

from datetime import datetime
from typing import Dict


REQUIRED_FIELDS = [
    "event_id",
    "event_type",
    "customer_id",
    "loan_id",
    "amount",
    "currency",
    "event_timestamp",
]


VALID_EVENT_TYPES = {
    "payment_received",
    "loan_created",
    "payment_missed",
    "loan_updated",
    "credit_review_requested",
}


def validate_event(event: Dict) -> None:

    if not isinstance(event, dict):
        raise ValueError("Event must be a dictionary")

    missing_fields = [
        field
        for field in REQUIRED_FIELDS
        if field not in event
    ]

    if missing_fields:
        raise ValueError(
            f"Missing fields: {missing_fields}"
        )

    for field in [
        "event_id",
        "event_type",
        "customer_id",
        "loan_id",
        "currency",
        "event_timestamp",
    ]:

        if not isinstance(event[field], str) or not event[field].strip():
            raise ValueError(f"Invalid field: {field}")

    if event["event_type"] not in VALID_EVENT_TYPES:
        raise ValueError("Invalid event_type")

    if isinstance(event["amount"], bool):
        raise ValueError("Amount must be numeric")

    if not isinstance(event["amount"], (int, float)):
        raise ValueError("Amount must be numeric")

    if event["amount"] < 0:
        raise ValueError("Amount cannot be negative")

    if event["currency"] != "MAD":
        raise ValueError("Unsupported currency")

    try:
        datetime.fromisoformat(
            event["event_timestamp"].replace("Z", "+00:00")
        )
    except ValueError:
        raise ValueError("Invalid event_timestamp")


def serialize_event(event: Dict) -> bytes:

    validate_event(event)

    return json.dumps(
        event,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def deserialize_event(payload: bytes) -> Dict:

    try:
        event = json.loads(payload.decode("utf-8"))

    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid JSON payload") from exc

    validate_event(event)

    return event
