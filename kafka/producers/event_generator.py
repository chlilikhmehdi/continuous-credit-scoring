
import random
import uuid

from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd


EVENT_TYPES = [
    "payment_received",
    "loan_created",
    "payment_missed",
    "loan_updated",
    "credit_review_requested",
]


def generate_event(
    customer_id: str,
    loan_id: str,
    seed: Optional[int] = None,
) -> Dict:

    if seed is not None:
        random.seed(seed)

    event_type = random.choice(EVENT_TYPES)

    amount = round(random.uniform(100, 15000), 2)

    return {
        "event_id": str(uuid.uuid4()),
        "event_type": event_type,
        "customer_id": str(customer_id),
        "loan_id": str(loan_id),
        "amount": amount,
        "currency": "MAD",
        "event_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": "financial-event-generator",
        "event_version": 1,
    }


def generate_events(
    count: int = 1000,
    seed: int = 42,
) -> List[Dict]:

    if count <= 0:
        raise ValueError("count must be positive")

    rng = random.Random(seed)

    events = []

    for i in range(count):

        customer_id = f"CUST-{rng.randint(1000, 9999)}"
        loan_id = f"LOAN-{rng.randint(10000, 99999)}"

        event = generate_event(
            customer_id=customer_id,
            loan_id=loan_id,
        )

        events.append(event)

    return events


def generate_events_from_dataframe(
    customers: pd.DataFrame,
    loans: pd.DataFrame,
    count: int = 1000,
    seed: int = 42,
) -> List[Dict]:

    if customers.empty or loans.empty:
        raise ValueError("Customers and loans cannot be empty")

    if "customer_id" not in customers.columns:
        raise ValueError("Missing customer_id in customers")

    if "loan_id" not in loans.columns:
        raise ValueError("Missing loan_id in loans")

    rng = random.Random(seed)

    events = []

    for _ in range(count):

        customer = customers.iloc[
            rng.randrange(len(customers))
        ]

        loan = loans.iloc[
            rng.randrange(len(loans))
        ]

        event = generate_event(
            customer_id=str(customer["customer_id"]),
            loan_id=str(loan["loan_id"]),
        )

        events.append(event)

    return events
