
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

    rng = random.Random(seed)

    annual_income = round(rng.uniform(30000, 500000), 2)
    monthly_debt = round(rng.uniform(500, 12000), 2)

    return {
        "event_id": str(uuid.uuid4()),
        "event_type": rng.choice(EVENT_TYPES),

        "customer_id": str(customer_id),
        "loan_id": str(loan_id),

        "amount": round(rng.uniform(100, 15000), 2),
        "currency": "MAD",

        # Model features
        "age": rng.randint(21, 70),
        "annual_income": annual_income,
        "employment_years": rng.randint(0, 40),
        "profession": rng.choice([
            "Engineer",
            "Teacher",
            "Doctor",
            "Manager",
            "Developer",
            "Accountant",
            "Other",
        ]),
        "city": rng.choice([
            "Casablanca",
            "Rabat",
            "Marrakech",
            "Tangier",
            "Fes",
            "Agadir",
        ]),
        "loan_amount": round(rng.uniform(5000, 500000), 2),
        "loan_term": rng.choice([12, 24, 36, 48, 60, 72, 84]),
        "interest_rate": round(rng.uniform(2, 15), 2),
        "monthly_debt": monthly_debt,
        "credit_history": round(rng.uniform(0, 30), 2),
        "credit_utilization": round(rng.uniform(0, 1), 4),
        "debt_to_income": round(
            monthly_debt / max(annual_income / 12, 1), 4
        ),
        "previous_defaults": rng.randint(0, 3),
        "payment_delays_12m": rng.randint(0, 12),
        "successful_payments_12m": rng.randint(0, 12),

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

    for _ in range(count):

        customer_id = f"CUST-{rng.randint(1000, 9999)}"
        loan_id = f"LOAN-{rng.randint(10000, 99999)}"

        events.append(
            generate_event(
                customer_id=customer_id,
                loan_id=loan_id,
                seed=rng.randint(0, 10**9),
            )
        )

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

    if count <= 0:
        raise ValueError("count must be positive")

    rng = random.Random(seed)
    events = []

    for _ in range(count):

        customer = customers.iloc[rng.randrange(len(customers))]
        loan = loans.iloc[rng.randrange(len(loans))]

        events.append(
            generate_event(
                customer_id=str(customer["customer_id"]),
                loan_id=str(loan["loan_id"]),
                seed=rng.randint(0, 10**9),
            )
        )

    return events
