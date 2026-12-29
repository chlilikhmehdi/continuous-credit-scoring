
import json
import numpy as np
import pandas as pd

from datetime import datetime, timezone


EVENT_TYPES = [
    "NEW_PAYMENT",
    "PAYMENT_DELAY",
    "NEW_LOAN",
    "INCOME_CHANGE",
    "CREDIT_LIMIT_EXCEEDED",
    "UNUSUAL_TRANSACTION",
    "EMPLOYMENT_CHANGE"
]


def generate_events(
    customers: pd.DataFrame,
    n_events: int = 10000,
    seed: int = 42
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)

    selected = rng.integers(0, len(customers), n_events)

    event_types = rng.choice(EVENT_TYPES, n_events)

    amounts = np.round(
        rng.lognormal(mean=7.5, sigma=1.0, size=n_events),
        2
    )

    timestamps = pd.date_range(
        end=datetime.now(timezone.utc),
        periods=n_events,
        freq="min"
    )

    events = pd.DataFrame({
        "event_id": [
            f"EVT-{i:06d}" for i in range(1, n_events + 1)
        ],
        "customer_id": customers.iloc[selected]["customer_id"].to_numpy(),
        "event_type": event_types,
        "amount": amounts,
        "event_timestamp": timestamps
    })

    return events


def save_events(events, output_path="data/raw/events/events.csv"):

    from pathlib import Path

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    events.to_csv(path, index=False)


if __name__ == "__main__":

    from src.data_generation.generate_dataset import generate_dataset

    dataset = generate_dataset()

    events = generate_events(dataset, n_events=10000)

    save_events(events)

    print(events.head())

