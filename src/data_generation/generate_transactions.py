
import numpy as np
import pandas as pd


def generate_transactions(
    customers: pd.DataFrame,
    loans: pd.DataFrame,
    seed: int = 42
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)
    n = len(customers)

    previous_defaults = rng.poisson(
        lam=0.18 + loans["debt_to_income"].to_numpy() * 0.5,
        size=n
    )

    payment_delay_probability = np.clip(
        0.03 + previous_defaults * 0.12 +
        loans["debt_to_income"].to_numpy() * 0.15,
        0.01, 0.80
    )

    payment_delays = rng.binomial(
        12,
        payment_delay_probability
    )

    return pd.DataFrame({
        "customer_id": customers["customer_id"],
        "previous_defaults": previous_defaults,
        "payment_delays_12m": payment_delays,
        "successful_payments_12m": 12 - payment_delays
    })
