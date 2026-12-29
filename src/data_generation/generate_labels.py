
import numpy as np
import pandas as pd


def generate_labels(
    customers: pd.DataFrame,
    loans: pd.DataFrame,
    transactions: pd.DataFrame,
    seed: int = 42
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)

    income = customers["annual_income"].to_numpy()
    age = customers["age"].to_numpy()

    dti = loans["debt_to_income"].to_numpy()
    utilization = loans["credit_utilization"].to_numpy()

    defaults = transactions["previous_defaults"].to_numpy()
    delays = transactions["payment_delays_12m"].to_numpy()

    risk_score = (
        -3.5
        + 1.5 * dti
        + 1.1 * utilization
        + 0.55 * defaults
        + 0.12 * delays
        - 0.000004 * income
        + 0.0008 * np.maximum(age - 65, 0)
    )

    probability = 1 / (1 + np.exp(-np.clip(risk_score, -20, 20)))

    target = rng.binomial(1, probability)

    return pd.DataFrame({
        "customer_id": customers["customer_id"],
        "target": target
    })

