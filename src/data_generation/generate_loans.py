
import numpy as np
import pandas as pd


def generate_loans(
    customers: pd.DataFrame,
    seed: int = 42
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)
    n = len(customers)

    income = customers["annual_income"].to_numpy()
    age = customers["age"].to_numpy()

    loan_term = rng.choice(
        [12, 24, 36, 48, 60, 72, 84, 120],
        size=n,
        p=[0.05, 0.08, 0.18, 0.15, 0.25, 0.12, 0.10, 0.07]
    )

    loan_amount = income * rng.uniform(0.2, 3.5, n)
    loan_amount = np.clip(loan_amount, 3000, 1000000)

    interest_rate = np.clip(
        rng.normal(7.5, 2, n),
        2.0, 20.0
    )

    monthly_rate = interest_rate / 1200

    monthly_payment = (
        loan_amount * monthly_rate /
        (1 - (1 + monthly_rate) ** (-loan_term))
    )

    monthly_debt = monthly_payment + income / 12 * rng.uniform(0.02, 0.20, n)

    credit_utilization = np.clip(
        rng.beta(2, 4, n) +
        (loan_amount / income) * 0.08,
        0, 1.5
    )

    debt_to_income = monthly_debt / (income / 12)

    credit_history = np.clip(
        age - 18 + rng.normal(0, 3, n),
        0, 50
    ).round(1)

    return pd.DataFrame({
        "customer_id": customers["customer_id"],
        "loan_amount": np.round(loan_amount, 2),
        "loan_term": loan_term,
        "interest_rate": np.round(interest_rate, 2),
        "monthly_debt": np.round(monthly_debt, 2),
        "credit_history": credit_history,
        "credit_utilization": np.round(credit_utilization, 4),
        "debt_to_income": np.round(debt_to_income, 4)
    })
