
import numpy as np
import pandas as pd
from faker import Faker


def generate_customers(n_customers: int = 50000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fake = Faker()
    Faker.seed(seed)

    customer_ids = [f"CUST-{i:06d}" for i in range(1, n_customers + 1)]

    ages = np.clip(
        rng.normal(loc=40, scale=12, size=n_customers),
        18, 75
    ).astype(int)

    employment_years = np.array([
        rng.integers(0, min(age - 17, 41))
        for age in ages
    ])

    annual_income = np.exp(
        rng.normal(np.log(90000), 0.55, n_customers)
    )
    annual_income = np.clip(annual_income, 18000, 1000000)

    professions = [
        "EMPLOYEE",
        "SELF_EMPLOYED",
        "PUBLIC_SECTOR",
        "BUSINESS_OWNER",
        "UNEMPLOYED"
    ]

    profession = rng.choice(
        professions,
        size=n_customers,
        p=[0.50, 0.18, 0.18, 0.10, 0.04]
    )

    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "age": ages,
        "annual_income": np.round(annual_income, 2),
        "employment_years": employment_years,
        "profession": profession,
        "city": [fake.city() for _ in range(n_customers)]
    })

    return customers
