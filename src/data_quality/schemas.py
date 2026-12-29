
import pandas as pd
import pandera as pa
from pandera import Check, Column


CREDIT_SCHEMA = pa.DataFrameSchema(
    {
        "customer_id": Column(str, nullable=False, unique=True),

        "age": Column(
            int,
            Check.in_range(18, 100),
            nullable=False
        ),

        "annual_income": Column(
            float,
            Check.gt(0),
            nullable=False
        ),

        "employment_years": Column(
            int,
            Check.ge(0),
            nullable=False
        ),

        "profession": Column(
            str,
            Check.isin([
                "EMPLOYEE",
                "SELF_EMPLOYED",
                "PUBLIC_SECTOR",
                "BUSINESS_OWNER",
                "UNEMPLOYED"
            ]),
            nullable=False
        ),

        "city": Column(str, nullable=False),

        "loan_amount": Column(
            float,
            Check.gt(0),
            nullable=False
        ),

        "loan_term": Column(
            int,
            Check.isin([12, 24, 36, 48, 60, 72, 84, 120]),
            nullable=False
        ),

        "interest_rate": Column(
            float,
            Check.in_range(2, 20),
            nullable=False
        ),

        "monthly_debt": Column(
            float,
            Check.gt(0),
            nullable=False
        ),

        "credit_history": Column(
            float,
            Check.ge(0),
            nullable=False
        ),

        "credit_utilization": Column(
            float,
            Check.in_range(0, 1.5),
            nullable=False
        ),

        "debt_to_income": Column(
            float,
            Check.ge(0),
            nullable=False
        ),

        "previous_defaults": Column(
            int,
            Check.ge(0),
            nullable=False
        ),

        "payment_delays_12m": Column(
            int,
            Check.in_range(0, 12),
            nullable=False
        ),

        "successful_payments_12m": Column(
            int,
            Check.in_range(0, 12),
            nullable=False
        ),

        "target": Column(
            int,
            Check.isin([0, 1]),
            nullable=False
        )
    },
    checks=[
        Check(
            lambda df: (
                df["employment_years"] <= df["age"] - 18
            ),
            error="Employment years cannot exceed working age."
        ),
        Check(
            lambda df: (
                df["payment_delays_12m"]
                + df["successful_payments_12m"] == 12
            ),
            error="Payment history must total 12 months."
        )
    ],
    strict=True,
    coerce=True
)


def validate_schema(dataset: pd.DataFrame) -> pd.DataFrame:
    return CREDIT_SCHEMA.validate(
        dataset,
        lazy=True
    )
