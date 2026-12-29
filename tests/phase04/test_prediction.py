import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.features.feature_engineering import FinancialFeatureEngineer
from src.models.preprocessing import build_preprocessor


def test_pipeline_returns_probability():
    X = pd.DataFrame({
        "age": [25, 35, 45, 55, 30, 40, 50, 60],
        "annual_income": [
            40000, 60000, 80000, 100000,
            45000, 70000, 90000, 110000
        ],
        "debt_to_income": [
            0.8, 0.6, 0.4, 0.3,
            0.9, 0.5, 0.35, 0.25
        ],
        "credit_utilization": [
            0.8, 0.6, 0.4, 0.2,
            0.9, 0.5, 0.3, 0.2
        ],
        "previous_defaults": [2, 1, 0, 0, 3, 1, 0, 0],
        "payment_delays_12m": [5, 3, 1, 0, 6, 2, 1, 0],
        "loan_amount": [
            80000, 100000, 120000, 150000,
            90000, 110000, 130000, 160000
        ],
    })

    y = pd.Series([1, 1, 0, 0, 1, 1, 0, 0])

    pipeline = Pipeline([
        ("feature_engineering", FinancialFeatureEngineer()),
        (
            "preprocessing",
            build_preprocessor(
                FinancialFeatureEngineer().fit_transform(X)
            ),
        ),
        ("classifier", LogisticRegression()),
    ])

    pipeline.fit(X, y)

    probabilities = pipeline.predict_proba(X)

    assert probabilities.shape == (8, 2)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert abs(probabilities.sum(axis=1) - 1).max() < 1e-8