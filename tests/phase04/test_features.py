import pandas as pd

from src.features.feature_engineering import FinancialFeatureEngineer


def test_loan_to_income_feature():
    df = pd.DataFrame({
        "annual_income": [100000.0, 200000.0],
        "loan_amount": [200000.0, 100000.0],
    })

    transformer = FinancialFeatureEngineer()

    result = transformer.fit_transform(df)

    assert "loan_to_income" in result.columns
    assert result.loc[0, "loan_to_income"] == 2.0
    assert result.loc[1, "loan_to_income"] == 0.5


def test_zero_income_returns_missing_ratio():
    df = pd.DataFrame({
        "annual_income": [0.0],
        "loan_amount": [10000.0],
    })

    transformer = FinancialFeatureEngineer()

    result = transformer.fit_transform(df)

    assert pd.isna(result.loc[0, "loan_to_income"])