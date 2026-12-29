import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class FinancialFeatureEngineer(BaseEstimator, TransformerMixin):
    """Generate financial features for credit scoring."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        required_columns = [
            "loan_amount",
            "annual_income",
        ]

        missing = [
            column for column in required_columns
            if column not in X.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns for feature engineering: {missing}"
            )

        X["loan_to_income"] = np.where(
            X["annual_income"] > 0,
            X["loan_amount"] / X["annual_income"],
            np.nan,
        )

        return X