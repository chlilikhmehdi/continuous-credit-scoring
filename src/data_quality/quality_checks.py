
#effectuer les contrôles statistiques complémentaires que le schéma Pandera ne couvre pas : valeurs manquantes, doublons, valeurs aberrantes et déséquilibre des classes.
import pandas as pd


def check_missing_values(df: pd.DataFrame) -> dict:
    missing = df.isnull().sum()

    return {
        "total_missing_values": int(missing.sum()),
        "columns_with_missing_values": {
            col: int(value)
            for col, value in missing.items()
            if value > 0
        }
    }


def check_duplicates(df: pd.DataFrame) -> dict:
    return {
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(
            df["customer_id"].duplicated().sum()
        )
    }


def check_outliers(df: pd.DataFrame) -> dict:
    numerical_columns = [
        "age",
        "annual_income",
        "employment_years",
        "loan_amount",
        "interest_rate",
        "monthly_debt",
        "credit_history",
        "credit_utilization",
        "debt_to_income"
    ]

    results = {}

    for column in numerical_columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        results[column] = {
            "outlier_count": int(len(outliers)),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound)
        }

    return results


def check_target_distribution(df: pd.DataFrame) -> dict:
    distribution = df["target"].value_counts(normalize=True)

    return {
        "class_distribution": {
            str(label): round(float(value), 4)
            for label, value in distribution.items()
        },
        "class_counts": {
            str(label): int(value)
            for label, value in df["target"].value_counts().items()
        },
        "imbalance_ratio": (
            round(
                float(distribution.max() / distribution.min()), 2
            )
            if len(distribution) == 2 and distribution.min() > 0
            else None
        )
    }


def check_numeric_distributions(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include="number")

    return {
        column: {
            key: float(value)
            for key, value in numeric[column].describe().items()
        }
        for column in numeric.columns
    }


def run_quality_checks(df: pd.DataFrame) -> dict:
    return {
        "missing_values": check_missing_values(df),
        "duplicates": check_duplicates(df),
        "outliers": check_outliers(df),
        "target_distribution": check_target_distribution(df),
        "numeric_distributions": check_numeric_distributions(df)
    }
