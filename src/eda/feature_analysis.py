from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data/raw/historical_customers.parquet"
OUTPUT_DIR = ROOT_DIR / "reports/eda/figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_parquet(DATA_PATH)

    numeric_columns = df.select_dtypes(include="number").columns.tolist()

    numeric_features = [
        column for column in numeric_columns
        if column not in ["target"]
    ]

    # Compare numerical features by target
    for column in numeric_features:
        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="target",
            y=column
        )

        plt.title(f"{column} vs Default")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{column}_vs_target.png")
        plt.close()

    # Default rates by categorical features
    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in categorical_columns:
        if df[column].nunique() > 30:
            continue

        default_rate = (
            df.groupby(column, dropna=False)["target"]
            .mean()
            .sort_values(ascending=False)
        )

        plt.figure(figsize=(10, 5))
        default_rate.plot(kind="bar")

        plt.title(f"Default Rate by {column}")
        plt.ylabel("Default Rate")
        plt.tight_layout()

        plt.savefig(OUTPUT_DIR / f"{column}_default_rate.png")
        plt.close()

    # Outlier analysis using IQR
    outlier_report = {}

    for column in numeric_features:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = (
            (df[column] < lower) |
            (df[column] > upper)
        ).sum()

        outlier_report[column] = int(count)

    print("Outlier counts:")
    print(outlier_report)

    print("\nFeature analysis completed.")


if __name__ == "__main__":
    main()
    