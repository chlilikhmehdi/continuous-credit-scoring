from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data/raw/historical_customers.parquet"
REPORT_DIR = ROOT_DIR / "reports/eda"
FIGURES_DIR = REPORT_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_parquet(DATA_PATH)

    print("Dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTarget distribution:")
    print(df["target"].value_counts())

    print("\nDescriptive statistics:")
    print(df.describe(include="all").transpose())

    # Target distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="target")
    plt.title("Credit Default Distribution")
    plt.xlabel("Default Target")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "target_distribution.png")
    plt.close()

    # Numerical distributions
    numeric_columns = df.select_dtypes(include="number").columns

    for column in numeric_columns:
        plt.figure(figsize=(7, 4))
        sns.histplot(df[column].dropna(), kde=True)
        plt.title(f"Distribution of {column}")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"{column}_distribution.png")
        plt.close()

    # Correlation matrix
    correlation = df[numeric_columns].corr()

    plt.figure(figsize=(14, 10))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm"
    )
    plt.title("Numerical Features Correlation")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_matrix.png")
    plt.close()

    report = {
        "shape": list(df.shape),
        "missing_values": df.isnull().sum().to_dict(),
        "target_distribution": df["target"].value_counts().to_dict(),
        "numeric_columns": numeric_columns.tolist(),
    }

    with open(REPORT_DIR / "eda_report.json", "w") as file:
        json.dump(report, file, indent=4, default=str)

    print("\nEDA completed.")


if __name__ == "__main__":
    main()