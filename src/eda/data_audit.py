from pathlib import Path
import json

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data/raw/historical_customers.parquet"
REPORT_DIR = ROOT_DIR / "reports/eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("PHASE 04 - DATA AUDIT")
    print("=" * 60)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_parquet(DATA_PATH)

    print("\n1. Dataset shape")
    print(df.shape)

    print("\n2. Columns")
    print(df.columns.tolist())

    print("\n3. Data types")
    print(df.dtypes)

    print("\n4. First rows")
    print(df.head(5).to_string())

    print("\n5. Missing values")
    print(df.isnull().sum())

    print("\n6. Duplicate rows")
    print(df.duplicated().sum())

    if "target" not in df.columns:
        raise ValueError("The target column is missing.")

    print("\n7. Target distribution")
    print(df["target"].value_counts(dropna=False))

    print("\n8. Target proportions")
    print(df["target"].value_counts(normalize=True, dropna=False))

    print("\n9. Unique values per column")
    print(df.nunique(dropna=False))

    print("\n10. Numerical statistics")
    print(df.describe(include="all").transpose())

    report = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "missing_values": {
            key: int(value)
            for key, value in df.isnull().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "target_distribution": {
            str(key): int(value)
            for key, value in df["target"].value_counts(dropna=False).items()
        },
        "data_types": {
            key: str(value)
            for key, value in df.dtypes.items()
        },
    }

    report_path = REPORT_DIR / "data_audit.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"\nAudit report saved: {report_path}")


if __name__ == "__main__":
    main()