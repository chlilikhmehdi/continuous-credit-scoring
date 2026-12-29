
#charger le dataset historique de la phase 02, exécuter les validations Pandera et les contrôles statistiques, puis produire le rapport JSON. Le pipeline retourne une erreur si la validation structurelle ou métier échoue.
import argparse
import sys
from pathlib import Path

import pandas as pd
import pandera as pa

from src.data_quality.schemas import validate_schema
from src.data_quality.quality_checks import run_quality_checks
from src.data_quality.quality_report import generate_quality_report


ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_DATASET = (
    ROOT_DIR / "data" / "raw" / "historical_customers.parquet"
)


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix == ".parquet":
        return pd.read_parquet(path)

    if path.suffix == ".csv":
        return pd.read_csv(path)

    raise ValueError("Supported formats: CSV and Parquet")


def validate_dataset(df: pd.DataFrame) -> tuple:
    try:
        validated_df = validate_schema(df)

        print("[PASSED] Pandera schema validation")

        return validated_df, "PASSED", []

    except pa.errors.SchemaErrors as error:
        errors = error.failure_cases.astype(str).to_dict(
            orient="records"
        )

        print("[FAILED] Pandera schema validation")

        return df, "FAILED", errors

    except pa.errors.SchemaError as error:
        print("[FAILED] Pandera schema validation")

        return df, "FAILED", [str(error)]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATASET
    )

    args = parser.parse_args()

    print("\n========== DATA QUALITY PIPELINE ==========\n")

    df = load_dataset(args.input)

    print(f"Dataset loaded: {df.shape}")

    validated_df, status, errors = validate_dataset(df)

    if status == "PASSED":
        quality_results = run_quality_checks(validated_df)
    else:
        quality_results = {
            "status": "SKIPPED",
            "reason": "Schema validation failed."
        }

    generate_quality_report(
        df=df,
        validation_status=status,
        validation_errors=errors,
        quality_results=quality_results
    )

    print("\n========== VALIDATION SUMMARY ==========")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Validation: {status}")

    if status == "FAILED":
        sys.exit(1)

    print("\nData quality pipeline completed successfully.")


if __name__ == "__main__":
    main()
