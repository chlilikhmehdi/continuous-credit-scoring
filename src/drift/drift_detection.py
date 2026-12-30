import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency

from src.models.model_config import (
    ROOT_DIR,
    TRAIN_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.features.feature_engineering import FinancialFeatureEngineer
from src.data_quality.schemas import validate_schema


REPORT_DIR = ROOT_DIR / "reports" / "drift"
IMPORTANT_FEATURES = [
    "age",
    "annual_income",
    "debt_to_income",
    "credit_utilization",
    "previous_defaults",
    "payment_delays_12m",
    "loan_to_income",
]

KS_P_VALUE_THRESHOLD = 0.05
KS_STATISTIC_THRESHOLD = 0.10


def load_dataset(path):
    path = Path(path)

    if not path.is_absolute():
        path = ROOT_DIR / path

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    # Validate the financial data even when production labels
    # are not available yet.
    validation_df = df.copy()

    if TARGET_COLUMN not in validation_df.columns:
        validation_df[TARGET_COLUMN] = 0

    validate_schema(validation_df)

    # Return the original dataset without adding a fake target.
    return df


def prepare_features(df):
    """Apply the same feature engineering used by the ML pipeline."""
    X = df.drop(columns=[TARGET_COLUMN], errors="ignore").copy()

    X = FinancialFeatureEngineer().fit_transform(X)

    missing = [c for c in FEATURE_COLUMNS if c not in X.columns]
    if missing:
        raise ValueError(f"Missing model features: {missing}")

    X = X[FEATURE_COLUMNS].copy()

    if X.isnull().any().any():
        raise ValueError("Model features contain missing values.")

    return X


def compare_target(reference, current):
    """Monitor label distribution separately from input feature drift."""
    if TARGET_COLUMN not in reference or TARGET_COLUMN not in current:
        return {
            "available": False,
            "drift_detected": None,
            "reference_distribution": {},
            "current_distribution": {},
            "p_value": None,
        }

    ref_counts = reference[TARGET_COLUMN].value_counts()
    cur_counts = current[TARGET_COLUMN].value_counts()

    classes = sorted(set(ref_counts.index) | set(cur_counts.index))

    ref_values = [int(ref_counts.get(c, 0)) for c in classes]
    cur_values = [int(cur_counts.get(c, 0)) for c in classes]

    table = [ref_values, cur_values]

    try:
        _, p_value, _, _ = chi2_contingency(table)
    except ValueError:
        p_value = 1.0

    return {
        "available": bool(
            reference[TARGET_COLUMN].notna().all()
            and current[TARGET_COLUMN].notna().all()
        ),
        "drift_detected": bool(p_value < 0.05),
        "p_value": float(p_value),
        "reference_distribution": {
            str(k): float(v)
            for k, v in reference[TARGET_COLUMN].value_counts(
                normalize=True
            ).to_dict().items()
        },
        "current_distribution": {
            str(k): float(v)
            for k, v in current[TARGET_COLUMN].value_counts(
                normalize=True
            ).to_dict().items()
        },
    }


def detect_drift(reference_path=TRAIN_PATH, current_path=None):
    if current_path is None:
        raise ValueError("current_path is required.")

    reference = load_dataset(reference_path)
    current = load_dataset(current_path)

    reference_features = prepare_features(reference)
    current_features = prepare_features(current)

    results = []

    for feature in FEATURE_COLUMNS:
        ref_values = reference_features[feature].dropna()
        cur_values = current_features[feature].dropna()

        # All current model features are numerical.
        statistic, p_value = ks_2samp(
            ref_values,
            cur_values,
            alternative="two-sided",
            method="auto",
        )

        drifted = (
            p_value < KS_P_VALUE_THRESHOLD
            and statistic >= KS_STATISTIC_THRESHOLD
        )

        results.append({
            "feature": feature,
            "type": "numerical",
            "test": "Kolmogorov-Smirnov",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": bool(drifted),
            "reference_mean": float(ref_values.mean()),
            "current_mean": float(cur_values.mean()),
            "reference_std": float(ref_values.std()),
            "current_std": float(cur_values.std()),
            "reference_rows": int(len(ref_values)),
            "current_rows": int(len(cur_values)),
        })

    drifted_features = [
        item["feature"]
        for item in results
        if item["drift_detected"]
    ]

    target_result = compare_target(reference, current)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_path": str(reference_path),
        "current_path": str(current_path),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "features_tested": len(results),
        "drifted_features": drifted_features,
        "drifted_features_count": len(drifted_features),
        "drift_percentage": (
            len(drifted_features) / len(results) * 100
        ),
        "feature_drift_detected": bool(drifted_features),
        "target_drift": target_result,
        "thresholds": {
            "ks_p_value": KS_P_VALUE_THRESHOLD,
            "ks_statistic": KS_STATISTIC_THRESHOLD,
        },
        "features": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "drift_results.json"
    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n===== DRIFT DETECTION =====")
    print(f"Reference rows: {len(reference)}")
    print(f"Current rows:   {len(current)}")
    print(f"Features tested: {len(results)}")
    print(f"Drifted features: {drifted_features}")
    print(f"Drift percentage: {report['drift_percentage']:.2f}%")
    print(f"Target drift: {target_result['drift_detected']}")
    print(f"JSON report: {output_path}")

    # Evidently HTML report. KS results above remain the decision source.
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset

        evidently_report = Report(metrics=[DataDriftPreset()])
        evidently_report.run(
            reference_data=reference_features,
            current_data=current_features,
        )

        evidently_path = REPORT_DIR / "evidently_drift_report.html"
        evidently_report.save_html(str(evidently_path))
        print(f"Evidently report: {evidently_path}")

    except Exception as exc:
        print(f"Evidently report could not be generated: {exc}")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference",
        default=str(TRAIN_PATH),
    )
    parser.add_argument(
        "--current",
        required=True,
    )
    args = parser.parse_args()

    detect_drift(args.reference, args.current)


if __name__ == "__main__":
    main()
