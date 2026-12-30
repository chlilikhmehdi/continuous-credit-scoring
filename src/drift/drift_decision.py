import argparse
import json
from pathlib import Path

from src.models.model_config import ROOT_DIR


REPORT_DIR = ROOT_DIR / "reports" / "drift"
DRIFT_PATH = REPORT_DIR / "drift_results.json"
DECISION_PATH = REPORT_DIR / "retraining_decision.json"

MIN_NEW_OBSERVATIONS = 1000

IMPORTANT_FEATURES = {
    "age",
    "annual_income",
    "debt_to_income",
    "credit_utilization",
    "previous_defaults",
    "payment_delays_12m",
    "loan_to_income",
}


def make_decision(
    drift_path=DRIFT_PATH,
    min_observations=MIN_NEW_OBSERVATIONS,
    labels_confirmed=False,
):
    drift_path = Path(drift_path)

    if not drift_path.exists():
        raise FileNotFoundError(
            f"Drift report not found: {drift_path}"
        )

    drift = json.loads(
        drift_path.read_text(encoding="utf-8")
    )

    drifted_important = (
        IMPORTANT_FEATURES.intersection(
            drift["drifted_features"]
        )
    )

    enough_observations = (
        drift["current_rows"] >= min_observations
    )

    labels_available = (
        drift["target_drift"]["available"]
        and labels_confirmed
    )

    significant_drift = len(drifted_important) >= 1

    should_retrain = (
        significant_drift
        and enough_observations
        and labels_available
    )

    reasons = []

    if not significant_drift:
        reasons.append(
            "No significant drift on important features."
        )

    if not enough_observations:
        reasons.append(
            f"Not enough observations: {drift['current_rows']} "
            f"(minimum: {min_observations})."
        )

    if not labels_available:
        reasons.append(
            "Labels are not confirmed. Continue monitoring."
        )

    if should_retrain:
        reasons.append(
            "Conditions met. Candidate training may start, "
            "but production promotion is not authorized."
        )

    result = {
        "should_retrain": bool(should_retrain),
        "status": (
            "RETRAINING_ELIGIBLE"
            if should_retrain
            else "CONTINUE_MONITORING"
        ),
        "drifted_important_features": sorted(
            drifted_important
        ),
        "significant_drift": bool(significant_drift),
        "enough_observations": bool(enough_observations),
        "labels_available": bool(labels_available),
        "current_observations": drift["current_rows"],
        "minimum_observations": min_observations,
        "reasons": reasons,
        "production_promotion_authorized": False,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    DECISION_PATH.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print("\n===== RETRAINING DECISION =====")
    print(f"Status: {result['status']}")
    print(f"Should retrain: {result['should_retrain']}")

    for reason in reasons:
        print(f"- {reason}")

    print(f"Decision report: {DECISION_PATH}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--min-observations",
        type=int,
        default=MIN_NEW_OBSERVATIONS,
    )

    parser.add_argument(
        "--labels-confirmed",
        action="store_true",
        help="Confirm that current labels are real and validated.",
    )

    args = parser.parse_args()

    make_decision(
        min_observations=args.min_observations,
        labels_confirmed=args.labels_confirmed,
    )
