import argparse
import json

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    recall_score,
    precision_score,
)

from src.models.model_config import (
    ROOT_DIR,
    TEST_PATH,
    TARGET_COLUMN,
)

from src.models.mlflow_tracking import (
    configure_mlflow,
    get_mlflow_client,
    REGISTERED_MODEL_NAME,
)

QUALITY_GATE_PATH = (
    ROOT_DIR / "reports" / "quality_gate"
    / "quality_gate_result.json"
)

COMPARISON_DIR = ROOT_DIR / "reports" / "model_comparison"
COMPARISON_PATH = COMPARISON_DIR / "candidate_vs_production.json"

MIN_ROC_AUC = 0.75
MIN_RECALL = 0.60
MIN_PRECISION = 0.35

# Maximum tolerated performance regression.
MAX_REGRESSION = 0.01


def load_quality_gate():
    if not QUALITY_GATE_PATH.exists():
        raise FileNotFoundError(
            "Quality Gate report not found. Run quality_gate.py first."
        )

    with open(QUALITY_GATE_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_candidate_run(client, result):
    if result.get("training_type") != "candidate":
        raise RuntimeError("Registration blocked: not a Candidate run.")

    if result.get("status") != "PASSED":
        raise RuntimeError("Registration blocked: Quality Gate FAILED.")

    run_id = result.get("run_id")

    if not run_id:
        raise RuntimeError("Quality Gate report has no run_id.")

    run = client.get_run(run_id)

    if run.data.tags.get("training_type") != "candidate":
        raise RuntimeError("Registration blocked: MLflow run is not a Candidate.")

    if run.data.tags.get("quality_gate_status") != "PASSED":
        raise RuntimeError("Registration blocked: MLflow Quality Gate tag is not PASSED.")

    metrics = run.data.metrics

    checks = {
        "roc_auc": metrics.get("roc_auc", 0) >= MIN_ROC_AUC,
        "recall": metrics.get("recall", 0) >= MIN_RECALL,
        "precision": metrics.get("precision", 0) >= MIN_PRECISION,
    }

    if not all(checks.values()):
        raise RuntimeError(
            f"Registration blocked: Candidate metrics failed: {checks}"
        )

    return run


def register_candidate(client):
    result = load_quality_gate()
    run = validate_candidate_run(client, result)

    model_uri = f"runs:/{run.info.run_id}/model"

    print(f"Registering Candidate run: {run.info.run_id}")

    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
        await_registration_for=300,
    )

    version = str(model_version.version)

    tags = {
        "lifecycle_status": "Staging",
        "quality_gate_status": "PASSED",
        "training_type": "candidate",
        "source_model": result["model_name"],
        "source_run_id": run.info.run_id,
    }

    for key, value in tags.items():
        client.set_model_version_tag(
            REGISTERED_MODEL_NAME,
            version,
            key,
            str(value),
        )

    client.transition_model_version_stage(
        name=REGISTERED_MODEL_NAME,
        version=version,
        stage="Staging",
        archive_existing_versions=False,
    )

    print("\nCandidate registered successfully.")
    print(f"Model: {REGISTERED_MODEL_NAME}")
    print(f"Version: {version}")
    print("Stage: Staging")
    print("Production was NOT modified.")

    return version


def load_test_data():
    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_PATH}"
        )

    df = pd.read_csv(TEST_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError("Test dataset has no target column.")

    if df[TARGET_COLUMN].isnull().any():
        raise ValueError("Test target contains missing values.")

    X_test = df.drop(columns=[TARGET_COLUMN])
    y_test = df[TARGET_COLUMN].astype(int)

    if y_test.nunique() != 2:
        raise ValueError("Test dataset must contain both target classes.")

    return X_test, y_test


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
    }


def compare_candidate_with_production(client, candidate_version):
    candidate = client.get_model_version(
        REGISTERED_MODEL_NAME,
        candidate_version,
    )

    if candidate.current_stage != "Staging":
        raise RuntimeError(
            "Candidate must be in Staging before production evaluation."
        )

    if candidate.tags.get("quality_gate_status") != "PASSED":
        raise RuntimeError("Candidate did not pass Quality Gate.")

    production_versions = client.get_latest_versions(
        REGISTERED_MODEL_NAME,
        stages=["Production"],
    )

    if not production_versions:
        raise RuntimeError(
            "No current Production model exists. "
            "Initial production deployment requires a separate approval procedure."
        )

    production = production_versions[0]

    X_test, y_test = load_test_data()

    print("Loading Candidate model...")
    candidate_model = mlflow.sklearn.load_model(
        f"models:/{REGISTERED_MODEL_NAME}/{candidate_version}"
    )

    print("Loading current Production model...")
    production_model = mlflow.sklearn.load_model(
        f"models:/{REGISTERED_MODEL_NAME}/{production.version}"
    )

    candidate_metrics = evaluate_model(
        candidate_model,
        X_test,
        y_test,
    )

    production_metrics = evaluate_model(
        production_model,
        X_test,
        y_test,
    )

    comparisons = {}

    for metric in ("roc_auc", "recall", "precision"):
        candidate_value = candidate_metrics[metric]
        production_value = production_metrics[metric]

        comparisons[metric] = {
            "candidate": candidate_value,
            "production": production_value,
            "difference": candidate_value - production_value,
            "passed": (
                candidate_value >= production_value - MAX_REGRESSION
            ),
        }

    thresholds = {
        "roc_auc": candidate_metrics["roc_auc"] >= MIN_ROC_AUC,
        "recall": candidate_metrics["recall"] >= MIN_RECALL,
        "precision": candidate_metrics["precision"] >= MIN_PRECISION,
    }

    passed = (
        all(item["passed"] for item in comparisons.values())
        and all(thresholds.values())
    )

    result = {
        "candidate_version": str(candidate_version),
        "production_version": str(production.version),
        "test_rows": len(X_test),
        "candidate_metrics": candidate_metrics,
        "production_metrics": production_metrics,
        "comparisons": comparisons,
        "threshold_checks": thresholds,
        "max_regression": MAX_REGRESSION,
        "status": "PASSED" if passed else "FAILED",
        "production_promotion_authorized": False,
    }

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    with open(COMPARISON_PATH, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        candidate_version,
        "production_comparison_status",
        result["status"],
    )

    print("\nCandidate vs Production:")
    for metric, values in comparisons.items():
        print(
            f"{metric}: Candidate={values['candidate']:.4f} | "
            f"Production={values['production']:.4f} | "
            f"{'PASSED' if values['passed'] else 'FAILED'}"
        )

    print(f"\nComparison status: {result['status']}")
    print(f"Report: {COMPARISON_PATH}")

    if not passed:
        raise RuntimeError(
            "Candidate rejected: it did not satisfy production comparison."
        )

    return result


def promote_to_production(client, version):
    # Re-run the comparison immediately before promotion.
    comparison = compare_candidate_with_production(client, version)

    if comparison["status"] != "PASSED":
        raise RuntimeError("Production promotion blocked.")

    approval = input(
        "\nType PROMOTE to confirm production promotion: "
    ).strip()

    if approval != "PROMOTE":
        print("Promotion cancelled. Production remains unchanged.")
        return

    client.transition_model_version_stage(
        name=REGISTERED_MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version,
        "lifecycle_status",
        "Production",
    )

    print(f"Version {version} promoted to Production.")


def archive_version(client, version):
    client.transition_model_version_stage(
        name=REGISTERED_MODEL_NAME,
        version=version,
        stage="Archived",
        archive_existing_versions=False,
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version,
        "lifecycle_status",
        "Archived",
    )

    print(f"Version {version} archived.")


def main():
    parser = argparse.ArgumentParser(
        description="Credit Scoring Model Registry"
    )

    parser.add_argument(
        "--action",
        choices=["register", "compare", "production", "archive"],
        required=True,
    )

    parser.add_argument("--version", type=str)

    args = parser.parse_args()

    if args.action in ("compare", "production", "archive") and not args.version:
        parser.error("--version is required for this action.")

    configure_mlflow()
    client = get_mlflow_client()

    if args.action == "register":
        register_candidate(client)

    elif args.action == "compare":
        compare_candidate_with_production(client, args.version)

    elif args.action == "production":
        promote_to_production(client, args.version)

    elif args.action == "archive":
        archive_version(client, args.version)


if __name__ == "__main__":
    main()
