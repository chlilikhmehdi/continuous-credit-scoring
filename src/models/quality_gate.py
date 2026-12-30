import json

from src.models.model_config import ROOT_DIR
from src.models.mlflow_tracking import (
    configure_mlflow,
    get_mlflow_client,
    EXPERIMENT_NAME,
)

MIN_ROC_AUC = 0.75
MIN_RECALL = 0.60
MIN_PRECISION = 0.35

QUALITY_GATE_DIR = ROOT_DIR / "reports" / "quality_gate"
QUALITY_GATE_PATH = QUALITY_GATE_DIR / "quality_gate_result.json"


def main():
    print("=" * 65)
    print("PHASE 10 - CANDIDATE MODEL QUALITY GATE")
    print("=" * 65)

    configure_mlflow()
    client = get_mlflow_client()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise RuntimeError(
            f"Experiment not found: {EXPERIMENT_NAME}"
        )

    # IMPORTANT: Only Candidate runs are eligible.
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.training_type = 'candidate'",
        order_by=["metrics.roc_auc DESC"],
        max_results=100,
    )

    if not runs:
        raise RuntimeError(
            "No Candidate runs found. Run candidate_train.py first."
        )

    # Select the best Candidate by ROC-AUC.
    best_run = runs[0]

    metrics = best_run.data.metrics
    model_name = best_run.data.tags.get("model_name", "unknown")

    roc_auc = metrics.get("roc_auc", 0)
    recall = metrics.get("recall", 0)
    precision = metrics.get("precision", 0)

    checks = {
        "roc_auc": roc_auc >= MIN_ROC_AUC,
        "recall": recall >= MIN_RECALL,
        "precision": precision >= MIN_PRECISION,
    }

    passed = all(checks.values())
    status = "PASSED" if passed else "FAILED"

    result = {
        "training_type": "candidate",
        "model_name": model_name,
        "run_id": best_run.info.run_id,
        "status": status,
        "metrics": {
            "roc_auc": roc_auc,
            "recall": recall,
            "precision": precision,
        },
        "thresholds": {
            "min_roc_auc": MIN_ROC_AUC,
            "min_recall": MIN_RECALL,
            "min_precision": MIN_PRECISION,
        },
        "checks": checks,
    }

    client.set_tag(
        best_run.info.run_id,
        "quality_gate_status",
        status,
    )

    QUALITY_GATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        QUALITY_GATE_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nSelected Candidate: {model_name}")
    print(f"Run ID: {best_run.info.run_id}")

    print("\nMetrics:")
    for name, value in result["metrics"].items():
        print(f"{name}: {value:.4f}")

    print("\nQuality checks:")
    for name, passed_check in checks.items():
        print(
            f"{name}: {'PASSED' if passed_check else 'FAILED'}"
        )

    print("\n" + "=" * 65)
    print(f"QUALITY GATE STATUS: {status}")
    print("=" * 65)
    print(f"Report: {QUALITY_GATE_PATH}")

    if not passed:
        raise SystemExit(
            "Candidate rejected. Registration is blocked."
        )


if __name__ == "__main__":
    main()
