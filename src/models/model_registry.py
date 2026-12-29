
import argparse
import json
import time

import mlflow

from src.models.model_config import ROOT_DIR
from src.models.mlflow_tracking import (
    configure_mlflow,
    get_mlflow_client,
    REGISTERED_MODEL_NAME,
)

QUALITY_GATE_PATH = (
    ROOT_DIR
    / "reports"
    / "quality_gate"
    / "quality_gate_result.json"
)

MIN_ROC_AUC = 0.75
MIN_RECALL = 0.60
MIN_PRECISION = 0.35


def load_quality_gate():
    if not QUALITY_GATE_PATH.exists():
        raise FileNotFoundError(
            "Quality Gate report not found. "
            "Run quality_gate.py first."
        )

    with open(
        QUALITY_GATE_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def register_candidate(client):
    """Enregistre uniquement un modèle accepté."""

    result = load_quality_gate()

    if result["status"] != "PASSED":
        raise RuntimeError(
            "Registration blocked: Quality Gate FAILED."
        )

    run_id = result["run_id"]

    # Vérifier que le run existe.
    run = client.get_run(run_id)

    metrics = run.data.metrics

    if not (
        metrics.get("roc_auc", 0) >= MIN_ROC_AUC
        and metrics.get("recall", 0) >= MIN_RECALL
        and metrics.get("precision", 0) >= MIN_PRECISION
    ):
        raise RuntimeError(
            "Registration blocked: model metrics do not satisfy thresholds."
        )

    model_uri = f"runs:/{run_id}/model"

    print(f"Registering model from run: {run_id}")

    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
        await_registration_for=300,
    )

    version = model_version.version

    # Candidate est représenté par un tag.
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version,
        "lifecycle_status",
        "Candidate",
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version,
        "quality_gate_status",
        "PASSED",
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version,
        "source_model",
        result["model_name"],
    )

    # Promotion automatique vers Staging après validation.
    client.transition_model_version_stage(
        name=REGISTERED_MODEL_NAME,
        version=version,
        stage="Staging",
        archive_existing_versions=False,
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version,
        "lifecycle_status",
        "Staging",
    )

    print("\nModel registered successfully.")
    print(f"Registered model: {REGISTERED_MODEL_NAME}")
    print(f"Version: {version}")
    print("Stage: Staging")

    return version


def promote_to_production(client, version):
    """Promouvoit une version validée vers Production."""

    model_version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        version,
    )

    tags = model_version.tags

    if tags.get("quality_gate_status") != "PASSED":
        raise RuntimeError(
            "Production promotion blocked: Quality Gate not passed."
        )

    run = client.get_run(model_version.run_id)
    metrics = run.data.metrics

    checks = (
        metrics.get("roc_auc", 0) >= MIN_ROC_AUC
        and metrics.get("recall", 0) >= MIN_RECALL
        and metrics.get("precision", 0) >= MIN_PRECISION
    )

    if not checks:
        raise RuntimeError(
            "Production promotion blocked: invalid metrics."
        )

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
    """Archive une version du modèle."""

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
        choices=["register", "production", "archive"],
        required=True,
    )

    parser.add_argument(
        "--version",
        type=str,
        help="Model version for production or archive.",
    )

    args = parser.parse_args()

    if args.action in ["production", "archive"] and not args.version:
        parser.error("--version is required for this action.")

    configure_mlflow()
    client = get_mlflow_client()

    if args.action == "register":
        register_candidate(client)

    elif args.action == "production":
        promote_to_production(client, args.version)

    elif args.action == "archive":
        archive_version(client, args.version)


if __name__ == "__main__":
    main()
