
import json
import os
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from pathlib import Path
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from src.models.model_config import (
    TRAIN_PATH,
    VALIDATION_PATH,
    BASELINE_DIR,
    REPORT_DIR,
    TARGET_COLUMN,
)

from src.models.mlflow_tracking import configure_mlflow


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAMES = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]

REGISTERED_MODEL_NAME = os.getenv(
    "MLFLOW_MODEL_NAME",
    "CreditScoringModel",
)


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():
    """Charge les datasets train et validation."""

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    X_train = train_df.drop(columns=[TARGET_COLUMN])

    X_validation = validation_df.drop(
        columns=[TARGET_COLUMN]
    )

    y_validation = validation_df[TARGET_COLUMN].astype(int)

    return (
        len(X_train),
        X_validation,
        y_validation,
    )


# ============================================================
# 2. EXTRACT MODEL PARAMETERS
# ============================================================

def get_model_parameters(
    model,
    train_size,
    validation_size,
):
    """Extrait les paramètres utiles du modèle."""

    classifier = model.named_steps["classifier"]

    model_params = classifier.get_params()

    params = {
        "algorithm": classifier.__class__.__name__,
        "train_size": train_size,
        "validation_size": validation_size,
        "random_seed": 42,
    }

    relevant_parameters = [
        "C",
        "max_iter",
        "max_depth",
        "min_samples_leaf",
        "min_samples_split",
        "n_estimators",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "scale_pos_weight",
        "class_weight",
        "eval_metric",
    ]

    for key in relevant_parameters:

        value = model_params.get(key)

        if value is not None:

            params[key] = (
                str(value)
                if isinstance(value, (dict, list, tuple))
                else value
            )

    return params


# ============================================================
# 3. CREATE EVALUATION ARTIFACTS
# ============================================================

def create_artifacts(
    model_name,
    y_true,
    y_pred,
    y_proba,
):
    """Crée les graphiques et rapports de chaque modèle."""

    output_dir = (
        REPORT_DIR
        / "mlflow_artifacts"
        / model_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["No risk", "Risk"],
        ax=ax,
        cmap="Blues",
    )

    ax.set_title(
        f"Confusion Matrix - {model_name}"
    )

    fig.tight_layout()

    confusion_path = (
        output_dir / "confusion_matrix.png"
    )

    fig.savefig(confusion_path)

    plt.close(fig)

    # --------------------------------------------------------
    # ROC Curve
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        y_true,
        y_proba,
        ax=ax,
        name=model_name,
    )

    ax.set_title(
        f"ROC Curve - {model_name}"
    )

    fig.tight_layout()

    roc_path = output_dir / "roc_curve.png"

    fig.savefig(roc_path)

    plt.close(fig)

    # --------------------------------------------------------
    # Classification Report
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["no_risk", "risk"],
        output_dict=True,
        zero_division=0,
    )

    report_path = (
        output_dir / "classification_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    return output_dir


# ============================================================
# 4. LOG MODEL WITH SIGNATURE
# ============================================================

def log_model_with_signature(
    model,
    X_validation,
):
    """
    Enregistre le modèle MLflow avec :
    - Input signature
    - Output signature
    - Input example
    """

    input_example = (
        X_validation
        .head(5)
        .copy()
    )

    # Predictions
    predictions = model.predict(
        input_example
    )

    # Infer signature
    signature = infer_signature(
        input_example,
        predictions,
    )

    # Log model
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        signature=signature,
        input_example=input_example,
    )

    print(
        "\nModel logged with input signature successfully."
    )

    return signature


# ============================================================
# 5. LOG OPTIONAL CONFIGURATION
# ============================================================

def log_training_configuration():
    """
    Enregistre training_config.json s'il existe.
    """

    config_path = Path(
        "config/training_config.json"
    )

    if config_path.exists():

        mlflow.log_artifact(
            str(config_path),
            artifact_path="configuration",
        )

        print(
            "Training configuration logged."
        )


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("PHASE 05 - MLFLOW EXPERIMENT LOGGING")
    print("=" * 65)

    # --------------------------------------------------------
    # MLflow configuration
    # --------------------------------------------------------

    configure_mlflow()

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    (
        train_size,
        X_validation,
        y_validation,
    ) = load_data()

    print(
        f"\nTraining rows: {train_size}"
    )

    print(
        f"Validation rows: {len(X_validation)}"
    )

    # Store results for model selection
    results = []

    # --------------------------------------------------------
    # Train model evaluation and logging
    # --------------------------------------------------------

    for model_name in MODEL_NAMES:

        model_path = (
            BASELINE_DIR
            / f"{model_name}.joblib"
        )

        if not model_path.exists():

            raise FileNotFoundError(
                f"Missing model: {model_path}"
            )

        print("\n" + "-" * 65)

        print(
            f"Logging model: {model_name}"
        )

        # Load trained model
        model = joblib.load(model_path)

        # Predictions
        y_pred = model.predict(
            X_validation
        )

        y_proba = model.predict_proba(
            X_validation
        )[:, 1]

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        metrics = {
            "accuracy": accuracy_score(
                y_validation,
                y_pred,
            ),

            "precision": precision_score(
                y_validation,
                y_pred,
                zero_division=0,
            ),

            "recall": recall_score(
                y_validation,
                y_pred,
                zero_division=0,
            ),

            "f1_score": f1_score(
                y_validation,
                y_pred,
                zero_division=0,
            ),

            "roc_auc": roc_auc_score(
                y_validation,
                y_proba,
            ),

            "pr_auc": average_precision_score(
                y_validation,
                y_proba,
            ),
        }

        # ----------------------------------------------------
        # Parameters
        # ----------------------------------------------------

        params = get_model_parameters(
            model,
            train_size,
            len(X_validation),
        )

        # ----------------------------------------------------
        # Evaluation artifacts
        # ----------------------------------------------------

        artifact_dir = create_artifacts(
            model_name,
            y_validation,
            y_pred,
            y_proba,
        )

        # ----------------------------------------------------
        # MLflow run
        # ----------------------------------------------------

        with mlflow.start_run(
            run_name=model_name
        ) as run:

            # Log parameters
            mlflow.log_params(params)

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log tags
            mlflow.set_tags({
                "model_name": model_name,
                "project": "continuous-credit-scoring",
                "phase": "05",
                "task": "credit_scoring",
            })

            # Log evaluation artifacts
            mlflow.log_artifacts(
                str(artifact_dir),
                artifact_path="evaluation",
            )

            # Log optional training configuration
            log_training_configuration()

            # Log model with signature
            log_model_with_signature(
                model,
                X_validation,
            )

            # Store run information
            results.append({
                "model_name": model_name,
                "run_id": run.info.run_id,
                "roc_auc": metrics["roc_auc"],
                "f1_score": metrics["f1_score"],
                "artifact_uri": run.info.artifact_uri,
            })

            print(
                f"\nRun ID: {run.info.run_id}"
            )

            print(
                f"ROC-AUC: {metrics['roc_auc']:.4f}"
            )

            print(
                f"F1-score: {metrics['f1_score']:.4f}"
            )

    # ========================================================
    # 7. BEST MODEL SELECTION
    # ========================================================

    print("\n" + "=" * 65)
    print("BEST MODEL SELECTION")
    print("=" * 65)

    best_model = max(
        results,
        key=lambda item: item["roc_auc"],
    )

    print(
        f"Best model: {best_model['model_name']}"
    )

    print(
        f"ROC-AUC: {best_model['roc_auc']:.4f}"
    )

    print(
        f"Run ID: {best_model['run_id']}"
    )

    # ========================================================
    # 8. REGISTER BEST MODEL
    # ========================================================

    print("\n" + "=" * 65)
    print("REGISTERING BEST MODEL")
    print("=" * 65)

    model_uri = (
        f"runs:/{best_model['run_id']}/model"
    )

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    print(
        "\nMODEL REGISTERED SUCCESSFULLY"
    )

    print(
        f"Registered model: {REGISTERED_MODEL_NAME}"
    )

    print(
        f"New version: {registered_model.version}"
    )

    # ========================================================
    # 9. VERIFY REGISTERED MODEL SIGNATURE
    # ========================================================

    print("\n" + "=" * 65)
    print("VERIFYING REGISTERED MODEL")
    print("=" * 65)

    client = MlflowClient()

    model_version = client.get_model_version(
        name=REGISTERED_MODEL_NAME,
        version=registered_model.version,
    )

    model_info = mlflow.models.get_model_info(
        model_version.source
    )

    print(
        f"Model name: {REGISTERED_MODEL_NAME}"
    )

    print(
        f"Model version: {registered_model.version}"
    )

    print(
        f"Model source: {model_version.source}"
    )

    print(
        f"Input signature: {model_info.signature}"
    )

    print(
        f"Model flavors: {list(model_info.flavors.keys())}"
    )

    if model_info.signature is None:

        raise ValueError(
            "Registered model has no input signature."
        )

    print(
        "\nInput signature verified successfully."
    )

    # ========================================================
    # 10. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("PHASE 05 - COMPLETED")
    print("=" * 65)

    print(
        f"Best model: {best_model['model_name']}"
    )

    print(
        f"Registered model: {REGISTERED_MODEL_NAME}"
    )

    print(
        f"Registered version: {registered_model.version}"
    )

    print(
        "Signature: VALID"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()
