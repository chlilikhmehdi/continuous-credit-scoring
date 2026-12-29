
import json
import shutil
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from src.models.model_config import (
    ROOT_DIR,
    TRAIN_PATH,
    VALIDATION_PATH,
    BASELINE_DIR,
    REPORT_DIR,
    TARGET_COLUMN,
)

from src.models.mlflow_tracking import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
)


MODEL_NAMES = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]


def load_data():
    """Charge les datasets train et validation."""

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    X_validation = validation_df.drop(columns=[TARGET_COLUMN])

    y_validation = validation_df[TARGET_COLUMN].astype(int)

    return len(X_train), X_validation, y_validation


def get_model_parameters(model, train_size, validation_size):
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
            params[key] = str(value) if isinstance(
                value, (dict, list, tuple)
            ) else value

    return params


def create_artifacts(
    model_name,
    y_true,
    y_pred,
    y_proba,
):
    """Crée les graphiques et rapports de chaque modèle."""

    output_dir = (
        REPORT_DIR / "mlflow_artifacts" / model_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["No risk", "Risk"],
        ax=ax,
        cmap="Blues",
    )

    ax.set_title(f"Confusion Matrix - {model_name}")

    fig.tight_layout()

    confusion_path = output_dir / "confusion_matrix.png"
    fig.savefig(confusion_path)
    plt.close(fig)

    # Courbe ROC
    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        y_true,
        y_proba,
        ax=ax,
        name=model_name,
    )

    ax.set_title(f"ROC Curve - {model_name}")

    fig.tight_layout()

    roc_path = output_dir / "roc_curve.png"
    fig.savefig(roc_path)
    plt.close(fig)

    # Rapport de classification
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["no_risk", "risk"],
        output_dict=True,
        zero_division=0,
    )

    report_path = output_dir / "classification_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return output_dir


def main():
    print("=" * 65)
    print("PHASE 05 - MLFLOW EXPERIMENT LOGGING")
    print("=" * 65)

    configure_mlflow()

    train_size, X_validation, y_validation = load_data()

    print(f"\nTraining rows: {train_size}")
    print(f"Validation rows: {len(X_validation)}")

    for model_name in MODEL_NAMES:

        model_path = BASELINE_DIR / f"{model_name}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing model: {model_path}"
            )

        print("\n" + "-" * 65)
        print(f"Logging model: {model_name}")

        model = joblib.load(model_path)

        y_pred = model.predict(X_validation)
        y_proba = model.predict_proba(X_validation)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_validation, y_pred),
            "precision": precision_score(
                y_validation, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_validation, y_pred, zero_division=0
            ),
            "f1_score": f1_score(
                y_validation, y_pred, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_validation, y_proba
            ),
            "pr_auc": average_precision_score(
                y_validation, y_proba
            ),
        }

        params = get_model_parameters(
            model,
            train_size,
            len(X_validation),
        )

        artifact_dir = create_artifacts(
            model_name,
            y_validation,
            y_pred,
            y_proba,
        )

        with mlflow.start_run(
            run_name=model_name
        ) as run:

            mlflow.set_tags({
                "model_name": model_name,
                "model_family": params["algorithm"],
                "phase": "05",
                "dataset": "synthetic_credit_scoring",
            })

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            # Enregistrer le modèle dans les artefacts du run.
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
            )

            # Enregistrer les graphiques et rapports.
            mlflow.log_artifacts(
                str(artifact_dir),
                artifact_path="evaluation",
            )

            # Enregistrer la configuration de l'entraînement.
            training_config = BASELINE_DIR / "training_config.json"

            if training_config.exists():
                mlflow.log_artifact(
                    str(training_config),
                    artifact_path="configuration",
                )

            print(f"Run ID: {run.info.run_id}")

            for metric_name, value in metrics.items():
                print(f"{metric_name}: {value:.4f}")

    print("\n" + "=" * 65)
    print("ALL EXPERIMENTS LOGGED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
