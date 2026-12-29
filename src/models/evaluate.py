
import json

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.models.model_config import (
    VALIDATION_PATH,
    BASELINE_DIR,
    REPORT_DIR,
    TARGET_COLUMN,
    FEATURE_COLUMNS,
)


MODEL_NAMES = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]


def load_validation_data():
    """Charge et vérifie le dataset de validation."""

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {VALIDATION_PATH}"
        )

    df = pd.read_csv(VALIDATION_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' is missing."
        )

    # loan_to_income est créé par le Feature Engineer.
    required_columns = [
        col for col in FEATURE_COLUMNS
        if col != "loan_to_income"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing validation features: {missing}"
        )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target contains missing values.")

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    return df, X, y


def evaluate_model(model_name, model, X, y):
    """Calcule les métriques d'évaluation d'un modèle."""

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "precision": precision_score(
            y, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, y_proba),
        "average_precision": average_precision_score(
            y, y_proba
        ),
    }

    report = classification_report(
        y,
        y_pred,
        labels=[0, 1],
        target_names=["no_risk", "risk"],
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y,
        y_pred,
        labels=[0, 1],
    )

    print(f"\nModel: {model_name}")
    print("-" * 55)

    for metric_name, value in metrics.items():
        print(f"{metric_name:22s}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    return metrics, report, matrix, y_pred


def main():
    print("=" * 65)
    print("PHASE 04 - BASELINE MODEL EVALUATION")
    print("=" * 65)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df, X_validation, y_validation = load_validation_data()

    print("\n[1] Validation dataset loaded")
    print(f"Number of rows: {len(df)}")
    print(f"Number of input columns: {X_validation.shape[1]}")

    print("\n[2] Target distribution")
    print(y_validation.value_counts().sort_index())

    all_metrics = []
    all_reports = {}
    all_matrices = {}
    predictions = pd.DataFrame(index=df.index)

    predictions["actual_target"] = y_validation

    if "customer_id" in df.columns:
        predictions.insert(
            0,
            "customer_id",
            df["customer_id"],
        )

    print("\n[3] Evaluating baseline models")

    for model_name in MODEL_NAMES:
        model_path = BASELINE_DIR / f"{model_name}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        print("\n" + "-" * 65)
        print(f"Loading model: {model_name}")

        model = joblib.load(model_path)

        metrics, report, matrix, y_pred = evaluate_model(
            model_name,
            model,
            X_validation,
            y_validation,
        )

        metrics["model"] = model_name
        all_metrics.append(metrics)

        all_reports[model_name] = report
        all_matrices[model_name] = matrix.tolist()

        predictions[f"{model_name}_prediction"] = y_pred

    # Comparaison des modèles.
    comparison = pd.DataFrame(all_metrics)
    comparison = comparison.sort_values(
        by="roc_auc",
        ascending=False,
    )

    comparison_path = REPORT_DIR / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    # Rapports détaillés.
    reports_path = REPORT_DIR / "classification_reports.json"

    with open(reports_path, "w", encoding="utf-8") as file:
        json.dump(all_reports, file, indent=4)

    # Matrices de confusion.
    matrices_path = REPORT_DIR / "confusion_matrices.json"

    with open(matrices_path, "w", encoding="utf-8") as file:
        json.dump(all_matrices, file, indent=4)

    # Prédictions de validation.
    predictions_path = REPORT_DIR / "validation_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "average_precision",
            ]
        ].to_string(index=False)
    )

    best_model = comparison.iloc[0]

    print("\nBest model according to ROC-AUC:")
    print(f"Model: {best_model['model']}")
    print(f"ROC-AUC: {best_model['roc_auc']:.4f}")

    print("\nReports saved:")
    print(f"- {comparison_path}")
    print(f"- {reports_path}")
    print(f"- {matrices_path}")
    print(f"- {predictions_path}")

    print("\n" + "=" * 65)
    print("BASELINE MODEL EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
