import json
import joblib

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
)

from src.features.feature_engineering import FinancialFeatureEngineer
from src.models.model_config import (
    VALIDATION_PATH,
    BASELINE_DIR,
    REPORT_DIR,
    TARGET_COLUMN,
)


def calculate_metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "threshold": threshold,
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(VALIDATION_PATH)

    y = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN])

    results = {}

    for model_path in BASELINE_DIR.glob("*.joblib"):
        model_name = model_path.stem

        model = joblib.load(model_path)

        probabilities = model.predict_proba(X)[:, 1]

        metrics = calculate_metrics(y, probabilities)

        results[model_name] = metrics

        predictions = (probabilities >= 0.5).astype(int)

        matrix = confusion_matrix(y, predictions)

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Non-default", "Default"],
        )

        display.plot()
        plt.title(f"Confusion Matrix - {model_name}")
        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"{model_name}_confusion_matrix.png"
        )
        plt.close()

        print(f"\n{model_name}")
        print(json.dumps(metrics, indent=4))

    with open(REPORT_DIR / "baseline_metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    comparison = pd.DataFrame(results).T

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv"
    )

    print("\nModel comparison:")
    print(comparison.sort_values("pr_auc", ascending=False))

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()