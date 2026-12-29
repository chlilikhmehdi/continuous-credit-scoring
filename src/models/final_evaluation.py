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
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from src.models.model_config import (
    TEST_PATH,
    PRODUCTION_DIR,
    REPORT_DIR,
    TARGET_COLUMN,
)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = PRODUCTION_DIR / "best_credit_scoring.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Optimized model not found. Run optimize.py first."
        )

    model = joblib.load(model_path)

    df = pd.read_csv(TEST_PATH)

    X_test = df.drop(columns=[TARGET_COLUMN])
    y_test = df[TARGET_COLUMN]

    probabilities = model.predict_proba(X_test)[:, 1]

    threshold = 0.5
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_test, probabilities)
        ),
        "threshold": threshold,
    }

    matrix = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Non-default", "Default"],
    )

    display.plot()
    plt.title("Final Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "final_confusion_matrix.png")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title("Final ROC Curve")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "final_roc_curve.png")
    plt.close()

    PrecisionRecallDisplay.from_predictions(y_test, probabilities)
    plt.title("Final Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "final_pr_curve.png")
    plt.close()

    with open(REPORT_DIR / "final_test_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nFINAL TEST RESULTS")
    print(json.dumps(metrics, indent=4))

    print("\nConfusion Matrix:")
    print(matrix)

    tn, fp, fn, tp = matrix.ravel()

    print("\nTrue Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    print("\nFinal evaluation completed.")


if __name__ == "__main__":
    main()