import json
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from mlflow.models import infer_signature

from src.models.train import (
    load_training_data,
    build_models,
    build_model_pipeline,
)

from src.models.model_config import (
    VALIDATION_PATH,
    CANDIDATE_DIR,
    TARGET_COLUMN,
    FEATURE_COLUMNS,
    RANDOM_STATE,
)

from src.models.mlflow_tracking import configure_mlflow


def load_validation_data():
    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {VALIDATION_PATH}"
        )

    df = pd.read_csv(VALIDATION_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError("Validation target is missing.")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    if y.isnull().any() or y.nunique() != 2:
        raise ValueError(
            "Validation target must contain both binary classes."
        )

    return X, y


def evaluate_model(model, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(f1_score(y, predictions)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(
            average_precision_score(y, probabilities)
        ),
    }


def main():
    print("=" * 65)
    print("PHASE 10 - CANDIDATE MODEL TRAINING")
    print("=" * 65)

    configure_mlflow()

    CANDIDATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X_train, y_train = load_training_data()
    X_validation, y_validation = load_validation_data()

    models, scale_pos_weight = build_models(y_train)

    results = {}

    for model_name, classifier in models.items():

        print("\n" + "-" * 65)
        print(f"Training candidate: {model_name}")
        print("-" * 65)

        pipeline = build_model_pipeline(
            classifier,
            X_train,
        )

        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(
            pipeline,
            X_validation,
            y_validation,
        )

        model_path = (
            CANDIDATE_DIR / f"{model_name}.joblib"
        )

        joblib.dump(pipeline, model_path)

        with mlflow.start_run(
            run_name=f"candidate_{model_name}"
        ) as run:

            mlflow.set_tags({
                "training_type": "candidate",
                "phase": "10",
                "model_name": model_name,
                "validation_status": "pending_quality_gate",
            })

            mlflow.log_params({
                "algorithm": model_name,
                "training_rows": len(X_train),
                "validation_rows": len(X_validation),
                "random_state": RANDOM_STATE,
                "scale_pos_weight": scale_pos_weight,
                "feature_count": len(FEATURE_COLUMNS),
            })

            mlflow.log_metrics(metrics)

            input_example = X_train.head(5)

            signature = infer_signature(
                input_example,
                pipeline.predict(input_example),
            )

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
            )

            mlflow.log_artifact(str(model_path))

            results[model_name] = {
                "run_id": run.info.run_id,
                "model_path": str(model_path),
                "metrics": metrics,
            }

        print(f"Saved: {model_path}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")

    configuration = {
        "training_type": "candidate",
        "phase": "10",
        "training_date": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
        "target_column": TARGET_COLUMN,
        "features": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "models": results,
    }

    config_path = (
        CANDIDATE_DIR / "candidate_training_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configuration,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("CANDIDATE TRAINING COMPLETED")
    print("=" * 65)
    print(f"Candidate directory: {CANDIDATE_DIR}")
    print(f"Configuration: {config_path}")
    print("Models are NOT registered or promoted automatically.")


if __name__ == "__main__":
    main()
