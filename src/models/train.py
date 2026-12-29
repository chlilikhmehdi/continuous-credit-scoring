
import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from src.features.feature_engineering import FinancialFeatureEngineer
from src.models.preprocessing import build_preprocessor

from src.models.model_config import (
    TRAIN_PATH,
    BASELINE_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RANDOM_STATE,
)


def load_training_data():
    """
    Load and validate the training dataset.
    """

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    df = pd.read_csv(TRAIN_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' is missing."
        )

    # Check that all original features exist.
    required_columns = [
        column
        for column in FEATURE_COLUMNS
        if column != "loan_to_income"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing training features: {missing_columns}"
        )

    # Separate features and target.
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Validate target values.
    if y.isnull().any():
        raise ValueError("Target contains missing values.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only binary values: 0 and 1."
        )

    if y.nunique() != 2:
        raise ValueError(
            "Training dataset must contain both target classes."
        )

    # Check numeric input features.
    numeric_columns = [
        column
        for column in required_columns
        if pd.api.types.is_numeric_dtype(X[column])
    ]

    if not X[numeric_columns].apply(
        lambda column: pd.to_numeric(column, errors="coerce")
    ).notna().all().all():
        raise ValueError(
            "Numeric features contain invalid values."
        )

    return X, y


def build_models(y_train):
    """
    Create the four baseline classification models.

    XGBoost class imbalance ratio is calculated
    exclusively from the training target.
    """

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Both target classes must be present in training data."
        )

    scale_pos_weight = negative_count / positive_count

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "decision_tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),

        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    return models, scale_pos_weight


def build_model_pipeline(classifier, X_train):
    """
    Combine feature engineering, preprocessing
    and classification into one reusable pipeline.
    """

    # Determine preprocessing columns after feature engineering.
    engineered_X = FinancialFeatureEngineer().fit_transform(
        X_train
    )

    preprocessor = build_preprocessor(engineered_X)

    pipeline = Pipeline(
        steps=[
            (
                "feature_engineering",
                FinancialFeatureEngineer(),
            ),
            (
                "preprocessing",
                preprocessor,
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )

    return pipeline


def main():
    print("=" * 65)
    print("PHASE 04 - BASELINE MODEL TRAINING")
    print("=" * 65)

    # 1. Prepare output directory.
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Load training dataset.
    X_train, y_train = load_training_data()

    print("\n[1] Training dataset loaded")
    print(f"Number of rows: {len(X_train)}")
    print(f"Number of input columns: {len(X_train.columns)}")

    print("\n[2] Target distribution")
    print(y_train.value_counts())

    print("\nTarget proportions:")
    print(y_train.value_counts(normalize=True))

    # 3. Create models.
    models, scale_pos_weight = build_models(y_train)

    print("\n[3] Models to train")
    for model_name in models:
        print(f"- {model_name}")

    print(
        f"\nXGBoost scale_pos_weight: {scale_pos_weight:.4f}"
    )

    training_results = {}

    # 4. Train each model.
    for model_name, classifier in models.items():

        print("\n" + "-" * 65)
        print(f"Training model: {model_name}")
        print("-" * 65)

        pipeline = build_model_pipeline(
            classifier,
            X_train,
        )

        # Fit the complete pipeline using training data only.
        pipeline.fit(X_train, y_train)

        # 5. Save the complete pipeline.
        model_path = (
            BASELINE_DIR / f"{model_name}.joblib"
        )

        joblib.dump(pipeline, model_path)

        training_results[model_name] = {
            "model_name": model_name,
            "model_path": str(model_path),
            "training_rows": int(len(X_train)),
            "target_distribution": {
                str(key): int(value)
                for key, value in y_train.value_counts().items()
            },
            "features": FEATURE_COLUMNS,
            "random_state": RANDOM_STATE,
        }

        print(f"Model saved: {model_path}")

    # 6. Save training configuration.
    configuration = {
        "phase": "04",
        "task": "binary_credit_scoring",
        "target_column": TARGET_COLUMN,
        "training_dataset": str(TRAIN_PATH),
        "training_rows": int(len(X_train)),
        "feature_columns": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "xgboost_scale_pos_weight": scale_pos_weight,
        "training_date": datetime.now(
            timezone.utc
        ).isoformat(),
        "models": training_results,
    }

    config_path = BASELINE_DIR / "training_config.json"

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
    print("BASELINE TRAINING COMPLETED")
    print("=" * 65)

    print(f"\nModels directory: {BASELINE_DIR}")
    print(f"Configuration: {config_path}")
    print("\nAll four models have been trained and saved.")


if __name__ == "__main__":
    main()
