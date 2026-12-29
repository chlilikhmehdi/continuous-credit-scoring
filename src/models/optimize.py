import json
import joblib

import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

from scipy.stats import randint, uniform

from src.features.feature_engineering import FinancialFeatureEngineer
from src.models.preprocessing import build_preprocessor
from src.models.model_config import (
    TRAIN_PATH,
    VALIDATION_PATH,
    BASELINE_DIR,
    PRODUCTION_DIR,
    OPTIMIZATION_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
)


def main():
    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)
    OPTIMIZATION_DIR.mkdir(parents=True, exist_ok=True)

    # Load train and validation datasets
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]

    X_validation = validation_df.drop(columns=[TARGET_COLUMN])
    y_validation = validation_df[TARGET_COLUMN]

    # Read baseline evaluation results
    comparison = pd.read_csv(
        OPTIMIZATION_DIR.parent
        / "model_evaluation/model_comparison.csv",
        index_col=0,
    )

    # Select the best baseline model by PR-AUC
    best_model_name = comparison["pr_auc"].idxmax()

    print("Selected model:", best_model_name)

    baseline_model = joblib.load(
        BASELINE_DIR / f"{best_model_name}.joblib"
    )

    classifier = baseline_model.named_steps["classifier"]

    pipeline = Pipeline(
        steps=[
            ("feature_engineering", FinancialFeatureEngineer()),
            (
                "preprocessing",
                build_preprocessor(
                    FinancialFeatureEngineer().fit_transform(X_train)
                ),
            ),
            ("classifier", classifier),
        ]
    )

    if best_model_name == "logistic_regression":
        parameters = {
            "classifier__C": uniform(0.01, 10),
            "classifier__solver": ["lbfgs"],
        }

    elif best_model_name == "decision_tree":
        parameters = {
            "classifier__max_depth": randint(3, 20),
            "classifier__min_samples_leaf": randint(5, 50),
            "classifier__min_samples_split": randint(2, 30),
        }

    elif best_model_name == "random_forest":
        parameters = {
            "classifier__n_estimators": randint(100, 400),
            "classifier__max_depth": randint(5, 25),
            "classifier__min_samples_leaf": randint(2, 30),
            "classifier__max_features": ["sqrt", "log2"],
        }

    elif best_model_name == "xgboost":
        parameters = {
            "classifier__n_estimators": randint(100, 400),
            "classifier__max_depth": randint(3, 9),
            "classifier__learning_rate": uniform(0.01, 0.2),
            "classifier__subsample": uniform(0.7, 0.3),
            "classifier__colsample_bytree": uniform(0.7, 0.3),
        }

    else:
        raise ValueError("Unsupported model.")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=15,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        random_state=RANDOM_STATE,
        refit=True,
    )

    print("\nStarting hyperparameter optimization...")

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    validation_probabilities = best_model.predict_proba(
        X_validation
    )[:, 1]

    validation_pr_auc = average_precision_score(
        y_validation,
        validation_probabilities,
    )

    model_path = PRODUCTION_DIR / "best_credit_scoring.joblib"

    joblib.dump(best_model, model_path)

    results = {
        "selected_baseline_model": best_model_name,
        "best_parameters": search.best_params_,
        "cross_validation_pr_auc": float(search.best_score_),
        "validation_pr_auc": float(validation_pr_auc),
        "model_path": str(model_path),
        "n_iterations": 15,
        "cv_folds": 5,
    }

    with open(
        OPTIMIZATION_DIR / "optimization_results.json",
        "w",
    ) as file:
        json.dump(results, file, indent=4, default=str)

    print("\nBest parameters:")
    print(search.best_params_)

    print("\nCross-validation PR-AUC:", search.best_score_)
    print("Validation PR-AUC:", validation_pr_auc)

    print("\nOptimized model saved:", model_path)


if __name__ == "__main__":
    main()