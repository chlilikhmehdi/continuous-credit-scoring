from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT_DIR / "data/processed/train.csv"
VALIDATION_PATH = ROOT_DIR / "data/processed/validation.csv"
TEST_PATH = ROOT_DIR / "data/processed/test.csv"

BASELINE_DIR = ROOT_DIR / "models/baseline"
CANDIDATE_DIR = ROOT_DIR / "models/candidates"
PRODUCTION_DIR = ROOT_DIR / "models/production"

REPORT_DIR = ROOT_DIR / "reports/model_evaluation"
OPTIMIZATION_DIR = ROOT_DIR / "reports/optimization"

TARGET_COLUMN = "target"

# Only features available in the generated dataset.
FEATURE_COLUMNS = [
    "age",
    "annual_income",
    "debt_to_income",
    "credit_utilization",
    "previous_defaults",
    "payment_delays_12m",
    "loan_to_income",
]

RANDOM_STATE = 42