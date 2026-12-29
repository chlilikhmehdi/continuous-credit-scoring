import argparse
import json
import joblib
import pandas as pd

from src.models.model_config import PRODUCTION_DIR


def predict_default(customer_data):
    model_path = PRODUCTION_DIR / "best_credit_scoring.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run training and optimization first."
        )

    model = joblib.load(model_path)

    customer = pd.DataFrame([customer_data])

    probability = float(
        model.predict_proba(customer)[0, 1]
    )

    return {
        "default_probability": probability,
        "default_probability_percent": round(probability * 100, 2),
        "prediction_at_threshold_0_5": int(probability >= 0.5),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--customer",
        type=str,
        required=True,
        help="Customer information as JSON",
    )

    args = parser.parse_args()

    customer_data = json.loads(args.customer)

    result = predict_default(customer_data)

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()