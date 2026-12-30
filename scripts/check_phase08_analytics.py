
from app.database.analytics import (
    get_predictions_by_risk,
    get_customer_prediction_history,
    get_database_summary,
)


def main():
    print("\n========== PHASE 08 ANALYTICS ==========\n")

    # 1. Database summary
    print("DATABASE SUMMARY")

    summary = get_database_summary()

    for table, count in summary.items():
        print(f"{table}: {count}")

    # 2. Predictions grouped by risk
    print("\nPREDICTIONS BY RISK")

    risk_results = get_predictions_by_risk()

    for row in risk_results:
        print(
            f"Risk: {row['risk_level']} | "
            f"Total: {row['total_predictions']} | "
            f"Average probability: {row['avg_probability']}"
        )

    # 3. Customer prediction history
    customer_id = "CUST-000123"

    print(f"\nPREDICTION HISTORY: {customer_id}")

    history = get_customer_prediction_history(customer_id)

    for row in history:
        print(
            f"Event: {row['event_id']} | "
            f"Probability: {row['default_probability']:.4f} | "
            f"Risk: {row['risk_level']} | "
            f"Model: {row['model_name']} v{row['model_version']} | "
            f"Timestamp: {row['prediction_timestamp']}"
        )

    print(f"\nTotal customer predictions: {len(history)}")

    assert len(history) >= 3, (
        "Expected at least 3 predictions for CUST-000123"
    )

    print("\nANALYTICS TEST PASSED")


if __name__ == "__main__":
    main()
