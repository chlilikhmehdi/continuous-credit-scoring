
from sqlalchemy import text

from app.database.connection import engine
from app.database.prediction_writer import persist_predictions_batch


EVENT_ID = "EVT-IDEMPOTENCY-TEST"
CUSTOMER_ID = "CUST-IDEMPOTENCY-TEST"
BATCH_ID = 9999

prediction = {
    "prediction_id": f"{EVENT_ID}-model-3",
    "event_id": EVENT_ID,
    "customer_id": CUSTOMER_ID,
    "default_probability": 0.15,
    "risk_level": "LOW",
    "model_name": "CreditScoringModel",
    "model_version": "3",
    "model_uri": "models:/CreditScoringModel/3",
    "prediction_timestamp": "2026-12-30T10:30:00+00:00",
}

event = {
    "event_id": EVENT_ID,
    "customer_id": CUSTOMER_ID,
    "event_type": "PAYMENT_DELAY",
    "event_timestamp": "2026-12-30T10:29:00+00:00",
    "raw_value": {
        "amount": 1500,
        "currency": "MAD",
    },
}


def count_predictions():
    with engine.connect() as connection:
        result = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM credit_predictions
                WHERE event_id = :event_id
                  AND model_version = :model_version
            """),
            {
                "event_id": EVENT_ID,
                "model_version": "3",
            },
        )
        return result.scalar_one()


def main():
    print("\n========== IDEMPOTENCY TEST ==========\n")

    first = persist_predictions_batch(
        predictions=[prediction],
        events=[event],
        batch_id=BATCH_ID,
    )

    after_first = count_predictions()

    second = persist_predictions_batch(
        predictions=[prediction],
        events=[event],
        batch_id=BATCH_ID,
    )

    after_second = count_predictions()

    print(f"First insertion: {first}")
    print(f"Second insertion: {second}")
    print(f"Rows after first call: {after_first}")
    print(f"Rows after second call: {after_second}")

    assert after_first == 1
    assert after_second == 1
    assert first == 1
    assert second == 0

    print("\nIDEMPOTENCY TEST PASSED")


if __name__ == "__main__":
    main()
