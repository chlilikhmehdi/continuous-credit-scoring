
import json
from datetime import datetime, timezone

from sqlalchemy.dialects.mysql import insert as mysql_insert

from app.database.connection import engine
from app.database.models import (
    Customer,
    CreditEvent,
    CreditPrediction,
    ModelVersion,
    SystemMetric,
)


def to_datetime(value):
    if value is None:
        return None

    if isinstance(value, datetime):
        result = value
    else:
        result = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

    if result.tzinfo is not None:
        result = result.astimezone(timezone.utc).replace(tzinfo=None)

    return result


def parse_raw_event(value):
    if value is None:
        return None

    if isinstance(value, dict):
        return value

    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {"raw": str(value)}


def persist_batch(predictions, events, batch_id):
    """
    Persist one Spark micro-batch in a single transaction.

    Duplicate events, predictions, model versions and metrics
    are ignored using MySQL unique constraints.
    """

    customers = {}
    event_rows = []
    model_rows = {}
    prediction_rows = []

    # 1. Prepare customers and source events
    for event in events:
        customer_id = event.get("customer_id")
        event_id = event.get("event_id")

        if customer_id:
            customers[customer_id] = {
                "customer_id": customer_id
            }

        if event_id and customer_id:
            event_rows.append({
                "event_id": event_id,
                "customer_id": customer_id,
                "event_type": event.get("event_type"),
                "event_timestamp": to_datetime(
                    event.get("event_timestamp")
                ),
                "raw_event": parse_raw_event(
                    event.get("raw_value")
                ),
            })

    # 2. Prepare predictions and model versions
    for prediction in predictions:
        customer_id = prediction["customer_id"]

        customers[customer_id] = {
            "customer_id": customer_id
        }

        model_key = (
            prediction["model_name"],
            str(prediction["model_version"])
        )

        model_rows[model_key] = {
            "model_name": model_key[0],
            "model_version": model_key[1],
            "model_uri": prediction.get("model_uri"),
        }

        prediction_rows.append({
            "prediction_id": prediction["prediction_id"],
            "event_id": prediction["event_id"],
            "customer_id": customer_id,
            "default_probability": float(
                prediction["default_probability"]
            ),
            "risk_level": prediction["risk_level"],
            "model_name": prediction["model_name"],
            "model_version": str(prediction["model_version"]),
            "model_uri": prediction.get("model_uri"),
            "prediction_timestamp": to_datetime(
                prediction["prediction_timestamp"]
            ),
            "batch_id": int(batch_id),
        })

    # 3. Prepare system metrics
    metrics = [
        {
            "batch_id": int(batch_id),
            "metric_name": "predictions_received",
            "metric_value": float(len(prediction_rows)),
        },
        {
            "batch_id": int(batch_id),
            "metric_name": "events_received",
            "metric_value": float(len(event_rows)),
        },
    ]

    inserted_predictions = 0

    # 4. Persist everything in one transaction
    with engine.begin() as connection:

        if customers:
            statement = (
                mysql_insert(Customer)
                .values(list(customers.values()))
                .prefix_with("IGNORE")
            )
            connection.execute(statement)

        if event_rows:
            statement = (
                mysql_insert(CreditEvent)
                .values(event_rows)
                .prefix_with("IGNORE")
            )
            connection.execute(statement)

        if model_rows:
            statement = (
                mysql_insert(ModelVersion)
                .values(list(model_rows.values()))
                .prefix_with("IGNORE")
            )
            connection.execute(statement)

        if prediction_rows:
            statement = (
                mysql_insert(CreditPrediction)
                .values(prediction_rows)
                .prefix_with("IGNORE")
            )
            result = connection.execute(statement)
            inserted_predictions = max(result.rowcount or 0, 0)

        statement = (
            mysql_insert(SystemMetric)
            .values(metrics)
            .prefix_with("IGNORE")
        )
        connection.execute(statement)

    return inserted_predictions
