
from sqlalchemy import text

from app.database.connection import engine


def get_predictions_by_risk():
    """Count predictions grouped by risk level."""

    query = text("""
        SELECT
            risk_level,
            COUNT(*) AS total_predictions,
            ROUND(AVG(default_probability), 4) AS avg_probability
        FROM credit_predictions
        GROUP BY risk_level
        ORDER BY total_predictions DESC
    """)

    with engine.connect() as connection:
        return connection.execute(query).mappings().all()


def get_customer_prediction_history(customer_id):
    """Retrieve prediction history for one customer."""

    query = text("""
        SELECT
            event_id,
            customer_id,
            default_probability,
            risk_level,
            model_name,
            model_version,
            prediction_timestamp
        FROM credit_predictions
        WHERE customer_id = :customer_id
        ORDER BY prediction_timestamp DESC
    """)

    with engine.connect() as connection:
        return connection.execute(
            query,
            {"customer_id": customer_id}
        ).mappings().all()


def get_database_summary():
    """Return the number of records in each main table."""

    tables = [
        "customers",
        "credit_events",
        "credit_predictions",
        "model_versions",
        "system_metrics",
    ]

    summary = {}

    with engine.connect() as connection:
        for table in tables:
            result = connection.execute(
                text(f"SELECT COUNT(*) FROM {table}")
            )
            summary[table] = result.scalar_one()

    return summary
