
from app.database.repositories import persist_batch


def persist_predictions_batch(predictions, events, batch_id):
    """
    Persist Spark predictions and source events into MySQL.
    Exceptions are propagated to Spark.
    """

    inserted = persist_batch(
        predictions=predictions,
        events=events,
        batch_id=batch_id,
    )

    print(
        f"MySQL batch {batch_id}: "
        f"{inserted} new predictions inserted."
    )

    return inserted
