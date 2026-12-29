import json
import uuid
import os

from datetime import datetime, timezone

from confluent_kafka import Producer


# --------------------------------------------------
# 1. Create financial event
# --------------------------------------------------

event = {

    "event_id": f"EVT-{uuid.uuid4().hex[:12]}",

    "customer_id": "CUST-000123",

    "loan_id": "LOAN-000123",

    "event_type": "PAYMENT_DELAY",

    "amount": 1500.0,

    "currency": "MAD",

    "event_timestamp": datetime.now(
        timezone.utc
    ).isoformat(),

    "source": "phase07-test",

    "event_version": "1"

}


# IMPORTANT:
# Add here ALL the exact features required
# by the registered MLflow model signature.
#
# Example only:
#
# event["feature_name_from_signature"] = value
#
# Do not use guessed feature names.


# --------------------------------------------------
# 2. Configure Kafka Producer
# --------------------------------------------------

producer = Producer({

    "bootstrap.servers": os.getenv(
        "KAFKA_BOOTSTRAP_SERVERS",
        "localhost:29092"
    ),

    "enable.idempotence": True,

    "acks": "all"

})


# --------------------------------------------------
# 3. Send event
# --------------------------------------------------

topic = os.getenv(
    "KAFKA_INPUT_TOPIC",
    "credit-events"
)


producer.produce(

    topic=topic,

    key=event["customer_id"],

    value=json.dumps(event)

)


# --------------------------------------------------
# 4. Wait for delivery
# --------------------------------------------------

remaining = producer.flush(10)

if remaining:
    raise RuntimeError(
        f"{remaining} messages were not delivered"
    )


print("Event successfully sent to Kafka.")

print(json.dumps(
    event,
    indent=4
))