
import json
import os
import subprocess
from datetime import datetime, timezone
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

# Kafka configuration
topic = os.getenv("KAFKA_INPUT_TOPIC", "credit-events")
container = "credit-kafka"

# Test event with all MLflow model features
event = {
    "event_id": f"EVT-{uuid4().hex[:12]}",
    "customer_id": "CUST-000123",
    "loan_id": "LOAN-000123",
    "event_type": "PAYMENT_DELAY",
    "amount": 1500.0,
    "currency": "MAD",
    "event_timestamp": datetime.now(timezone.utc).isoformat(),
    "source": "phase07-test",
    "event_version": "1",

    # Model input features
    "age": 32,
    "annual_income": 120000.0,
    "employment_years": 8,
    "profession": "Software Engineer",
    "city": "Casablanca",
    "loan_amount": 80000.0,
    "loan_term": 36,
    "interest_rate": 7.5,
    "monthly_debt": 2500.0,
    "credit_history": 8.0,
    "credit_utilization": 0.35,
    "debt_to_income": 0.25,
    "previous_defaults": 0,
    "payment_delays_12m": 1,
    "successful_payments_12m": 11
}


def send_event():

    message = json.dumps(event)

    command = [
        "docker",
        "exec",
        "-i",
        container,
        "/opt/kafka/bin/kafka-console-producer.sh",
        "--bootstrap-server",
        "localhost:9092",
        "--topic",
        topic
    ]

    try:
        subprocess.run(
            command,
            input=message + "\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=30
        )

        print("Event successfully sent to Kafka.")
        print(json.dumps(event, indent=4))

    except subprocess.CalledProcessError as error:
        print("Kafka producer failed.")
        print(error.stderr)
        raise

    except subprocess.TimeoutExpired:
        print("Kafka producer timed out.")
        raise

    except FileNotFoundError:
        print("Docker command not found.")
        raise


if __name__ == "__main__":
    send_event()
