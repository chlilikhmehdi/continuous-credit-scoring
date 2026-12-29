#had fichier responsable ela lectures dyal configuration 
import os
from pathlib import Path


def get_config():

    return {
        "kafka_bootstrap": os.getenv(
            "KAFKA_BOOTSTRAP_SERVERS",
            "localhost:29092"
        ),

        "input_topic": os.getenv(
            "KAFKA_INPUT_TOPIC",
            "credit-events"
        ),

        "output_topic": os.getenv(
            "KAFKA_OUTPUT_TOPIC",
            "credit-predictions"
        ),

        "dlq_topic": os.getenv(
            "KAFKA_DLQ_TOPIC",
            "credit-dlq"
        ),

        "mlflow_uri": os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5001"
        ),

        "model_name": os.getenv(
            "MLFLOW_MODEL_NAME",
            "CreditScoringModel"
        ),

        "model_version": os.getenv(
            "MLFLOW_MODEL_VERSION",
            "2"
        ),

        "checkpoint": os.getenv(
            "SPARK_CHECKPOINT",
            "./spark/checkpoints/credit-scoring"
        ),

        "trigger": os.getenv(
            "SPARK_TRIGGER_INTERVAL",
            "5 seconds"
        ),

        "starting_offsets": os.getenv(
            "KAFKA_STARTING_OFFSETS",
            "earliest"
        ),

        "max_offsets": int(os.getenv(
            "KAFKA_MAX_OFFSETS_PER_TRIGGER",
            "1000"
        )),

        "low_threshold": float(os.getenv(
            "RISK_LOW_THRESHOLD",
            "0.30"
        )),

        "high_threshold": float(os.getenv(
            "RISK_HIGH_THRESHOLD",
            "0.60"
        ))
    }


def create_checkpoint_directory(config):

    Path(config["checkpoint"]).mkdir(
        parents=True,
        exist_ok=True
    )