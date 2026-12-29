
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


ROOT_DIR = Path(__file__).resolve().parents[2]

# Serveur MLflow
MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"

# Stockage local des artefacts, géré par le serveur MLflow
EXPERIMENT_NAME = "continuous-credit-scoring"
REGISTERED_MODEL_NAME = "CreditScoringModel"


def configure_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("MLflow configuration loaded.")
    print(f"Server: {MLFLOW_TRACKING_URI}")
    print(f"Experiment: {EXPERIMENT_NAME}")


def get_mlflow_client():
    return MlflowClient(
        tracking_uri=MLFLOW_TRACKING_URI
    )


if __name__ == "__main__":
    configure_mlflow()
