from datetime import datetime, timedelta
from pathlib import Path
import os
import subprocess
import sys

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_ROOT = Path(
    os.getenv("PROJECT_ROOT", "/opt/airflow/project")
)

CURRENT_DATA = os.getenv(
    "CURRENT_DATA_PATH",
    "data/drift/normal/dataset.csv",
)

REFERENCE_DATA = os.getenv(
    "REFERENCE_DATA_PATH",
    "data/processed/train.csv",
)

PYTHON = os.getenv("PROJECT_PYTHON", sys.executable)

default_args = {
    "owner": "credit-scoring",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def run_command(command):
    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
        env=os.environ.copy(),
    )


def run_drift_detection():
    run_command([
        PYTHON,
        "-m",
        "src.drift.drift_detection",
        "--reference",
        REFERENCE_DATA,
        "--current",
        CURRENT_DATA,
    ])


def generate_drift_report():
    run_command([
        PYTHON,
        "-m",
        "src.drift.drift_report",
    ])


def evaluate_retraining_decision():
    run_command([
        PYTHON,
        "-m",
        "src.drift.drift_decision",
    ])


with DAG(
    dag_id="credit_scoring_drift_monitoring",
    description="Daily credit scoring data drift monitoring",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["credit-scoring", "drift"],
) as dag:

    detect_drift = PythonOperator(
        task_id="detect_data_drift",
        python_callable=run_drift_detection,
    )

    report = PythonOperator(
        task_id="generate_drift_report",
        python_callable=generate_drift_report,
    )

    decision = PythonOperator(
        task_id="evaluate_retraining_eligibility",
        python_callable=evaluate_retraining_decision,
    )

    detect_drift >> report >> decision
