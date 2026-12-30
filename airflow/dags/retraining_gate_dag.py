from datetime import datetime, timedelta
from pathlib import Path
import json
import os

from airflow import DAG
from airflow.operators.python import BranchPythonOperator
from airflow.operators.empty import EmptyOperator

PROJECT_ROOT = Path(
    os.getenv("PROJECT_ROOT", "/opt/airflow/project")
)

DECISION_FILE = (
    PROJECT_ROOT
    / "reports"
    / "drift"
    / "retraining_decision.json"
)

default_args = {
    "owner": "credit-scoring",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def choose_retraining_path():
    if not DECISION_FILE.exists():
        raise FileNotFoundError(
            f"Decision report not found: {DECISION_FILE}"
        )

    decision = json.loads(
        DECISION_FILE.read_text(encoding="utf-8")
    )

    if decision.get("should_retrain") is True:
        return "retraining_requires_manual_authorization"

    return "continue_monitoring"


with DAG(
    dag_id="credit_scoring_retraining_gate",
    description="Controls candidate retraining eligibility",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["credit-scoring", "retraining"],
) as dag:

    evaluate_gate = BranchPythonOperator(
        task_id="check_retraining_conditions",
        python_callable=choose_retraining_path,
    )

    authorized = EmptyOperator(
        task_id="retraining_requires_manual_authorization",
    )

    monitoring = EmptyOperator(
        task_id="continue_monitoring",
    )

    evaluate_gate >> [authorized, monitoring]
