from datetime import datetime, timedelta
from pathlib import Path
import os
import subprocess
import sys

from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator

PROJECT_ROOT = Path(
    os.getenv("PROJECT_ROOT", "/opt/airflow/project")
)

PYTHON = os.getenv("PROJECT_PYTHON", sys.executable)

default_args = {
    "owner": "credit-scoring",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def run_quality_gate():
    subprocess.run(
        [
            PYTHON,
            "-m",
            "src.models.quality_gate",
        ],
        cwd=PROJECT_ROOT,
        check=True,
        env=os.environ.copy(),
    )


def compare_candidate_with_production():
    version = Variable.get("CANDIDATE_MODEL_VERSION")

    if not version.isdigit():
        raise ValueError(
            "CANDIDATE_MODEL_VERSION must be a numeric model version."
        )

    subprocess.run(
        [
            PYTHON,
            "-m",
            "src.models.model_registry",
            "--action",
            "compare",
            "--version",
            version,
        ],
        cwd=PROJECT_ROOT,
        check=True,
        env=os.environ.copy(),
    )


with DAG(
    dag_id="credit_scoring_model_validation",
    description="Candidate quality gate and production comparison",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["credit-scoring", "mlflow", "validation"],
) as dag:

    start = EmptyOperator(
        task_id="start_validation"
    )

    quality_gate = PythonOperator(
        task_id="run_quality_gate",
        python_callable=run_quality_gate,
    )

    comparison = PythonOperator(
        task_id="compare_candidate_with_production",
        python_callable=compare_candidate_with_production,
    )

    manual_approval = EmptyOperator(
        task_id="manual_production_approval_required"
    )

    start >> quality_gate >> comparison >> manual_approval
