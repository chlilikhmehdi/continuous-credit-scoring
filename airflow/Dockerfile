FROM apache/airflow:2.10.5-python3.12

USER root

COPY airflow/requirements-airflow.txt /requirements-airflow.txt

RUN python -m venv /opt/project-venv \
    && /opt/project-venv/bin/pip install --no-cache-dir \
       -r /requirements-airflow.txt

USER airflow
