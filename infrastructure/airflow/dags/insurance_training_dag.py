from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator


def run_training():
    import subprocess
    subprocess.run(["python", "-m", "src.mlops_project.train"], check=True)


def run_drift_check():
    from src.mlops_project.data import load_data
    from src.mlops_project.drift import generate_drift_report
    generate_drift_report(load_data().drop(columns=["charges"]))


with DAG(
    "insurance_weekly_training",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
) as dag:
    training = PythonOperator(task_id="train_model", python_callable=run_training)
    drift = PythonOperator(task_id="check_drift", python_callable=run_drift_check)
    training >> drift
