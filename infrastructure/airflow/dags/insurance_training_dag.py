"""DAG toutes les cinq minutes : entraînement du modèle puis vérification de dérive."""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator


def run_training():
    """Demande à l'API de produire une nouvelle version du modèle."""
    import json
    import urllib.request

    request = urllib.request.Request(
        "http://api:8000/train",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600.0) as response:
        return json.loads(response.read().decode("utf-8"))


def run_drift_check():
    """Demande à l'API de comparer les données actuelles à la référence."""
    import json
    import urllib.request

    request = urllib.request.Request(
        "http://api:8000/drift/check",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600.0) as response:
        return json.loads(response.read().decode("utf-8"))


with DAG(
    "insurance_five_minute_training",
    start_date=datetime(2026, 1, 1),
    schedule="*/5 * * * *",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
) as dag:
    training = PythonOperator(task_id="train_model", python_callable=run_training)
    drift = PythonOperator(task_id="check_drift", python_callable=run_drift_check)

    # Le contrôle de dérive s'exécute uniquement après la fin de l'entraînement.
    training >> drift
