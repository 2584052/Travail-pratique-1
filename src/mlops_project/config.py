"""Chemins, constantes et paramètres partagés par le projet."""

import os
from pathlib import Path

# Le fichier de configuration se trouve dans src/mlops_project ; deux niveaux
# remontent à la racine du dépôt, indépendamment du répertoire de lancement.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "insurance_projet.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
REFERENCE_PATH = PROJECT_ROOT / "artifacts" / "reference.parquet"

# Permet de basculer vers le serveur MLflow lancé par Docker Compose.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
MODEL_NAME = "insurance-charges"
TARGET = "charges"
FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    return value in {"1", "true", "yes", "on"}


LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://elasticsearch:9200")
ELASTICSEARCH_INDEX = os.getenv("ELASTICSEARCH_INDEX", "insurance-api-logs")
ELASTICSEARCH_LOGS_ENABLED = _env_flag("ELASTICSEARCH_LOGS_ENABLED", True)
