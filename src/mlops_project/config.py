import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "insurance_projet.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
REFERENCE_PATH = PROJECT_ROOT / "artifacts" / "reference.parquet"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
MODEL_NAME = "insurance-charges"
TARGET = "charges"
FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
