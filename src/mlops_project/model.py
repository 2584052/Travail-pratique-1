import joblib

from .config import MODEL_PATH


def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run: python -m src.mlops_project.train")
    return joblib.load(MODEL_PATH)
