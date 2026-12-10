"""Chargement du modèle entraîné utilisé par l'API."""

import joblib

from .config import MODEL_PATH


def load_model():
    """Charge le pipeline sérialisé ou demande son entraînement lorsqu'il manque."""
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run: python -m src.mlops_project.train")

    # joblib restaure le ColumnTransformer, le modèle et les transformations.
    return joblib.load(MODEL_PATH)
