"""Génération d'un rapport Evidently pour surveiller la dérive des données."""

import json

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from .config import REFERENCE_PATH


def generate_drift_report(current: pd.DataFrame) -> dict:
    """Compare les observations actuelles aux données de référence entraînées."""
    if not REFERENCE_PATH.exists():
        raise RuntimeError("Reference data missing. Train the model first.")
    reference = pd.read_parquet(REFERENCE_PATH)
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    output = json.loads(report.json())
    return output
