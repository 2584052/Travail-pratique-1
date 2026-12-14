"""API FastAPI pour prédire les frais d'assurance et surveiller la dérive."""

import time
import threading
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .drift import generate_drift_report
from .logging_pipeline import configure_api_logger
from .model import load_model

app = FastAPI(title="Insurance Charges API", version="1.0.0")
requests = Counter("prediction_requests_total", "Prediction request count")
latency = Histogram("prediction_latency_seconds", "Prediction latency")
http_requests = Counter(
    "http_requests_total",
    "HTTP requests served by endpoint and status",
    ["method", "path", "status_code"],
)
http_duration = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration by endpoint and status",
    ["method", "path", "status_code"],
    buckets=(0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 5, 10),
)
http_payload_bytes = Histogram(
    "http_request_payload_bytes",
    "HTTP payload size in bytes by endpoint",
    ["method", "path"],
    buckets=(0, 100, 300, 500, 1000, 2000, 5000, 10000),
)
prediction_values = Histogram(
    "prediction_value_dollars",
    "Predicted insurance charges distribution",
    buckets=(1000, 3000, 5000, 8000, 12000, 20000, 30000, 50000, 70000),
)
drift_reports = Counter(
    "drift_reports_total",
    "Total drift reports generated",
    ["status"],
)
drift_dataset_score = Gauge(
    "drift_dataset_score",
    "Share of drifted columns reported by Evidently",
)
drift_dataset_detected = Gauge(
    "drift_dataset_detected",
    "Dataset drift detection flag (1 detected, 0 not detected)",
)
drift_feature_score = Gauge(
    "drift_feature_score",
    "Feature-level drift score from Evidently",
    ["feature"],
)
logger = configure_api_logger()
training_lock = threading.Lock()


class PredictionInput(BaseModel):
    """Structure et contraintes de validation d'une demande de prédiction."""

    age: int = Field(ge=18, le=100)
    sex: str
    bmi: float = Field(gt=0)
    children: int = Field(ge=0)
    smoker: str
    region: str


def _extract_drift_summary(report: dict) -> tuple[bool | None, float | None, dict[str, float]]:
    metrics = report.get("metrics")
    if not isinstance(metrics, list):
        return None, None, {}

    for metric in metrics:
        if not isinstance(metric, dict):
            continue
        result = metric.get("result")
        if not isinstance(result, dict):
            continue

        has_drift_keys = any(
            key in result for key in ("dataset_drift", "share_of_drifted_columns", "drift_by_columns")
        )
        if not has_drift_keys:
            continue

        detected_raw = result.get("dataset_drift")
        detected = detected_raw if isinstance(detected_raw, bool) else None

        score_raw = result.get("share_of_drifted_columns")
        score = float(score_raw) if isinstance(score_raw, (int, float)) else None

        feature_scores: dict[str, float] = {}
        drift_by_columns = result.get("drift_by_columns")
        if isinstance(drift_by_columns, dict):
            for feature, details in drift_by_columns.items():
                if not isinstance(details, dict):
                    continue
                drift_score = details.get("drift_score")
                if isinstance(drift_score, (int, float)):
                    feature_scores[str(feature)] = float(drift_score)
                    continue
                drift_detected = details.get("drift_detected")
                if isinstance(drift_detected, bool):
                    feature_scores[str(feature)] = 1.0 if drift_detected else 0.0
        return detected, score, feature_scores

    return None, None, {}


@app.middleware("http")
async def log_request_lifecycle(request: Request, call_next):
    started = time.perf_counter()
    path = request.url.path
    method = request.method
    client_ip = request.client.host if request.client else "unknown"
    payload_size = len(await request.body()) if method in {"POST", "PUT", "PATCH"} else 0
    http_payload_bytes.labels(method=method, path=path).observe(payload_size)

    try:
        response = await call_next(request)
    except Exception as exc:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        http_requests.labels(method=method, path=path, status_code="500").inc()
        http_duration.labels(method=method, path=path, status_code="500").observe(duration_ms / 1000)
        logger.exception(
            "request failed",
            extra={
                "event": "request_failed",
                "path": path,
                "method": method,
                "status_code": 500,
                "duration_ms": duration_ms,
                "client_ip": client_ip,
                "error": str(exc),
            },
        )
        raise

    status_code = str(response.status_code)
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    http_requests.labels(method=method, path=path, status_code=status_code).inc()
    http_duration.labels(method=method, path=path, status_code=status_code).observe(duration_ms / 1000)
    logger.info(
        "request completed",
        extra={
            "event": "request_completed",
            "path": path,
            "method": method,
            "status_code": status_code,
            "duration_ms": duration_ms,
            "client_ip": client_ip,
        },
    )
    return response


@app.get("/health")
def health():
    """Indique si l'API est disponible et fournit l'heure UTC."""
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.post("/train")
def retrain_model():
    """Exécute un entraînement complet et crée une nouvelle version enregistrée."""
    if not training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Training already in progress")

    try:
        from .train import train

        result = train()
        logger.info(
            "model retraining completed",
            extra={
                "event": "model_retraining_completed",
                "path": "/train",
                "method": "POST",
                "status_code": 200,
                "selected_model": result["selected_model"],
                "model_run_id": result["run_id"],
                "registered_model_version": result.get("registered_model_version"),
            },
        )
        return {"status": "trained", **result}
    except Exception as exc:
        logger.exception(
            "model retraining failed",
            extra={
                "event": "model_retraining_failed",
                "path": "/train",
                "method": "POST",
                "status_code": 500,
                "error": str(exc),
            },
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        training_lock.release()


@app.post("/predict")
def predict(payload: PredictionInput):
    """Transforme l'entrée en tableau, puis retourne la charge estimée."""
    started = time.perf_counter()
    requests.inc()
    try:
        model = load_model()
        frame = pd.DataFrame([payload.model_dump()])
        value = float(model.predict(frame)[0])
        predicted_charges = round(value, 2)
        prediction_values.observe(predicted_charges)
        logger.info(
            "prediction completed",
            extra={
                "event": "prediction_completed",
                "path": "/predict",
                "method": "POST",
                "status_code": 200,
                "predicted_charges": predicted_charges,
            },
        )
        return {"predicted_charges": predicted_charges}
    except Exception as exc:
        logger.exception(
            "prediction failed",
            extra={
                "event": "prediction_failed",
                "path": "/predict",
                "method": "POST",
                "status_code": 500,
                "error": str(exc),
            },
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        latency.observe(time.perf_counter() - started)


@app.post("/drift/check")
def drift_check():
    """Génère un rapport Evidently à partir du jeu de données actuel."""
    try:
        from .data import load_data

        current = load_data().drop(columns=["charges"])
        report = generate_drift_report(current)
        logger.info(
            "drift report generated",
            extra={"event": "drift_report_generated", "path": "/drift/check", "status_code": 200},
        )
        return {"drift_report": report}
    except Exception as exc:
        logger.exception(
            "drift report failed",
            extra={"event": "drift_report_failed", "path": "/drift/check", "status_code": 500, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/drift")
def drift(payload: list[PredictionInput]):
    """Calcule un rapport Evidently à partir d'un lot d'observations."""
    try:
        current = pd.DataFrame([item.model_dump() for item in payload])
        report = generate_drift_report(current)
        detected, score, feature_scores = _extract_drift_summary(report)
        if detected is None:
            drift_reports.labels(status="unknown").inc()
        elif detected:
            drift_reports.labels(status="detected").inc()
            drift_dataset_detected.set(1)
        else:
            drift_reports.labels(status="clear").inc()
            drift_dataset_detected.set(0)

        if score is not None:
            drift_dataset_score.set(score)
        for feature, drift_score in feature_scores.items():
            drift_feature_score.labels(feature=feature).set(drift_score)

        logger.info(
            "drift report generated",
            extra={
                "event": "drift_report_generated",
                "path": "/drift",
                "method": "POST",
                "status_code": 200,
            },
        )
        return {"drift_report": report}
    except Exception as exc:
        drift_reports.labels(status="failed").inc()
        logger.exception(
            "drift report failed",
            extra={
                "event": "drift_report_failed",
                "path": "/drift",
                "method": "POST",
                "status_code": 500,
                "error": str(exc),
            },
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/alerts")
async def receive_alert(request: Request):
    """Receives Alertmanager webhook notifications and logs their structured payload."""
    payload = await request.json()
    alerts = payload.get("alerts", [])

    for alert in alerts:
        labels = alert.get("labels", {})
        annotations = alert.get("annotations", {})
        logger.warning(
            "alertmanager notification",
            extra={
                "event": "alertmanager_notification",
                "status_code": 200,
                "alert_name": labels.get("alertname", "unknown"),
                "severity": labels.get("severity", "unknown"),
                "alert_status": alert.get("status", "unknown"),
                "summary": annotations.get("summary", ""),
            },
        )

    return {"received_alerts": len(alerts)}


@app.get("/metrics")
def metrics():
    """Expose les compteurs Prometheus dans leur format texte standard."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
