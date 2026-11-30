import time
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .drift import generate_drift_report
from .model import load_model

app = FastAPI(title="Insurance Charges API", version="1.0.0")
requests = Counter("prediction_requests_total", "Prediction request count")
latency = Histogram("prediction_latency_seconds", "Prediction latency")


class PredictionInput(BaseModel):
    age: int = Field(ge=18, le=100)
    sex: str
    bmi: float = Field(gt=0)
    children: int = Field(ge=0)
    smoker: str
    region: str


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.post("/predict")
def predict(payload: PredictionInput):
    started = time.perf_counter()
    requests.inc()
    try:
        model = load_model()
        frame = pd.DataFrame([payload.model_dump()])
        value = float(model.predict(frame)[0])
        return {"predicted_charges": round(value, 2)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        latency.observe(time.perf_counter() - started)


@app.post("/drift")
def drift(payload: list[PredictionInput]):
    try:
        current = pd.DataFrame([item.model_dump() for item in payload])
        report = generate_drift_report(current)
        return {"drift_report": report}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
