"""FastAPI inference and monitoring service for GridSense AI."""

import json
from pathlib import Path
from typing import List
from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.config import BASE_DIR, DEMO_DIR, MODELS_DIR, PROCESSED_DIR

app = FastAPI(
    title="GridSense AI Energy Forecasting & Anomaly API",
    version="1.0.0",
    description="Hourly grid load forecasting (with conformal uncertainty) and anomaly detection API.",
)


class ForecastRequest(BaseModel):
    lags_and_calendar: List[float] = Field(
        ..., description="20-element feature vector matching model training schema."
    )


class AnomalyCheckRequest(BaseModel):
    actual_kwh: float = Field(..., ge=0.0)
    predicted_kwh: float = Field(..., ge=0.0)
    mad_scale: float = Field(default=6500.0, gt=0.0)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "gridsense-ai"}


@app.get("/models/metrics")
def model_metrics() -> dict:
    ev_path = BASE_DIR / "evidence.json"
    if not ev_path.exists():
        raise HTTPException(status_code=404, detail="evidence.json not found")
    return json.loads(ev_path.read_text(encoding="utf-8"))


@app.post("/forecast")
def predict_load(req: ForecastRequest) -> dict:
    bundle_path = MODELS_DIR / "best_tree_forecaster.joblib"
    if not bundle_path.exists():
        raise HTTPException(status_code=503, detail="Trained model artifact not found")
    bundle = joblib.load(bundle_path)
    expected = len(bundle["feature_cols"])
    if len(req.lags_and_calendar) != expected:
        raise HTTPException(
            status_code=422, detail=f"Expected {expected} features, got {len(req.lags_and_calendar)}"
        )
    x = np.asarray(req.lags_and_calendar, dtype=float).reshape(1, -1)
    pred = float(np.clip(bundle["model"].predict(x)[0], 0.0, None))
    q90 = float(bundle["q90"])
    return {
        "model": bundle["model_name"],
        "predicted_kwh": round(pred, 2),
        "pi90_lower_kwh": round(max(0.0, pred - q90), 2),
        "pi90_upper_kwh": round(pred + q90, 2),
    }


@app.post("/anomalies/check")
def check_anomaly(req: AnomalyCheckRequest) -> dict:
    residual = req.actual_kwh - req.predicted_kwh
    robust_z = abs(residual) / (1.4826 * req.mad_scale)
    return {
        "actual_kwh": req.actual_kwh,
        "predicted_kwh": req.predicted_kwh,
        "residual_kwh": round(residual, 2),
        "robust_z": round(robust_z, 3),
        "is_statistical_anomaly": robust_z > 3.5,
        "note": "Statistical anomaly flag only; requires physical meter verification before declaring a fault.",
    }


@app.get("/anomalies/recent")
def recent_anomalies(limit: int = 20) -> dict:
    pq = PROCESSED_DIR / "test_forecasts.parquet"
    csv_demo = DEMO_DIR / "test_forecasts_ccby4.csv"
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv_demo)
    flagged = df[df["natural_anomaly_flag"] == 1].tail(limit)
    return {
        "total_flagged_in_holdout": int((df["natural_anomaly_flag"] == 1).sum()),
        "records": flagged[["timestamp", "total_grid_kwh", "best_pred_kwh", "natural_residual_kwh"]].astype(str).to_dict(orient="records"),
    }
