"""Automated tests for GridSense AI forecasting, LSTM, anomaly detection, API, and n8n JSON."""

import json
from pathlib import Path
import sys
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from api.main import app
from src.anomaly import inject_synthetic_anomalies
from src.data_pipeline import _resolve_dst_and_hourly_aggregate
from src.features import engineer_grid_features
from src.forecasting import compute_forecast_metrics
from src.lstm_model import EnergyLSTM


def test_dst_hourly_aggregation_and_no_leakage():
    ts = pd.date_range("2012-03-24 22:00", periods=48, freq="15min")
    raw = pd.DataFrame({"MT_001": np.linspace(100.0, 200.0, len(ts))}, index=ts)
    hourly = _resolve_dst_and_hourly_aggregate(raw)
    assert len(hourly) >= 11

    grid_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2012-01-01", periods=250, freq="h"),
            "total_grid_kwh": np.arange(250, dtype=float) + 1000.0,
        }
    )
    feat1, cols = engineer_grid_features(grid_df)
    grid_pert = grid_df.copy()
    grid_pert.iloc[-1, grid_pert.columns.get_loc("total_grid_kwh")] = 999999.0
    feat2, _ = engineer_grid_features(grid_pert)
    pd.testing.assert_frame_equal(feat1.iloc[[-1]][cols], feat2.iloc[[-1]][cols])


def test_lstm_tensor_shapes_and_metrics():
    model = EnergyLSTM(input_size=19, hidden_size=32, num_layers=2)
    x = torch.randn(8, 24, 19)
    out = model(x)
    assert out.shape == (8,)

    m = compute_forecast_metrics(np.array([100.0, 200.0]), np.array([110.0, 190.0]))
    assert m["MAE"] == 10.0
    assert m["WAPE_pct"] == pytest.approx(6.67, abs=0.05)


def test_anomaly_injection_and_n8n_workflow_json():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2014-10-01", periods=2000, freq="h"),
            "total_grid_kwh": np.full(2000, 1000.0),
            "hour_sin": np.zeros(2000),
            "hour_cos": np.ones(2000),
            "is_weekend": np.zeros(2000, dtype=int),
        }
    )
    inj, labels = inject_synthetic_anomalies(df, np.full(2000, 1000.0))
    assert labels.sum() == 20 + 15 + 12

    wf = json.loads((BASE_DIR / "workflows" / "gridsense_anomaly_monitor_n8n.json").read_text())
    assert len(wf["nodes"]) >= 5


def test_fastapi_endpoints():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r_anom = client.post("/anomalies/check", json={"actual_kwh": 300000.0, "predicted_kwh": 200000.0, "mad_scale": 5000.0})
    assert r_anom.status_code == 200
    assert r_anom.json()["is_statistical_anomaly"] is True
