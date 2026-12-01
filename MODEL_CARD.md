# Model Card — GridSense AI Forecasters & Anomaly Detectors

## Model Details
- **Primary Forecaster:** 2-layer PyTorch LSTM (`lookback=48`, hidden size `64`, MSE objective, EarlyStopping on Q3 2014 validation RMSE).
- **Tabular Companion (SHAP & Multi-Horizon):** LightGBM Regressor trained on `19` causal lag/rolling/calendar features (`n_jobs=1` for cross-platform OpenMP stability).
- **Statistical & Neural Anomaly Detectors:** Robust MAD Z-Score (`>3.5` threshold on one-step residuals), PyTorch Autoencoder (MSE reconstruction residual), Isolation Forest (`contamination=0.02`).

## Intended Use & Out-of-Scope Uses
- **Intended:** Short-term hourly substation/aggregator load planning (1h–7d) with conservative conformal prediction intervals (`91.89%–94.47%` empirical 90% coverage), plus statistical screening of unusual hourly residual swings.
- **Out-of-Scope:** Automated breaker tripping or safety-critical SCADA actuation without physical sensor corroboration; sub-hourly (<1h) transient protection; transferring directly to grids lacking exogenous weather/tariff signals when external weather shifts drive demand.

## Limitations & Calibration Notes
1. **No Weather/Tariff Features:** UCI ID 321 lacks ambient temperature, humidity, or tariff schedules; Q4 2014 cold/holiday anomalies increase peak errors (`4,702.35` kWh evening MAE vs `4,012.38` kWh off-peak).
2. **Aggregate Scale:** Models target aggregate 370-client load (`~220 MWh/h`), so individual meter (`MT_xxx`) volatility is higher than grid-total relative error (`1.64%` WAPE).
3. **Synthetic Fault Benchmark:** `PR-AUC = 0.9603` measures detection of injected amplitude spikes/surges, not real substation outage ground truth.
