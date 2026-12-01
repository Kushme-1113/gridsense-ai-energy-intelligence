# Technical Report — GridSense AI

## 1. Objective & Temporal Validation Design
GridSense AI forecasts aggregate hourly electrical grid consumption (`total_grid_kwh`) and detects statistical load deviations using strictly chronological splits without lookahead leakage:
- **Train:** `2012-01-08 00:00:00` to `2014-06-30 23:00:00` (`21,720` hours)
- **Validation (EarlyStopping & Conformal Calibration):** `2014-07-01 00:00:00` to `2014-09-30 23:00:00` (`2,208` hours)
- **Holdout Test:** `2014-10-01 00:00:00` to `2014-12-31 23:00:00` (`2,208` hours)

## 2. Feature Engineering & Sequence Modeling
- **Tabular Feature Matrix (`19` causal features):** Lags (`1h, 2h, 3h, 24h, 48h, 168h`), shifted rolling statistics (`roll_mean_24h`, `roll_std_24h`, `roll_max_24h`, `roll_mean_168h` computed on `y.shift(1)`), and cyclical Fourier calendar terms (`hour_sin/cos`, `dow_sin/cos`, `month_sin/cos`) plus weekend/night flags and `active_clients`.
- **Deep Learning Forecaster:** 2-layer PyTorch LSTM (`lookback = 48h`, `mps` acceleration, `epochs_ran = 24`, `55.15s` training time, `0.0174 ms/sample` batch inference latency) outperformed all tabular models on Q4 2014 holdout (`RMSE = 5,546.69` kWh, `MAE = 3,472.66` kWh, `sMAPE = 1.74%`, `WAPE = 1.64%`).

## 3. Multi-Horizon Walk-Forward Backtesting (LightGBM)
Evaluating real operational forecast decay when ground truth future hours are unavailable:
- `1h` ahead: `MAE = 4,156.12`, `RMSE = 6,444.50`, `WAPE = 1.96%`
- `24h` Recursive Walk-Forward: `MAE = 9,371.46`, `RMSE = 15,115.71`, `sMAPE = 4.13%`, `WAPE = 4.34%`
- `24h` Direct Horizon Model: `MAE = 10,152.49`, `RMSE = 16,573.99`, `sMAPE = 4.88%`, `WAPE = 4.79%`
- `7-Day (168h)` Recursive Walk-Forward: `MAE = 14,057.28`, `RMSE = 24,518.49`, `sMAPE = 6.40%`, `WAPE = 6.60%`

## 4. Conformal Uncertainty & Peak Error Slices
Split conformal quantiles calibrated on Q3 2014 validation absolute residuals delivered empirical holdout coverage on Q4 2014:
- **PyTorch LSTM:** `PI_80 = 86.91%`, `PI_90 = 94.47%`
- **LightGBM:** `PI_80 = 84.19%`, `PI_90 = 91.89%`
- **Peak Evening (`18–22h`, `n = 460`):** mean load `264,475.81` kWh, LightGBM `MAE = 4,702.35` kWh (`RMSE = 6,554.82` kWh)
- **Off-Peak (`n = 1,748`):** mean load `198,509.48` kWh, LightGBM `MAE = 4,012.38` kWh (`RMSE = 6,415.16` kWh)

## 5. SQL Insights & Explainability
- DuckDB weekday vs weekend check (`2012–2014`): Weekday mean `220,453.38` kWh (`p95 = 374,320.58`), Weekend mean `218,217.49` kWh (`p95 = 365,946.82`).
- TreeSHAP confirms autoregressive diurnal/weekly structure (`lag_24h` SHAP `30,073.51`, `lag_168h` SHAP `27,914.53`, `lag_1h` SHAP `14,508.99`).

## 6. Anomaly Detection & Limitations
- Because UCI ID 321 has no labeled equipment faults, evaluation uses **controlled synthetic injection** (`35` point spikes/drops + `3` four-hour sustained surges = `47` anomalous points on Q4 2014 residuals).
- **Results:** Robust MAD Z-Score (`>3.5`) reached `F1 = 0.7121` (`PR-AUC = 0.9603`, `Recall = 1.0`, `Precision = 0.5529`); PyTorch Autoencoder reached `F1 = 0.6026` (`PR-AUC = 0.9237`); Isolation Forest reached `F1 = 0.5949` (`PR-AUC = 0.7802`).
- On unperturbed Q4 2014 data, MAD Z-Score flagged `38` natural statistical residual deviations (which may reflect weather shocks, holidays, or metering events rather than physical faults).
