# GridSense AI — Intelligent Energy Forecasting & Anomaly Detection

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-0074B8?style=for-the-badge)](https://gridsense-ai-energy-intelligence-vdkxh9b2nztnro6rbdegtv.streamlit.app/)

- **Live Public Demo:** [https://gridsense-ai-energy-intelligence-vdkxh9b2nztnro6rbdegtv.streamlit.app/](https://gridsense-ai-energy-intelligence-vdkxh9b2nztnro6rbdegtv.streamlit.app/)
- **Source Repository:** [https://github.com/Kushme-1113/gridsense-ai-energy-intelligence](https://github.com/Kushme-1113/gridsense-ai-energy-intelligence)

> Multi-horizon electrical load forecasting (PyTorch LSTM + LightGBM + XGBoost + Ridge + Conformal Prediction Intervals), SHAP explainability, SQL/DuckDB analytics, FastAPI serving, and n8n monitoring on UCI ElectricityLoadDiagrams20112014 (CC BY 4.0).

## Key Verified Results (Holdout Q4 2014: `2014-10-01` to `2014-12-31`, `n = 2,208` hours)

| Model | Val MAE (kWh) | Val RMSE (kWh) | Test MAE (kWh) | Test RMSE (kWh) | Test sMAPE | Test WAPE | 90% Conformal PI Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PyTorch LSTM** | **4,180.16** | **5,731.62** | **3,472.66** | **5,546.69** | **1.74%** | **1.64%** | **94.47%** |
| **LightGBM** | 4,516.24 | 6,084.90 | 4,156.12 | 6,444.50 | 2.06% | 1.96% | 91.89% |
| **XGBoost** | 4,531.04 | 6,155.68 | 4,179.88 | 6,527.87 | 2.07% | 1.97% | 92.16% |
| **Ridge Regression** | 7,011.16 | 9,589.26 | 6,713.33 | 10,549.98 | 3.40% | 3.16% | 92.98% |
| **Seasonal Naive (168h)** | 14,470.20 | 20,751.83 | 12,682.55 | 21,144.04 | 5.58% | 5.98% | — |

- **PyTorch LSTM (1-Step-Ahead Hourly Holdout)** outperforms **Seasonal Naive (168h)** by **73.8%** on Test RMSE (`5,546.69` vs. `21,144.04` kWh) and **72.6%** on Test MAE (`3,472.66` vs. `12,682.55` kWh), training in `55.15s` over `24` epochs on Apple Silicon `mps`. *(This 73.8% reduction applies strictly to 1-step-ahead hourly forecasting; see multi-horizon walk-forward decay below.)*
- **Multi-Horizon Walk-Forward Backtesting (LightGBM):** `24h` Recursive Walk-Forward WAPE `4.34%` (`MAE = 9,371.46` kWh), `24h` Direct WAPE `4.79%` (`MAE = 10,152.49` kWh), `7-Day` Recursive Walk-Forward WAPE `6.60%` (`MAE = 14,057.28` kWh).
- **Anomaly Detection (Controlled Synthetic Injection Benchmark):** Robust MAD Z-Score (`>3.5`) achieves `PR-AUC = 0.9603` (`F1 = 0.7121`) vs. PyTorch Autoencoder (`PR-AUC = 0.9237`, `F1 = 0.6026`) and Isolation Forest (`PR-AUC = 0.7802`, `F1 = 0.5949`). Flags `38` natural holdout hours as **statistical deviations** (requiring physical meter audit—not confirmed equipment faults).
- **Statistical EDA & SHAP Drivers (`src/stats_eda.py`):** Autocorrelation `lag_24h = 0.9864`, `lag_168h = 0.9666`, `lag_1h = 0.9578`; peak evening (`18–22h`) vs. off-peak Welch `t = 82.203` (`+36.13%`, `p < 1e-100`); top LightGBM SHAP drivers `lag_24h` (`30,073.51`), `lag_168h` (`27,914.53`), `lag_1h` (`14,508.99`).

## Architecture Diagram

```mermaid
flowchart LR
    A["UCI ElectricityLoadDiagrams20112014 (CC BY 4.0)<br/>140,256 15-min rows, 370 clients"] --> B["DuckDB ETL<br/>35,064 hourly kWh (2012-2014 Modeling Window)"]
    B --> C["19 Strictly Causal Lag/Rolling/Fourier Features"]
    C --> D["PyTorch LSTM (mps, 24 epochs)<br/>+ LightGBM / XGBoost / Ridge"]
    D --> E["Split Conformal PI (Q3 Calibrated)<br/>+ Multi-Horizon 24h / 7d Walk-Forward"]
    D --> F["TreeSHAP Explainability<br/>+ Robust MAD / Autoencoder / Isolation Forest"]
    E --> G["FastAPI (/forecast, /anomalies/check)<br/>+ Streamlit Dashboard"]
    F --> H["n8n Scheduled Anomaly Workflow (Local Verified)"]
```

## Visual Results & Dashboard Screenshots

| 90% Conformal Forecast | SHAP Drivers & Anomaly Benchmark | Live Streamlit Dashboard |
|---|---|---|
| ![Forecast](charts/02_forecast_with_uncertainty.png) | ![Anomaly](charts/05_anomaly_detection_benchmark.png) | ![Dashboard](charts/06_streamlit_dashboard.png) |

## Architecture & Repository Layout

```text
gridsense-ai-energy-intelligence/
├── src/
│   ├── config.py          # Reproducible paths, seeds, 2012-2014 modeling bounds
│   ├── data_pipeline.py   # Downloads UCI ID 321 zip, aggregates 15m -> hourly kWh, DuckDB staging
│   ├── database.py        # DuckDB schema + parameterized SQL runner
│   ├── features.py        # Strictly causal lag/rolling/cyclical features
│   ├── lstm_model.py      # 2-layer PyTorch LSTM (MPS/CPU) with EarlyStopping
│   ├── forecasting.py     # Ridge, LightGBM, XGBoost, Conformal PI, 24h & 7d walk-forward
│   ├── anomaly.py         # Robust MAD Z-Score, PyTorch Autoencoder, Isolation Forest + synthetic bench
│   ├── explainability.py  # TreeSHAP global drivers + peak (18-22h) vs off-peak audit
│   └── pipeline.py        # End-to-end orchestrator + MLflow logging + chart export
├── sql/energy_queries.sql # Analytical SQL queries (diurnal, weekday/weekend, peak days, client ramp)
├── api/main.py            # FastAPI service (/health, /models/metrics, /forecast, /anomalies/check, /anomalies/recent)
├── app/dashboard.py       # 5-tab Streamlit dashboard (works from demo_data/ or processed data)
├── workflows/             # n8n hourly anomaly monitor workflow (dry-run webhook disabled by default)
├── notebooks/             # Executed end-to-end Jupyter analysis notebook
├── tests/test_gridsense.py# Unit & integration tests (causality, SQL, anomaly, API)
└── Dockerfile             # Containerized FastAPI + runtime
```

## Quickstart

```bash
pip install -r requirements.txt
python3 -m src.pipeline
pytest -v
streamlit run app/dashboard.py
uvicorn api.main:app --port 8001
```

## Dataset Attribution & Limitations

- Dataset: [UCI ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) (CC BY 4.0).
- See [DATASET.md](DATASET.md), [REPORT.md](REPORT.md), and [MODEL_CARD.md](MODEL_CARD.md) for data schema checks, client ramp-up disclosure (2011 had `160` active clients vs `370` in 2012–2014, so modeling uses `2012–2014`), and synthetic anomaly evaluation boundaries.
