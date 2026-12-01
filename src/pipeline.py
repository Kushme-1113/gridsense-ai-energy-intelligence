"""End-to-end training, evaluation, MLflow tracking, and artifact generation for GridSense AI."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.forecasting import train_and_benchmark_models
from src.anomaly import benchmark_anomaly_detectors
from src.config import (
    BASE_DIR,
    CHARTS_DIR,
    DEMO_DIR,
    MLRUNS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    get_logger,
)
from src.data_pipeline import build_clean_parquet_tables, download_uci_electricity
from src.database import build_duckdb, run_analytical_queries
from src.explainability import compute_shap_and_error_analysis
from src.features import engineer_grid_features, split_chronological
import mlflow
import torch
torch.set_num_threads(1)

logger = get_logger(__name__)


def _save_charts(
    grid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fc_out: dict,
    anomaly_df: pd.DataFrame,
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Historical Daily Grid Load (2011-2014)
    daily = (
        grid_df.assign(date=grid_df["timestamp"].dt.date)
        .groupby("date", as_index=False)["total_grid_kwh"]
        .sum()
    )
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(pd.to_datetime(daily["date"]), daily["total_grid_kwh"] / 1e6, color="#163B65", linewidth=1.2)
    ax.set_title("Daily Total Grid Consumption (2011–2014, 370 Clients)")
    ax.set_ylabel("Daily Energy (MWh)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_historical_daily_load.png", dpi=160)
    plt.close(fig)

    # 2. Forecast vs Actual + 90% Prediction Interval (First 14 days of Test Oct 2014)
    bt = fc_out["best_tree_name"]
    te_p = fc_out["test_preds_map"][bt]
    q90 = fc_out["best_tree_q90"]
    sl = slice(0, 336)
    ts_sl = test_df["timestamp"].iloc[sl]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(ts_sl, test_df["total_grid_kwh"].iloc[sl], label="Actual Load (kWh)", color="#111111", linewidth=1.5)
    ax.plot(ts_sl, te_p[sl], label=f"{bt} Forecast", color="#0074B8", linestyle="--", linewidth=1.4)
    ax.fill_between(ts_sl, np.clip(te_p[sl] - q90, 0, None), te_p[sl] + q90, color="#0074B8", alpha=0.18, label="90% Conformal PI")
    ax.set_title(f"14-Day Holdout Forecast vs Actuals ({bt} with 90% Empirical PI)")
    ax.set_ylabel("Hourly Grid Load (kWh)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_forecast_with_uncertainty.png", dpi=160)
    plt.close(fig)

    # 3. LSTM Training vs Validation Loss Curve
    hist_df = pd.DataFrame(fc_out["lstm_bundle"]["history"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(hist_df["epoch"], hist_df["train_loss"], marker="o", label="Train MSE (Scaled)")
    ax.plot(hist_df["epoch"], hist_df["val_loss"], marker="s", label="Val MSE (Scaled)")
    ax.set_title("PyTorch LSTM Training & Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_lstm_loss_curve.png", dpi=160)
    plt.close(fig)

    # 5. Injected Anomaly Detection Illustration (first 500 test hours)
    sub_a = anomaly_df.iloc[:500]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(sub_a["timestamp"], sub_a["injected_kwh"], color="#444444", linewidth=1.1, label="Test Load (with Injected Anomalies)")
    inj_pts = sub_a[sub_a["is_injected_anomaly"] == 1]
    det_pts = sub_a[sub_a["anomaly_flag_iforest"] == 1]
    ax.scatter(inj_pts["timestamp"], inj_pts["injected_kwh"], color="#d62728", s=45, label="Injected Ground Truth", zorder=5)
    ax.scatter(det_pts["timestamp"], det_pts["injected_kwh"], facecolors="none", edgecolors="#0074B8", s=85, linewidths=1.8, label="Isolation Forest Flagged", zorder=6)
    ax.set_title("Anomaly Detection Benchmark on Explicitly Labeled Injected Perturbations")
    ax.set_ylabel("Hourly Load (kWh)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "05_anomaly_detection_benchmark.png", dpi=160)
    plt.close(fig)


def run_pipeline() -> dict:
    """Execute full GridSense AI pipeline and log metrics to MLflow & evidence.json."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = download_uci_electricity()
    quality = build_clean_parquet_tables(zip_path)
    db_path = build_duckdb()
    sql_res = run_analytical_queries(db_path)

    grid_df = pd.read_parquet(PROCESSED_DIR / "hourly_grid.parquet")
    df_feat, feature_cols = engineer_grid_features(grid_df)
    train_df, val_df, test_df = split_chronological(df_feat)

    fc_out = train_and_benchmark_models(
        train_df, val_df, test_df, df_feat, feature_cols
    )
    comp_df = fc_out["comparison_df"]
    best_tree_name = fc_out["best_tree_name"]
    best_tree_model = fc_out["models"][best_tree_name]

    # Validation predictions for anomaly thresholding
    X_va = val_df[feature_cols].values
    val_pred_bt = np.clip(best_tree_model.predict(X_va), 0.0, None)
    test_pred_bt = fc_out["test_preds_map"][best_tree_name]

    anomaly_bench_df, anomaly_df = benchmark_anomaly_detectors(
        val_df, val_pred_bt, test_df, test_pred_bt
    )
    shap_summary = compute_shap_and_error_analysis(
        best_tree_model, test_df, test_pred_bt, feature_cols, CHARTS_DIR
    )

    _save_charts(grid_df, test_df, fc_out, anomaly_df)

    # Save models & inference artifacts
    joblib.dump(
        {
            "model": best_tree_model,
            "model_name": best_tree_name,
            "feature_cols": feature_cols,
            "q80": fc_out["best_tree_q80"],
            "q90": fc_out["best_tree_q90"],
        },
        MODELS_DIR / "best_tree_forecaster.joblib",
    )
    torch.save(fc_out["lstm_bundle"]["model"].state_dict(), MODELS_DIR / "lstm_energy.pt")

    # Save test forecast + anomaly outputs for FastAPI & Streamlit
    test_export = test_df[["timestamp", "total_grid_kwh", "active_clients", "is_weekend", "is_peak_evening"]].copy()
    for m_name, preds in fc_out["test_preds_map"].items():
        col = "pred_" + m_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        test_export[col] = np.round(preds, 2)
    test_export["best_pred_kwh"] = np.round(test_pred_bt, 2)
    test_export["pi90_lower"] = np.round(np.clip(test_pred_bt - fc_out["best_tree_q90"], 0, None), 2)
    test_export["pi90_upper"] = np.round(test_pred_bt + fc_out["best_tree_q90"], 2)
    test_export["natural_residual_kwh"] = anomaly_df["natural_residual_kwh"].values
    test_export["natural_anomaly_flag"] = anomaly_df["natural_anomaly_flag"].values
    test_export.to_parquet(PROCESSED_DIR / "test_forecasts.parquet", index=False)

    # Save lightweight CC BY 4.0 demo files (hourly aggregate + panel sample, <1 MB) for public deployment
    test_export.to_csv(DEMO_DIR / "test_forecasts_ccby4.csv", index=False)
    sql_res["diurnal_load_profile"].to_csv(DEMO_DIR / "diurnal_load_profile.csv", index=False)
    sql_res["monthly_grid_trend"].to_csv(DEMO_DIR / "monthly_grid_trend.csv", index=False)
    sql_res["top_clients_summary"].to_csv(DEMO_DIR / "top_clients_summary.csv", index=False)
    anomaly_bench_df.to_csv(DEMO_DIR / "anomaly_benchmark.csv", index=False)
    comp_df.to_csv(DEMO_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(fc_out["lstm_bundle"]["history"]).to_csv(DEMO_DIR / "lstm_history.csv", index=False)

    # Lightweight MLflow tracking (SQLite backend)
    mlflow.set_tracking_uri(f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("gridsense_ai_forecasting")
    for row in comp_df.to_dict(orient="records"):
        with mlflow.start_run(run_name=row["model"]):
            mlflow.log_param("model_name", row["model"])
            mlflow.log_param("num_features", len(feature_cols))
            mlflow.log_metric("val_MAE", row["val_MAE"])
            mlflow.log_metric("val_RMSE", row["val_RMSE"])
            mlflow.log_metric("test_MAE", row["test_MAE"])
            mlflow.log_metric("test_RMSE", row["test_RMSE"])
            mlflow.log_metric("test_WAPE_pct", row["test_WAPE_pct"])

    evidence = {
        "project": "GridSense AI — Intelligent Energy Forecasting & Anomaly Detection",
        "dataset": quality,
        "splits": {
            "train_rows": int(len(train_df)),
            "train_range": f"{train_df['timestamp'].min()} to {train_df['timestamp'].max()}",
            "val_rows": int(len(val_df)),
            "val_range": f"{val_df['timestamp'].min()} to {val_df['timestamp'].max()}",
            "test_rows": int(len(test_df)),
            "test_range": f"{test_df['timestamp'].min()} to {test_df['timestamp'].max()}",
            "num_features": len(feature_cols),
        },
        "one_step_ahead_benchmark": comp_df.to_dict(orient="records"),
        "best_overall_model": fc_out["best_model_name"],
        "best_tree_model": best_tree_name,
        "multi_horizon_walk_forward": fc_out["multi_horizon_eval"],
        "lstm_training": {
            "device": fc_out["lstm_bundle"]["device"],
            "epochs_ran": fc_out["lstm_bundle"]["epochs_ran"],
            "train_time_sec": fc_out["lstm_bundle"]["train_time_sec"],
            "test_inference_ms_per_sample": fc_out["lstm_bundle"]["test_inference_ms_per_sample"],
        },
        "anomaly_detection_synthetic_benchmark": {
            "limitation": "UCI dataset lacks verified physical fault labels; evaluated using 35 point spikes/drops and 3 four-hour sustained surges injected into holdout test data.",
            "results": anomaly_bench_df.to_dict(orient="records"),
            "natural_test_anomalies_flagged_mad": int(test_export["natural_anomaly_flag"].sum()),
        },
        "explainability": shap_summary,
        "sql_weekday_vs_weekend": sql_res["weekday_vs_weekend"].to_dict(orient="records"),
    }

    with open(BASE_DIR / "evidence.json", "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)

    logger.info("GridSense AI pipeline complete! Best model: %s", fc_out["best_model_name"])
    return evidence


if __name__ == "__main__":
    ev = run_pipeline()
    print("Best model:", ev["best_overall_model"])
    print(pd.DataFrame(ev["one_step_ahead_benchmark"]).to_string(index=False))
    print("\nMulti-horizon walk-forward:")
    print(json.dumps(ev["multi_horizon_walk_forward"], indent=2))
    print("\nAnomaly benchmark:")
    print(pd.DataFrame(ev["anomaly_detection_synthetic_benchmark"]["results"]).to_string(index=False))
