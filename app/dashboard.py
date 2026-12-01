"""Interactive Streamlit Dashboard for GridSense AI Energy Intelligence."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

PROCESSED_DIR = BASE_DIR / "data" / "processed"
DEMO_DIR = BASE_DIR / "demo_data"
EVIDENCE_PATH = BASE_DIR / "evidence.json"

st.set_page_config(
    page_title="GridSense AI — Energy Forecasting & Anomaly Detection",
    page_icon="⚡",
    layout="wide",
)

st.title("GridSense AI — Intelligent Energy Forecasting & Anomaly Detection")
st.caption(
    "UCI ElectricityLoadDiagrams20112014 (CC BY 4.0, Artur Trindade, 370 Portuguese Clients) | "
    "XGBoost, LightGBM, PyTorch LSTM, SHAP & Anomaly Detection"
)

if not EVIDENCE_PATH.exists():
    st.error("`evidence.json` not found. Run `python3 -m src.pipeline` first.")
    st.stop()

evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))

if (PROCESSED_DIR / "test_forecasts.parquet").exists():
    fc_df = pd.read_parquet(PROCESSED_DIR / "test_forecasts.parquet")
    grid_hist = pd.read_parquet(PROCESSED_DIR / "hourly_grid.parquet")
    data_dir = PROCESSED_DIR
    is_demo = False
else:
    fc_df = pd.read_csv(DEMO_DIR / "test_forecasts_ccby4.csv")
    grid_hist = None
    data_dir = DEMO_DIR
    is_demo = True
    st.info(
        "**Cloud Demo Mode (CC BY 4.0 Derived Summaries):** Displaying the complete Q4 2014 holdout "
        "forecast window (2,208 hours) and verified offline benchmarks from `evidence.json`."
    )

fc_df["timestamp"] = pd.to_datetime(fc_df["timestamp"])
comp_df = pd.DataFrame(evidence["one_step_ahead_benchmark"])
diurnal_df = pd.read_csv(DEMO_DIR / "diurnal_load_profile.csv")
monthly_df = pd.read_csv(DEMO_DIR / "monthly_grid_trend.csv")
top_clients_df = pd.read_csv(DEMO_DIR / "top_clients_summary.csv")
anom_bench_df = pd.DataFrame(evidence["anomaly_detection_synthetic_benchmark"]["results"])
lstm_hist_df = pd.read_csv(DEMO_DIR / "lstm_history.csv")

# Sidebar filters
st.sidebar.header("Grid & Scenario Filters")
min_d, max_d = fc_df["timestamp"].dt.date.min(), fc_df["timestamp"].dt.date.max()
date_range = st.sidebar.date_input("Holdout Date Window", value=(min_d, max_d), min_value=min_d, max_value=max_d)
day_filter = st.sidebar.multiselect("Day Type", ["Weekday", "Weekend"], default=["Weekday", "Weekend"])
selected_client = st.sidebar.selectbox("Highlight Reference Client", ["All Grid (370 Clients)"] + top_clients_df["client_id"].tolist())

if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23)
else:
    d_start, d_end = fc_df["timestamp"].min(), fc_df["timestamp"].max()

fc_df["day_type"] = np.where(fc_df["is_weekend"] == 1, "Weekend", "Weekday")
filt = fc_df[
    (fc_df["timestamp"] >= d_start)
    & (fc_df["timestamp"] <= d_end)
    & (fc_df["day_type"].isin(day_filter))
].copy()

# KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Best 1-Step Model", evidence["best_overall_model"])
c2.metric("Filtered Hours", f"{len(filt):,}")
c3.metric("Mean Hourly Load", f"{filt['total_grid_kwh'].mean():,.0f} kWh" if len(filt) else "N/A")
c4.metric("Natural MAD Anomalies", f"{int(filt['natural_anomaly_flag'].sum())}")

tabs = st.tabs(
    [
        "Forecast & Uncertainty",
        "Historical & Peak Load",
        "Model & LSTM Benchmark",
        "Anomaly Detection & SHAP",
        "Energy Cost Scenarios & Reports",
    ]
)

with tabs[0]:
    st.subheader("Hourly Load Forecast vs Actuals (with 90% Conformal Prediction Interval)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=filt["timestamp"], y=filt["total_grid_kwh"], name="Actual Load (kWh)", line=dict(color="#E76F51")))
    fig.add_trace(go.Scatter(x=filt["timestamp"], y=filt["best_pred_kwh"], name="Best Tree Forecast", line=dict(color="#0074B8", dash="dash")))
    fig.add_trace(go.Scatter(x=filt["timestamp"], y=filt["pi90_upper"], name="90% PI Upper", line=dict(width=0), showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=filt["timestamp"],
            y=filt["pi90_lower"],
            fill="tonexty",
            fillcolor="rgba(0, 116, 184, 0.16)",
            line=dict(width=0),
            name="90% Conformal PI",
        )
    )
    fig.update_layout(xaxis_title="Timestamp", yaxis_title="Hourly Energy (kWh)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Direct 24h vs Recursive 24h & 7-Day Walk-Forward Horizons")
    st.json(evidence["multi_horizon_walk_forward"])

with tabs[1]:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Diurnal Load Profile (2012–2014 Average)")
        fig_d = px.line(diurnal_df, x="hour_of_day", y=["avg_grid_kwh", "max_grid_kwh"], markers=True)
        st.plotly_chart(fig_d, use_container_width=True)
    with col2:
        st.subheader("Monthly Consumption & Client Rollout (2011–2014)")
        fig_m = px.bar(monthly_df, x="year_month", y="total_monthly_kwh", color="avg_active_clients")
        st.plotly_chart(fig_m, use_container_width=True)

    st.subheader("Top 10 Consumers (2011–2014)")
    st.dataframe(top_clients_df, use_container_width=True)

with tabs[2]:
    st.subheader("Chronological Holdout Model Comparison (Oct–Dec 2014)")
    st.dataframe(comp_df, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("PyTorch LSTM Training vs Validation Loss")
        fig_l = px.line(lstm_hist_df, x="epoch", y=["train_loss", "val_loss"], markers=True)
        st.plotly_chart(fig_l, use_container_width=True)
    with col_b:
        st.subheader("Performance Monitoring: Rolling 24h WAPE (%) in Holdout")
        if len(filt) >= 24:
            filt["abs_err"] = np.abs(filt["total_grid_kwh"] - filt["best_pred_kwh"])
            filt["rolling_24h_wape"] = (
                filt["abs_err"].rolling(24).sum() / (filt["total_grid_kwh"].rolling(24).sum() + 1e-9) * 100.0
            )
            fig_w = px.line(filt.dropna(subset=["rolling_24h_wape"]), x="timestamp", y="rolling_24h_wape")
            st.plotly_chart(fig_w, use_container_width=True)

with tabs[3]:
    st.subheader("Anomaly Detection Benchmark (Explicitly Labeled Injected Perturbations)")
    st.warning(evidence["anomaly_detection_synthetic_benchmark"]["limitation"])
    st.dataframe(anom_bench_df, use_container_width=True)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.subheader("SHAP Feature Drivers (Mean |SHAP| kWh)")
        shap_df = pd.DataFrame(evidence["explainability"]["top_shap_features"])
        fig_sh = px.bar(shap_df.sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature", orientation="h")
        st.plotly_chart(fig_sh, use_container_width=True)
    with col_s2:
        st.subheader("Peak Evening (18–22h) vs Off-Peak Error Breakdown")
        st.dataframe(pd.DataFrame(evidence["explainability"]["peak_vs_offpeak_errors"]), use_container_width=True)

with tabs[4]:
    st.subheader("User-Configurable Energy Cost & Peak-Shaving Scenarios")
    st.info("Cost figures use explicit user-configured tariff assumptions (not utility billing records).")
    c_a, c_b, c_c = st.columns(3)
    base_tariff = c_a.number_input("Off-Peak Tariff (EUR / kWh)", 0.05, 0.50, 0.12, 0.01)
    peak_tariff = c_b.number_input("Peak Tariff 18–22h (EUR / kWh)", 0.05, 0.80, 0.22, 0.01)
    shave_pct = c_c.slider("Simulated Peak-Hour Demand Shave (%)", 0, 25, 10, 1)

    if len(filt):
        is_pk = filt["is_peak_evening"] == 1
        base_cost = float((filt["total_grid_kwh"] * np.where(is_pk, peak_tariff, base_tariff)).sum())
        shaved_kwh = np.where(is_pk, filt["total_grid_kwh"] * (1.0 - shave_pct / 100.0), filt["total_grid_kwh"])
        new_cost = float((shaved_kwh * np.where(is_pk, peak_tariff, base_tariff)).sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Baseline Slice Energy Cost", f"€{base_cost:,.0f}")
        m2.metric(f"Post-{shave_pct}% Peak Shave Cost", f"€{new_cost:,.0f}")
        m3.metric("Simulated Cost Reduction", f"€{base_cost - new_cost:,.0f}")

        report_md = (
            f"# GridSense AI Analytical Report\n\n"
            f"- Slice Hours: {len(filt)}\n"
            f"- Mean Hourly Load: {filt['total_grid_kwh'].mean():.2f} kWh\n"
            f"- Natural MAD Anomalies: {int(filt['natural_anomaly_flag'].sum())}\n"
            f"- Simulated Tariff Cost: EUR {base_cost:,.2f}\n"
        )
        st.download_button("Download Analytical Summary (MD)", report_md, file_name="gridsense_report.md")
        st.download_button("Download Filtered Forecast CSV", filt.to_csv(index=False), file_name="gridsense_forecasts.csv")
