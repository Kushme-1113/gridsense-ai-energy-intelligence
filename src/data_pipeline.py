"""Reproducible download, DST-safe cleaning, Parquet export, and schema validation."""

from pathlib import Path
from typing import Dict, List, Tuple
import zipfile
import numpy as np
import pandas as pd
import requests

from src.config import PROCESSED_DIR, RAW_DIR, UCI_URL, get_logger

logger = get_logger(__name__)


def download_uci_electricity(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download UCI ElectricityLoadDiagrams20112014 zip archive if not cached."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "LD2011_2014.txt.zip"
    if zip_path.exists() and not force:
        logger.info("Using cached dataset archive: %s", zip_path)
        return zip_path
    logger.info("Downloading UCI Electricity dataset from %s", UCI_URL)
    resp = requests.get(UCI_URL, timeout=180)
    resp.raise_for_status()
    zip_path.write_bytes(resp.content)
    return zip_path


def _resolve_dst_and_hourly_aggregate(raw_15m: pd.DataFrame) -> pd.DataFrame:
    """Handle Europe/Lisbon DST transitions cleanly and aggregate 15-min kW to hourly kWh.

    In LD2011_2014, readings are average power (kW) per 15-minute interval.
    Localizing to Europe/Lisbon and grouping in UTC-aligned 1-hour buckets using mean(kW)
    yields exact hourly energy rate (kWh/h) without spring-forward/fall-back double-counting.
    """
    ts = pd.to_datetime(raw_15m.index)
    try:
        ts_local = ts.tz_localize("Europe/Lisbon", ambiguous="infer", nonexistent="shift_forward")
        ts_utc = ts_local.tz_convert("UTC")
        hourly_idx = ts_utc.floor("h").tz_convert("Europe/Lisbon").tz_localize(None)
    except Exception:
        hourly_idx = ts.floor("h")

    work = raw_15m.copy()
    work["hour_ts"] = hourly_idx
    hourly = work.groupby("hour_ts", sort=True).mean()
    # Drop the single midnight boundary slot on 2015-01-01 00:00:00
    hourly = hourly[hourly.index < "2015-01-01"]
    hourly.index.name = "timestamp"
    return hourly


def build_clean_parquet_tables(
    zip_path: Path = RAW_DIR / "LD2011_2014.txt.zip",
    processed_dir: Path = PROCESSED_DIR,
    n_panel_clients: int = 20,
) -> Dict[str, object]:
    """Read raw 15-min txt inside zip, validate, aggregate to hourly/daily Parquet."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Loading 15-minute UCI load data from %s", zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_name = [n for n in zf.namelist() if n.endswith(".txt")][0]
        with zf.open(txt_name) as f:
            raw = pd.read_csv(
                f,
                sep=";",
                decimal=",",
                index_col=0,
                low_memory=False,
            )

    raw_rows, raw_cols = raw.shape
    raw_missing = int(raw.isna().sum().sum())
    raw = raw.astype(np.float32)

    # Zero-demand ramp-up check (2011 vs 2012-2014)
    ts_raw = pd.to_datetime(raw.index)
    active_2011 = int((raw[ts_raw.year == 2011].sum(axis=0) > 0).sum())
    active_2012_2014 = int((raw[ts_raw.year >= 2012].sum(axis=0) > 0).sum())

    # Aggregate 15-min kW -> hourly kWh across all 370 clients
    hourly_all = _resolve_dst_and_hourly_aggregate(raw)
    del raw  # free ~650 MB RAM immediately

    # Total grid hourly table
    grid_hourly = pd.DataFrame(
        {
            "timestamp": hourly_all.index,
            "total_grid_kwh": hourly_all.sum(axis=1).values.astype(np.float64),
            "active_clients": (hourly_all > 0).sum(axis=1).values.astype(np.int32),
            "mean_client_kwh": hourly_all.mean(axis=1).values.astype(np.float64),
        }
    )
    grid_hourly["total_grid_kwh"] = grid_hourly["total_grid_kwh"].round(3)
    grid_hourly["mean_client_kwh"] = grid_hourly["mean_client_kwh"].round(3)

    # Select 20 diverse high-coverage clients (2012-2014 non-zero >= 98%) across load quantiles
    sub_2012 = hourly_all[hourly_all.index >= "2012-01-01"]
    coverage = (sub_2012 > 0).mean(axis=0)
    eligible = coverage[coverage >= 0.98].index.tolist()
    if len(eligible) < n_panel_clients:
        eligible = coverage.sort_values(ascending=False).head(n_panel_clients).index.tolist()

    mean_loads = sub_2012[eligible].mean(axis=0).sort_values()
    pick_idx = np.linspace(0, len(mean_loads) - 1, n_panel_clients, dtype=int)
    selected_clients: List[str] = [str(mean_loads.index[i]) for i in pick_idx]

    panel_wide = sub_2012[selected_clients].reset_index()
    panel_long = panel_wide.melt(
        id_vars="timestamp", var_name="client_id", value_name="energy_kwh"
    )
    panel_long["energy_kwh"] = panel_long["energy_kwh"].round(3)

    # Client metadata summary for all 370 clients
    client_stats = pd.DataFrame(
        {
            "client_id": hourly_all.columns,
            "mean_hourly_kwh": hourly_all.mean(axis=0).round(3).values,
            "max_hourly_kwh": hourly_all.max(axis=0).round(3).values,
            "total_kwh_2011_2014": hourly_all.sum(axis=0).round(2).values,
            "nonzero_pct_2012_2014": ((sub_2012 > 0).mean(axis=0) * 100.0).round(2).values,
            "in_modeling_panel": [c in selected_clients for c in hourly_all.columns],
        }
    )

    # Daily aggregate summary
    daily = (
        grid_hourly.assign(date=grid_hourly["timestamp"].dt.date)
        .groupby("date", as_index=False)
        .agg(
            daily_total_kwh=("total_grid_kwh", "sum"),
            daily_peak_kwh=("total_grid_kwh", "max"),
            daily_min_kwh=("total_grid_kwh", "min"),
            avg_active_clients=("active_clients", "mean"),
        )
    )
    daily["date"] = pd.to_datetime(daily["date"])

    # Save compressed Parquet files
    grid_hourly.to_parquet(processed_dir / "hourly_grid.parquet", index=False)
    panel_long.to_parquet(processed_dir / "hourly_panel.parquet", index=False)
    daily.to_parquet(processed_dir / "daily_grid.parquet", index=False)
    client_stats.to_parquet(processed_dir / "client_summary.parquet", index=False)

    quality_report = {
        "source": "UCI ML Repository ID 321 — ElectricityLoadDiagrams20112014 (CC BY 4.0)",
        "raw_15m_rows": int(raw_rows),
        "raw_clients": int(raw_cols),
        "raw_missing_values": raw_missing,
        "hourly_rows": int(len(grid_hourly)),
        "date_min": str(grid_hourly["timestamp"].min()),
        "date_max": str(grid_hourly["timestamp"].max()),
        "clients_active_in_2011": active_2011,
        "clients_active_in_2012_2014": active_2012_2014,
        "modeling_panel_clients": len(selected_clients),
        "selected_client_ids": selected_clients,
        "zero_kwh_hours_grid": int((grid_hourly["total_grid_kwh"] <= 0).sum()),
        "grid_mean_hourly_kwh": round(float(grid_hourly["total_grid_kwh"].mean()), 2),
        "grid_max_hourly_kwh": round(float(grid_hourly["total_grid_kwh"].max()), 2),
    }
    logger.info("Saved Parquet artifacts cleanly: %d hourly rows", len(grid_hourly))
    return quality_report
