"""Statistical EDA & hypothesis testing for GridSense AI (UCI ElectricityLoadDiagrams20112014)."""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
from scipy import stats

from src.config import BASE_DIR, PROCESSED_DIR, get_logger

logger = get_logger(__name__)


def compute_statistical_eda(processed_dir: Path = PROCESSED_DIR) -> Dict[str, object]:
    """Run statistical hypothesis tests, autocorrelation, and seasonal diagnostics on 2012-2014 hourly load."""
    pq_path = processed_dir / "hourly_grid.parquet"
    df = pd.read_parquet(pq_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"] >= "2012-01-01"].sort_values("timestamp").reset_index(drop=True)

    y = df["total_grid_kwh"].to_numpy(dtype=float)
    is_weekend = df["timestamp"].dt.dayofweek.isin([5, 6])
    is_peak_eve = df["timestamp"].dt.hour.between(18, 22)

    wkday = y[~is_weekend]
    wkend = y[is_weekend]
    t_wk, p_wk = stats.ttest_ind(wkday, wkend, equal_var=False)
    u_wk, pu_wk = stats.mannwhitneyu(wkday, wkend, alternative="two-sided")

    peak = y[is_peak_eve]
    offp = y[~is_peak_eve]
    t_pk, p_pk = stats.ttest_ind(peak, offp, equal_var=False)

    # Autocorrelation at 1h, 24h, 168h
    s = pd.Series(y)
    acf_1 = round(float(s.autocorr(lag=1)), 4)
    acf_24 = round(float(s.autocorr(lag=24)), 4)
    acf_168 = round(float(s.autocorr(lag=168)), 4)

    # First-difference check (variance reduction after 24h seasonal differencing)
    diff_24 = np.diff(y, n=24) if len(y) > 24 else y
    raw_std = float(np.std(y))
    diff_1h_std = float(np.std(np.diff(y)))

    result = {
        "n_hours_2012_2014": int(len(df)),
        "mean_kwh": round(float(np.mean(y)), 2),
        "std_kwh": round(raw_std, 2),
        "median_kwh": round(float(np.median(y)), 2),
        "iqr_kwh": round(float(np.percentile(y, 75) - np.percentile(y, 25)), 2),
        "skewness": round(float(stats.skew(y)), 4),
        "autocorrelation": {"lag_1h": acf_1, "lag_24h": acf_24, "lag_168h": acf_168},
        "first_diff_std_kwh": round(diff_1h_std, 2),
        "diff_variance_reduction_pct": round((1.0 - (diff_1h_std ** 2) / (raw_std ** 2)) * 100.0, 2),
        "hypothesis_tests": {
            "weekday_vs_weekend_welch_t": {
                "weekday_mean": round(float(np.mean(wkday)), 2),
                "weekend_mean": round(float(np.mean(wkend)), 2),
                "t_stat": round(float(t_wk), 3),
                "p_value": float(f"{p_wk:.3e}"),
                "mann_whitney_p": float(f"{pu_wk:.3e}"),
            },
            "peak_evening_vs_offpeak_welch_t": {
                "peak_mean": round(float(np.mean(peak)), 2),
                "offpeak_mean": round(float(np.mean(offp)), 2),
                "uplift_pct": round((float(np.mean(peak)) / float(np.mean(offp)) - 1.0) * 100.0, 2),
                "t_stat": round(float(t_pk), 3),
                "p_value": float(f"{p_pk:.3e}"),
            },
        },
    }
    return result


if __name__ == "__main__":
    stats_out = compute_statistical_eda()
    ev_path = BASE_DIR / "evidence.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    ev["statistical_eda"] = stats_out
    ev_path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    print(json.dumps(stats_out, indent=2))
