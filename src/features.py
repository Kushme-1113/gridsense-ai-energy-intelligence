"""Leakage-free time-series feature engineering and chronological splitting."""

from typing import List, Tuple
import numpy as np
import pandas as pd

from src.config import TEST_END, TEST_START, TRAIN_END, TRAIN_START, VAL_END, VAL_START

LAG_HOURS = [1, 2, 3, 24, 48, 168]
ROLL_WINDOWS = [24, 168]


def engineer_grid_features(grid_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Create causal lag, rolling, and cyclical calendar features on hourly_grid."""
    df = grid_df.sort_values("timestamp").reset_index(drop=True).copy()
    # Filter to 2012-2014 where full client rollout stabilizes
    df = df[df["timestamp"] >= TRAIN_START].reset_index(drop=True)

    y = df["total_grid_kwh"]
    for lag in LAG_HOURS:
        df[f"lag_{lag}h"] = y.shift(lag)

    shifted = y.shift(1)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}h"] = shifted.rolling(window=w, min_periods=1).mean()
        df[f"roll_std_{w}h"] = shifted.rolling(window=w, min_periods=2).std().fillna(0.0)
    df["roll_max_24h"] = shifted.rolling(window=24, min_periods=1).max()

    hour = df["timestamp"].dt.hour
    dow = df["timestamp"].dt.dayofweek
    month = df["timestamp"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)
    df["is_weekend"] = (dow >= 5).astype(int)
    df["is_peak_evening"] = ((hour >= 18) & (hour <= 22)).astype(int)

    feature_cols = (
        [f"lag_{l}h" for l in LAG_HOURS]
        + [f"roll_mean_{w}h" for w in ROLL_WINDOWS]
        + [f"roll_std_{w}h" for w in ROLL_WINDOWS]
        + [
            "roll_max_24h",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "is_weekend",
            "is_peak_evening",
        ]
    )
    # Drop initial warmup rows where lag_168h is NaN
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    return df, feature_cols


def split_chronological(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological Train (2012-2014H1) / Val (2014Q3) / Test (2014Q4) split."""
    train = df[(df["timestamp"] >= TRAIN_START) & (df["timestamp"] <= TRAIN_END)].copy()
    val = df[(df["timestamp"] >= VAL_START) & (df["timestamp"] <= VAL_END)].copy()
    test = df[(df["timestamp"] >= TEST_START) & (df["timestamp"] <= TEST_END)].copy()
    return train, val, test
