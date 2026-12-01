"""Forecasting models (Seasonal Naive, Ridge, XGBoost, LightGBM, PyTorch LSTM) and horizons."""

import time
from typing import Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from src.lstm_model import train_lstm_forecaster


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_80: np.ndarray | None = None,
    upper_80: np.ndarray | None = None,
    lower_90: np.ndarray | None = None,
    upper_90: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute MAE, RMSE, sMAPE, WAPE, and empirical prediction interval coverage."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom == 0, 0.0, 2.0 * np.abs(y_true - y_pred) / denom)) * 100.0)
    wape = float(np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-9) * 100.0)

    out = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "sMAPE_pct": round(smape, 2),
        "WAPE_pct": round(wape, 2),
    }
    if lower_80 is not None and upper_80 is not None:
        out["PI_80_coverage_pct"] = round(
            float(np.mean((y_true >= lower_80) & (y_true <= upper_80)) * 100.0), 2
        )
    if lower_90 is not None and upper_90 is not None:
        out["PI_90_coverage_pct"] = round(
            float(np.mean((y_true >= lower_90) & (y_true <= upper_90)) * 100.0), 2
        )
    return out


def _build_feature_row_at_step(
    ts: pd.Timestamp, history_map: Dict[pd.Timestamp, float]
) -> np.ndarray:
    """Build single feature vector at timestamp `ts` strictly from `history_map`."""
    vals = []
    for lag in [1, 2, 3, 24, 48, 168]:
        vals.append(history_map.get(ts - pd.Timedelta(hours=lag), 0.0))
    for w in [24, 168]:
        win_vals = [
            history_map[ts - pd.Timedelta(hours=h)]
            for h in range(1, w + 1)
            if (ts - pd.Timedelta(hours=h)) in history_map
        ]
        vals.append(float(np.mean(win_vals)) if win_vals else 0.0)
    for w in [24, 168]:
        win_vals = [
            history_map[ts - pd.Timedelta(hours=h)]
            for h in range(1, w + 1)
            if (ts - pd.Timedelta(hours=h)) in history_map
        ]
        vals.append(float(np.std(win_vals, ddof=1)) if len(win_vals) >= 2 else 0.0)

    win24 = [
        history_map[ts - pd.Timedelta(hours=h)]
        for h in range(1, 25)
        if (ts - pd.Timedelta(hours=h)) in history_map
    ]
    vals.append(float(np.max(win24)) if win24 else 0.0)

    hour = ts.hour
    dow = ts.dayofweek
    month = ts.month
    vals.extend(
        [
            float(np.sin(2 * np.pi * hour / 24.0)),
            float(np.cos(2 * np.pi * hour / 24.0)),
            float(np.sin(2 * np.pi * dow / 7.0)),
            float(np.cos(2 * np.pi * dow / 7.0)),
            float(np.sin(2 * np.pi * (month - 1) / 12.0)),
            float(np.cos(2 * np.pi * (month - 1) / 12.0)),
            float(1 if dow >= 5 else 0),
            float(1 if 18 <= hour <= 22 else 0),
        ]
    )
    return np.asarray(vals, dtype=float)


def evaluate_multi_horizon_walk_forward(
    model: object,
    full_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Dict[str, Dict[str, float]]:
    """Compare Direct 24h vs Recursive 24h vs Recursive 7-Day (168h) walk-forward origins."""
    # 1. Direct 24h model (predicts y_{t+24} using features known at t)
    direct_df = full_df.copy()
    direct_df["target_24h"] = direct_df["total_grid_kwh"].shift(-24)
    direct_df = direct_df.dropna(subset=["target_24h"]).reset_index(drop=True)
    tr_d = direct_df[direct_df["timestamp"] <= full_df.loc[full_df["timestamp"] < test_df["timestamp"].min(), "timestamp"].max()]
    te_d = direct_df[direct_df["timestamp"] >= test_df["timestamp"].min()]

    d_model = lgb.LGBMRegressor(
        n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1
    )
    d_model.fit(tr_d[feature_cols].values, tr_d["target_24h"].values)
    d_preds = np.clip(d_model.predict(te_d[feature_cols].values), 0.0, None)
    direct_24h_metrics = compute_forecast_metrics(te_d["target_24h"].values, d_preds)

    # 2. Walk-forward Recursive 24h (10 weekly origins) & Recursive 7-Day (4 biweekly origins)
    base_hist = dict(zip(full_df["timestamp"], full_df["total_grid_kwh"]))
    test_ts = test_df["timestamp"].tolist()

    def _run_recursive_origins(horizon_hours: int, step_hours: int) -> Dict[str, float]:
        actuals_all, preds_all = [], []
        for idx in range(0, len(test_ts) - horizon_hours, step_hours):
            origin_ts = test_ts[idx]
            # Strictly keep actuals only before origin_ts
            local_hist = {k: v for k, v in base_hist.items() if k < origin_ts}
            for h in range(horizon_hours):
                cur_ts = origin_ts + pd.Timedelta(hours=h)
                if cur_ts not in base_hist:
                    break
                x_row = _build_feature_row_at_step(cur_ts, local_hist).reshape(1, -1)
                y_hat = float(np.clip(model.predict(x_row)[0], 0.0, None))
                local_hist[cur_ts] = y_hat
                actuals_all.append(base_hist[cur_ts])
                preds_all.append(y_hat)
        return compute_forecast_metrics(np.array(actuals_all), np.array(preds_all))

    rec_24h = _run_recursive_origins(horizon_hours=24, step_hours=168)
    rec_7d = _run_recursive_origins(horizon_hours=168, step_hours=336)
    return {
        "direct_24h_ahead": direct_24h_metrics,
        "recursive_24h_walk_forward": rec_24h,
        "recursive_7d_walk_forward": rec_7d,
    }


def train_and_benchmark_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
    feature_cols: List[str],
    random_state: int = 42,
) -> Dict[str, object]:
    """Train 5 forecasting models chronologically and return verified benchmarks."""
    X_tr, y_tr = train_df[feature_cols].values, train_df["total_grid_kwh"].values
    X_va, y_va = val_df[feature_cols].values, val_df["total_grid_kwh"].values
    X_te, y_te = test_df[feature_cols].values, test_df["total_grid_kwh"].values

    models: Dict[str, object] = {}
    rows: List[Dict[str, object]] = []
    val_preds_map: Dict[str, np.ndarray] = {}
    test_preds_map: Dict[str, np.ndarray] = {}

    # 1. Seasonal Naive Baseline (168h = prior week same hour)
    va_naive = val_df["lag_168h"].values
    te_naive = test_df["lag_168h"].values
    val_preds_map["Seasonal Naive (168h)"] = va_naive
    test_preds_map["Seasonal Naive (168h)"] = te_naive
    m_va = compute_forecast_metrics(y_va, va_naive)
    m_te = compute_forecast_metrics(y_te, te_naive)
    rows.append(
        {
            "model": "Seasonal Naive (168h)",
            "val_MAE": m_va["MAE"],
            "val_RMSE": m_va["RMSE"],
            "test_MAE": m_te["MAE"],
            "test_RMSE": m_te["RMSE"],
            "test_sMAPE_pct": m_te["sMAPE_pct"],
            "test_WAPE_pct": m_te["WAPE_pct"],
            "inference_ms_total": 0.1,
        }
    )

    # 2. Ridge Regression
    ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    ridge.fit(X_tr, y_tr)
    models["Ridge Regression"] = ridge

    # 3. XGBoost
    xgb_m = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.04,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=30,
        eval_metric="rmse",
        n_jobs=1,
        random_state=random_state,
    )
    xgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    models["XGBoost"] = xgb_m

    # 4. LightGBM
    lgb_m = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=1,
        random_state=random_state,
        verbose=-1,
    )
    lgb_m.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    models["LightGBM"] = lgb_m

    for name, mdl in models.items():
        va_p = np.clip(mdl.predict(X_va), 0.0, None)
        t0 = time.perf_counter()
        te_p = np.clip(mdl.predict(X_te), 0.0, None)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        val_preds_map[name] = va_p
        test_preds_map[name] = te_p

        # Empirical conformal prediction intervals from validation absolute residuals
        abs_res_va = np.abs(y_va - va_p)
        q80 = float(np.quantile(abs_res_va, 0.80))
        q90 = float(np.quantile(abs_res_va, 0.90))

        mv = compute_forecast_metrics(y_va, va_p)
        mt = compute_forecast_metrics(
            y_te, te_p, te_p - q80, te_p + q80, te_p - q90, te_p + q90
        )
        rows.append(
            {
                "model": name,
                "val_MAE": mv["MAE"],
                "val_RMSE": mv["RMSE"],
                "test_MAE": mt["MAE"],
                "test_RMSE": mt["RMSE"],
                "test_sMAPE_pct": mt["sMAPE_pct"],
                "test_WAPE_pct": mt["WAPE_pct"],
                "PI_80_coverage_pct": mt["PI_80_coverage_pct"],
                "PI_90_coverage_pct": mt["PI_90_coverage_pct"],
                "inference_ms_total": round(inf_ms, 2),
            }
        )

    # 5. PyTorch LSTM
    lstm_out = train_lstm_forecaster(
        X_tr, y_tr, X_va, y_va, X_te, y_te, seq_len=24, epochs=25, batch_size=128
    )
    va_lstm = lstm_out["val_pred"]
    te_lstm = lstm_out["test_pred"]
    val_preds_map["PyTorch LSTM"] = va_lstm
    test_preds_map["PyTorch LSTM"] = te_lstm
    abs_res_lstm = np.abs(y_va - va_lstm)
    q80_l = float(np.quantile(abs_res_lstm, 0.80))
    q90_l = float(np.quantile(abs_res_lstm, 0.90))
    mv_l = compute_forecast_metrics(y_va, va_lstm)
    mt_l = compute_forecast_metrics(
        y_te, te_lstm, te_lstm - q80_l, te_lstm + q80_l, te_lstm - q90_l, te_lstm + q90_l
    )
    rows.append(
        {
            "model": "PyTorch LSTM",
            "val_MAE": mv_l["MAE"],
            "val_RMSE": mv_l["RMSE"],
            "test_MAE": mt_l["MAE"],
            "test_RMSE": mt_l["RMSE"],
            "test_sMAPE_pct": mt_l["sMAPE_pct"],
            "test_WAPE_pct": mt_l["WAPE_pct"],
            "PI_80_coverage_pct": mt_l["PI_80_coverage_pct"],
            "PI_90_coverage_pct": mt_l["PI_90_coverage_pct"],
            "inference_ms_total": lstm_out["test_inference_total_ms"],
        }
    )

    comp_df = pd.DataFrame(rows).sort_values("val_RMSE").reset_index(drop=True)
    # Best tree model for SHAP & multi-horizon walk-forward
    tree_rows = comp_df[comp_df["model"].isin(["XGBoost", "LightGBM"])]
    best_tree_name = str(tree_rows.iloc[0]["model"])
    best_model_name = str(comp_df.iloc[0]["model"])

    # Compute conformal 80/90 bounds on test for best tree model
    best_tree_va = val_preds_map[best_tree_name]
    best_tree_te = test_preds_map[best_tree_name]
    q80_bt = float(np.quantile(np.abs(y_va - best_tree_va), 0.80))
    q90_bt = float(np.quantile(np.abs(y_va - best_tree_va), 0.90))

    horizons = evaluate_multi_horizon_walk_forward(
        models[best_tree_name], full_df, test_df, feature_cols
    )

    return {
        "comparison_df": comp_df,
        "best_model_name": best_model_name,
        "best_tree_name": best_tree_name,
        "models": models,
        "lstm_bundle": lstm_out,
        "test_preds_map": test_preds_map,
        "best_tree_q80": q80_bt,
        "best_tree_q90": q90_bt,
        "multi_horizon_eval": horizons,
    }
