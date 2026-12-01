"""SHAP explainability, peak-period error analysis, and visualization."""

from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap


def compute_shap_and_error_analysis(
    best_tree_model: object,
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    feature_cols: List[str],
    charts_dir: Path,
) -> Dict[str, object]:
    """Compute SHAP global feature importance and peak vs off-peak error breakdown."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    X_sample = test_df[feature_cols].iloc[:500].values

    explainer = shap.TreeExplainer(best_tree_model)
    shap_vals = explainer.shap_values(X_sample)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": feature_cols, "mean_abs_shap": np.round(mean_abs_shap, 2)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # SHAP summary bar chart
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    top12 = shap_df.head(12).iloc[::-1]
    ax.barh(top12["feature"], top12["mean_abs_shap"], color="#163B65")
    ax.set_title("SHAP Global Feature Importance (Mean |SHAP Value|, kWh)")
    ax.set_xlabel("Mean |SHAP| Impact on Forecast (kWh)")
    fig.tight_layout()
    fig.savefig(charts_dir / "04_shap_feature_importance.png", dpi=160)
    plt.close(fig)

    # Peak vs off-peak error analysis
    err_df = test_df[["timestamp", "total_grid_kwh", "is_peak_evening", "is_weekend"]].copy()
    err_df["predicted_kwh"] = y_pred
    err_df["abs_err"] = np.abs(err_df["total_grid_kwh"] - err_df["predicted_kwh"])
    err_df["sq_err"] = (err_df["total_grid_kwh"] - err_df["predicted_kwh"]) ** 2
    err_df["period"] = np.where(err_df["is_peak_evening"] == 1, "Peak Evening (18-22h)", "Off-Peak")

    peak_summary = (
        err_df.groupby("period")
        .agg(
            hours=("total_grid_kwh", "count"),
            mean_actual_kwh=("total_grid_kwh", "mean"),
            MAE=("abs_err", "mean"),
            RMSE=("sq_err", lambda s: float(np.sqrt(np.mean(s)))),
        )
        .round(2)
        .reset_index()
    )

    return {
        "top_shap_features": shap_df.head(12).to_dict(orient="records"),
        "peak_vs_offpeak_errors": peak_summary.to_dict(orient="records"),
    }
