"""Anomaly detection benchmark: Robust MAD Threshold, Isolation Forest, PyTorch Autoencoder."""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler


class LoadAutoencoder(nn.Module):
    """Symmetric MLP Autoencoder for hourly load & residual reconstruction."""

    def __init__(self, in_dim: int, latent_dim: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def inject_synthetic_anomalies(
    test_df: pd.DataFrame, y_pred: np.ndarray, seed: int = 42
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Inject explicitly labeled synthetic anomalies into a copy of test load for evaluation.

    Because UCI Electricity has no ground-truth fault labels, we evaluate anomaly detectors
    against controlled synthetic perturbations (spikes, drops, and 4h sustained drifts).
    """
    rng = np.random.default_rng(seed)
    df = test_df[["timestamp", "total_grid_kwh", "hour_sin", "hour_cos", "is_weekend"]].copy()
    df["predicted_kwh"] = y_pred
    df["injected_kwh"] = df["total_grid_kwh"].values.copy()
    labels = np.zeros(len(df), dtype=int)

    n = len(df)
    # 3 sustained 4-hour surges (+35%) placed first so point anomalies never overlap
    reserved = set()
    for start in [300, 900, 1500]:
        if start + 4 < n:
            df.iloc[start : start + 4, df.columns.get_loc("injected_kwh")] *= 1.35
            labels[start : start + 4] = 1
            reserved.update(range(start, start + 4))

    # 20 point spikes (+40% to +60%)
    avail = [i for i in range(168, n - 10) if i not in reserved]
    spike_idx = rng.choice(avail, size=20, replace=False)
    for i in spike_idx:
        df.iloc[i, df.columns.get_loc("injected_kwh")] *= rng.uniform(1.40, 1.60)
        labels[i] = 1

    # 15 sudden drops (-40% to -55%)
    avail2 = [i for i in avail if labels[i] == 0]
    drop_idx = rng.choice(avail2, size=15, replace=False)
    for i in drop_idx:
        df.iloc[i, df.columns.get_loc("injected_kwh")] *= rng.uniform(0.45, 0.60)
        labels[i] = 1

    df["residual_kwh"] = df["injected_kwh"] - df["predicted_kwh"]
    df["abs_residual_kwh"] = np.abs(df["residual_kwh"])
    df["is_injected_anomaly"] = labels
    return df, labels


def _eval_detector(y_true: np.ndarray, scores: np.ndarray, preds: np.ndarray, name: str) -> Dict[str, object]:
    return {
        "method": name,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "flagged_count": int(preds.sum()),
    }


def benchmark_anomaly_detectors(
    val_df: pd.DataFrame,
    val_pred: np.ndarray,
    test_df: pd.DataFrame,
    test_pred: np.ndarray,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Robust MAD Threshold, Isolation Forest, and PyTorch Autoencoder."""
    # Clean validation residuals (assumed predominantly normal)
    val_work = val_df[["timestamp", "total_grid_kwh", "hour_sin", "hour_cos", "is_weekend"]].copy()
    val_work["residual_kwh"] = val_work["total_grid_kwh"] - val_pred
    val_work["abs_residual_kwh"] = np.abs(val_work["residual_kwh"])
    val_work["rel_residual"] = val_work["residual_kwh"] / (val_pred + 1.0)

    inj_df, y_true = inject_synthetic_anomalies(test_df, test_pred, seed=seed)
    inj_df["rel_residual"] = inj_df["residual_kwh"] / (inj_df["predicted_kwh"] + 1.0)

    # 1. Robust Statistical Threshold (Median + MAD on validation residuals)
    med = float(np.median(val_work["residual_kwh"]))
    mad = float(np.median(np.abs(val_work["residual_kwh"] - med))) + 1e-6
    robust_z_test = np.abs(inj_df["residual_kwh"].values - med) / (1.4826 * mad)
    robust_preds = (robust_z_test > 3.5).astype(int)

    # 2. Isolation Forest
    feat_cols = ["residual_kwh", "abs_residual_kwh", "rel_residual", "hour_sin", "hour_cos", "is_weekend"]
    scaler = StandardScaler()
    X_val_s = scaler.fit_transform(val_work[feat_cols].values)
    X_te_s = scaler.transform(inj_df[feat_cols].values)

    iso = IsolationForest(n_estimators=150, contamination=0.02, random_state=seed)
    iso.fit(X_val_s)
    iso_scores = -iso.decision_function(X_te_s)
    iso_preds = (iso.predict(X_te_s) == -1).astype(int)

    # 3. PyTorch Autoencoder
    torch.manual_seed(seed)
    ae = LoadAutoencoder(in_dim=len(feat_cols), latent_dim=3)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    x_tr_t = torch.from_numpy(X_val_s.astype(np.float32))
    ae.train()
    for _ in range(40):
        opt.zero_grad()
        recon = ae(x_tr_t)
        loss = loss_fn(recon, x_tr_t)
        loss.backward()
        opt.step()

    ae.eval()
    with torch.no_grad():
        val_err = ((ae(x_tr_t) - x_tr_t) ** 2).mean(dim=1).numpy()
        te_t = torch.from_numpy(X_te_s.astype(np.float32))
        te_err = ((ae(te_t) - te_t) ** 2).mean(dim=1).numpy()
    thresh = float(np.quantile(val_err, 0.98))
    ae_preds = (te_err > thresh).astype(int)

    inj_df["robust_z"] = np.round(robust_z_test, 2)
    inj_df["anomaly_flag_robust"] = robust_preds
    inj_df["anomaly_flag_iforest"] = iso_preds
    inj_df["anomaly_flag_autoencoder"] = ae_preds

    # Also detect natural anomalies on unperturbed real holdout test set
    real_res = test_df["total_grid_kwh"].values - test_pred
    real_z = np.abs(real_res - med) / (1.4826 * mad)
    inj_df["natural_residual_kwh"] = np.round(real_res, 2)
    inj_df["natural_anomaly_flag"] = (real_z > 3.5).astype(int)

    bench = pd.DataFrame(
        [
            _eval_detector(y_true, robust_z_test, robust_preds, "Robust MAD Z-Score (>3.5)"),
            _eval_detector(y_true, iso_scores, iso_preds, "Isolation Forest"),
            _eval_detector(y_true, te_err, ae_preds, "PyTorch Autoencoder"),
        ]
    ).sort_values("f1", ascending=False).reset_index(drop=True)

    return bench, inj_df
