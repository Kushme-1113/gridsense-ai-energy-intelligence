"""PyTorch LSTM forecasting model with Apple Silicon MPS / CPU support."""

import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EnergyLSTM(nn.Module):
    """2-layer stacked LSTM for hourly electricity demand forecasting.

    Input tensor shape:  (batch_size, seq_len=24, num_features)
    LSTM output shape:   (batch_size, seq_len=24, hidden_size=64)
    Last timestep slice: (batch_size, hidden_size=64)
    Output head shape:   (batch_size, 1)
    """

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


def _build_sequences(
    X: np.ndarray, y: np.ndarray, seq_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(seq_len - 1, len(X)):
        xs.append(X[i - seq_len + 1 : i + 1])
        ys.append(y[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_lstm_forecaster(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seq_len: int = 24,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    """Train PyTorch LSTM with train-only scaling and early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_tr_s = x_scaler.fit_transform(X_train)
    y_tr_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    # Prepend tail of previous split so sequence windows cover every val/test target cleanly
    X_va_full = np.vstack([X_train[-(seq_len - 1) :], X_val])
    y_va_full = np.concatenate([y_train[-(seq_len - 1) :], y_val])
    X_te_full = np.vstack([X_val[-(seq_len - 1) :], X_test])
    y_te_full = np.concatenate([y_val[-(seq_len - 1) :], y_test])

    X_va_s = x_scaler.transform(X_va_full)
    y_va_s = y_scaler.transform(y_va_full.reshape(-1, 1)).ravel()
    X_te_s = x_scaler.transform(X_te_full)
    y_te_s = y_scaler.transform(y_te_full.reshape(-1, 1)).ravel()

    X_tr_seq, y_tr_seq = _build_sequences(X_tr_s, y_tr_s, seq_len)
    X_va_seq, y_va_seq = _build_sequences(X_va_s, y_va_s, seq_len)
    X_te_seq, _ = _build_sequences(X_te_s, y_te_s, seq_len)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x_t = torch.from_numpy(X_va_seq).to(device)
    val_y_t = torch.from_numpy(y_va_seq).to(device)

    model = EnergyLSTM(input_size=X_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history: List[Dict[str, float]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(val_x_t), val_y_t).item())
        scheduler.step(val_loss)
        tr_loss = float(np.mean(tr_losses))
        history.append({"epoch": ep, "train_loss": round(tr_loss, 5), "val_loss": round(val_loss, 5)})

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 6:
                break

    train_time_sec = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_pred_s = model(val_x_t).cpu().numpy()
        t_inf0 = time.perf_counter()
        test_x_t = torch.from_numpy(X_te_seq).to(device)
        test_pred_s = model(test_x_t).cpu().numpy()
        if device.type == "mps":
            torch.mps.synchronize()
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

    val_pred = y_scaler.inverse_transform(val_pred_s.reshape(-1, 1)).ravel()
    test_pred = y_scaler.inverse_transform(test_pred_s.reshape(-1, 1)).ravel()

    return {
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "device": device.type,
        "epochs_ran": len(history),
        "train_time_sec": train_time_sec,
        "test_inference_total_ms": round(inf_ms, 2),
        "test_inference_ms_per_sample": round(inf_ms / max(len(X_test), 1), 4),
        "history": history,
        "val_pred": np.clip(val_pred, 0.0, None),
        "test_pred": np.clip(test_pred, 0.0, None),
    }
