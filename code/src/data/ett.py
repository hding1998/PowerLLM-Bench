"""ETT (Electricity Transformer Temperature) loader + forecasting windows.

Each CSV: date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT  (OT = oil temp, target).
Standard long-sequence-forecasting splits follow the Informer convention:
ETTh*: 12/4/4 months train/val/test; ETTm*: same in 15-min steps.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..config import ETT_DIR

ETT_FILES = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
FEATURES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
TARGET = "OT"


def load_ett(name: str = "ETTh1") -> pd.DataFrame:
    df = pd.read_csv(ETT_DIR / f"{name}.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


def _informer_split_bounds(name: str):
    """Return (train_end, val_end) row indices, Informer convention."""
    if name.startswith("ETTh"):
        h = 30 * 24
        return 12 * h, 16 * h            # 12mo train, +4mo val, rest test
    else:  # ETTm: 15-min
        m = 30 * 24 * 4
        return 12 * m, 16 * m


def make_windows(name: str, seq_len: int, pred_len: int,
                 split: str = "test", target_only: bool = True,
                 scale: bool = True, max_windows: int | None = None):
    """Sliding windows for forecasting.

    Returns dict with X (n, seq_len, C), Y (n, pred_len, C_target),
    plus scaler stats (mean/std fitted on train) for inverse-transform.
    """
    df = load_ett(name)
    cols = [TARGET] if target_only else FEATURES
    data = df[cols].values.astype(np.float32)

    tr_end, val_end = _informer_split_bounds(name)
    train = data[:tr_end]
    mean = train.mean(0, keepdims=True)
    std = train.std(0, keepdims=True) + 1e-8
    if scale:
        data_n = (data - mean) / std
    else:
        data_n = data

    if split == "train":
        lo, hi = 0, tr_end
    elif split == "val":
        lo, hi = tr_end, val_end
    else:
        lo, hi = val_end, len(data_n)
    # need history seq_len before lo
    seg = data_n[max(0, lo - seq_len):hi]

    X, Y = [], []
    last = len(seg) - seq_len - pred_len + 1
    for i in range(0, last):
        X.append(seg[i:i + seq_len])
        Y.append(seg[i + seq_len:i + seq_len + pred_len])
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if target_only:
        Y = Y[..., :1]
    if max_windows and len(X) > max_windows:
        idx = np.linspace(0, len(X) - 1, max_windows).astype(int)
        X, Y = X[idx], Y[idx]
    return {"X": X, "Y": Y, "mean": mean, "std": std, "cols": cols,
            "target_idx": cols.index(TARGET)}


if __name__ == "__main__":
    df = load_ett("ETTh1")
    print("ETTh1 shape", df.shape, "cols", list(df.columns))
    w = make_windows("ETTh1", 96, 96, "test", target_only=True, max_windows=100)
    print("windows X", w["X"].shape, "Y", w["Y"].shape)
