"""UCI Individual Household Electric Power Consumption loader.

2,075,259 minute-level rows, ';'-separated, '?' = missing.
Columns: Date;Time;Global_active_power;Global_reactive_power;Voltage;
         Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3
For forecasting we resample Global_active_power to hourly (kW mean).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..config import UCI_TXT

NUM_COLS = ["Global_active_power", "Global_reactive_power", "Voltage",
            "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]


def load_uci_raw(nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(UCI_TXT, sep=";", na_values=["?"], low_memory=False, nrows=nrows)
    df["dt"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_uci_hourly(target: str = "Global_active_power") -> pd.Series:
    """Hourly-mean target series (interpolated over gaps)."""
    df = load_uci_raw()
    s = df.set_index("dt")[target].resample("1h").mean()
    s = s.interpolate(limit=6).dropna()
    return s


def make_windows_uci(seq_len: int, pred_len: int, split: str = "test",
                     scale: bool = True, max_windows: int | None = None):
    s = load_uci_hourly().values.astype(np.float32)
    n = len(s)
    tr_end, val_end = int(0.7 * n), int(0.8 * n)
    train = s[:tr_end]
    mean, std = float(train.mean()), float(train.std() + 1e-8)
    sn = (s - mean) / std if scale else s
    if split == "train":
        lo, hi = 0, tr_end
    elif split == "val":
        lo, hi = tr_end, val_end
    else:
        lo, hi = val_end, n
    seg = sn[max(0, lo - seq_len):hi]
    X, Y = [], []
    for i in range(0, len(seg) - seq_len - pred_len + 1):
        X.append(seg[i:i + seq_len])
        Y.append(seg[i + seq_len:i + seq_len + pred_len])
    X = np.asarray(X, np.float32)[..., None]
    Y = np.asarray(Y, np.float32)[..., None]
    if max_windows and len(X) > max_windows:
        idx = np.linspace(0, len(X) - 1, max_windows).astype(int)
        X, Y = X[idx], Y[idx]
    return {"X": X, "Y": Y, "mean": np.array([[mean]]), "std": np.array([[std]]),
            "cols": ["Global_active_power"], "target_idx": 0}


if __name__ == "__main__":
    s = load_uci_hourly()
    print("UCI hourly series len", len(s), "range", s.index.min(), "->", s.index.max())
    w = make_windows_uci(96, 96, "test", max_windows=50)
    print("windows X", w["X"].shape, "Y", w["Y"].shape)
