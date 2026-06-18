"""H1 numeric serialization protocols.

Tests whether the *encoding*, not model scale, bottlenecks LLM numeric ability.
  - 'csv'      : plain comma-separated rounded decimals (naive baseline)
  - 'llmtime'  : per-window min-max scale to [0,100], fixed 1-decimal, space-
                 separated digits (Gruver et al. 2023 'LLMTime' style)
Both are invertible for forecasting via the stored scaler.
"""
from __future__ import annotations
import numpy as np


def serialize_csv(values, prec=3):
    return ", ".join(f"{v:.{prec}f}" for v in values)


def _scale_window(values):
    v = np.asarray(values, dtype=float)
    lo, hi = v.min(), v.max()
    rng = (hi - lo) or 1.0
    scaled = (v - lo) / rng * 100.0
    return scaled, lo, rng


def serialize_llmtime(values, prec=1):
    scaled, lo, rng = _scale_window(values)
    toks = []
    for x in scaled:
        s = f"{x:.{prec}f}"
        toks.append(" ".join(list(s)))      # space between digits aids tokenization
    return " , ".join(toks), {"lo": lo, "rng": rng}


def deserialize_llmtime(nums, meta):
    """Inverse of llmtime scaling for predicted values."""
    arr = np.asarray(nums, dtype=float)
    return arr / 100.0 * meta["rng"] + meta["lo"]


def downsample(values, n_out=80):
    v = np.asarray(values, dtype=float)
    idx = np.linspace(0, len(v) - 1, n_out).astype(int)
    return v[idx]


def signal_features(values):
    """Compact hand features for PQD (rms, crest, thd-ish, spectral peaks)."""
    v = np.asarray(values, dtype=float)
    v = v - v.mean()
    rms = float(np.sqrt(np.mean(v ** 2)))
    peak = float(np.max(np.abs(v)))
    crest = peak / (rms + 1e-9)
    fft = np.abs(np.fft.rfft(v))
    fft[0] = 0
    fund = int(np.argmax(fft))
    total = float(np.sum(fft ** 2)) + 1e-9
    fund_p = float(fft[fund] ** 2) / total
    top = np.argsort(fft)[::-1][:5].tolist()
    return {"rms": round(rms, 4), "peak": round(peak, 4), "crest": round(crest, 3),
            "fundamental_bin": fund, "fundamental_power_frac": round(fund_p, 3),
            "top5_freq_bins": top}
