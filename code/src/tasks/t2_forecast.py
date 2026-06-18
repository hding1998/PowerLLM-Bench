"""T2: LLM as a zero-shot forecaster (H1 serialization), compared in z-space
with the specialist baselines. Operates on standardized windows so MSE/MAE are
directly comparable to baselines.forecast.
"""
from __future__ import annotations
import numpy as np

from ..models.client import LLMClient
from ..serialize.numeric import serialize_csv, serialize_llmtime, deserialize_llmtime
from ..eval.extract import extract_number_list, extract_llmtime_numbers
from ..eval.metrics import mse, mae

FC_SYS = ("You are a time-series forecaster. Given a history of standardized "
          "values, output ONLY the next values as a comma-separated list of "
          "numbers, no words.")


def _prompt(hist_vals, pred_len, mode):
    if mode == "llmtime":
        s, meta = serialize_llmtime(hist_vals)
        body = (f"History ({len(hist_vals)} values, digit-spaced):\n{s}\n\n"
                f"Output the next {pred_len} values in the SAME digit-spaced format, "
                "comma-separated.")
        return body, meta
    s = serialize_csv(hist_vals, prec=3)
    body = (f"History ({len(hist_vals)} values):\n{s}\n\n"
            f"Output exactly the next {pred_len} values, comma-separated.")
    return body, None


def run_t2_llm(model, make_windows_fn, seq_len, pred_len, mode="csv",
               max_windows=100, seed=0):
    te = make_windows_fn(seq_len, pred_len, "test")
    X, Y = te["X"], te["Y"]
    if max_windows and len(X) > max_windows:
        idx = np.linspace(0, len(X) - 1, max_windows).astype(int)
        X, Y = X[idx], Y[idx]
    client = LLMClient(model, temperature=0.0, max_tokens=512, reasoning_budget=False)

    preds = np.zeros_like(Y)
    n_parse_fail = 0
    for i in range(len(X)):
        hist = X[i, :, 0]
        body, meta = _prompt(hist, pred_len, mode)
        rec = client.chat(body, system=FC_SYS)
        if mode == "llmtime":
            nums = extract_llmtime_numbers(rec.get("text", ""), pred_len)
        else:
            nums = extract_number_list(rec.get("text", ""), pred_len)
        if not nums:
            preds[i, :, 0] = hist[-1]          # persistence fallback
            n_parse_fail += 1
            continue
        vals = np.asarray(nums[:pred_len], dtype=float)
        if mode == "llmtime" and meta is not None:
            vals = deserialize_llmtime(vals, meta)
        if len(vals) < pred_len:               # pad short outputs
            vals = np.concatenate([vals, np.full(pred_len - len(vals), vals[-1])])
        # safety: replace non-finite and clip to a sane range around history
        vals = np.nan_to_num(vals, nan=hist[-1], posinf=hist[-1], neginf=hist[-1])
        lo = hist.min() - 5 * hist.std(); hi = hist.max() + 5 * hist.std()
        preds[i, :, 0] = np.clip(vals, lo, hi)
    return {"model": model, "mode": mode, "n": len(X),
            "mse": mse(Y, preds), "mae": mae(Y, preds),
            "parse_fail_rate": n_parse_fail / len(X)}
