"""Dataset characterization (EDA) for PowerLLM-Bench — pure CPU, no LLM.

Profiles every dataset so the formal experiment can choose horizons, seq lengths,
metrics, and interpret the LLM-vs-specialist gap.  Writes results/eda/eda.json.

Run:  python -m scripts.eda
"""
from __future__ import annotations
import json
import numpy as np

from src.config import RESULTS
from src.data import ett, uci, elecbench, hf
from src.data.pqd_mat import load_pqd
from src.serialize.numeric import signal_features

OUT = RESULTS / "eda"; OUT.mkdir(parents=True, exist_ok=True)


# ---------- time-series helpers ----------
def acf(x, lags):
    x = np.asarray(x, float); x = x - x.mean()
    denom = np.sum(x * x) + 1e-12
    return {int(l): float(np.sum(x[l:] * x[:-l]) / denom) for l in lags}


def spectral_entropy(x):
    """Forecastability proxy in [0,1]; low = very predictable."""
    x = np.asarray(x, float) - np.mean(x)
    p = np.abs(np.fft.rfft(x)) ** 2
    p = p[1:]                                   # drop DC
    if p.sum() <= 0:
        return None
    p = p / p.sum()
    h = -np.sum(p * np.log(p + 1e-12))
    return float(h / np.log(len(p)))


def trend_strength(x):
    x = np.asarray(x, float)
    t = np.arange(len(x))
    a, b = np.polyfit(t, x, 1)
    fit = a * t + b
    var_res = np.var(x - fit); var_tot = np.var(x) + 1e-12
    return {"slope_per_step": float(a), "trend_R2": float(1 - var_res / var_tot)}


def dominant_period(x, fmax_period=400):
    x = np.asarray(x, float) - np.mean(x)
    p = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x))
    p[0] = 0
    k = int(np.argmax(p))
    if freqs[k] == 0:
        return None
    return float(1.0 / freqs[k])


def profile_series(x, name, lags=(1, 24, 168)):
    x = np.asarray(x, float)
    return {
        "name": name, "n": int(len(x)),
        "mean": float(np.mean(x)), "std": float(np.std(x)),
        "min": float(np.min(x)), "max": float(np.max(x)),
        "cv": float(np.std(x) / (abs(np.mean(x)) + 1e-9)),
        "acf": acf(x, [l for l in lags if l < len(x)]),
        "spectral_entropy": spectral_entropy(x),
        "dominant_period": dominant_period(x),
        **trend_strength(x),
    }


# ---------- per-dataset ----------
def eda_ett():
    out = {}
    for n in ett.ETT_FILES:
        df = ett.load_ett(n)
        out[n] = {
            "shape": list(df.shape),
            "OT": profile_series(df["OT"].values, f"{n}.OT"),
            "load_corr_with_OT": {c: float(np.corrcoef(df[c], df["OT"])[0, 1])
                                  for c in ett.FEATURES if c != "OT"},
        }
    return out


def eda_uci():
    s = uci.load_uci_hourly()
    raw = uci.load_uci_raw()
    miss = {c: float(raw[c].isna().mean()) for c in uci.NUM_COLS}
    return {"hourly_len": int(len(s)), "missing_frac_raw": miss,
            "Global_active_power_hourly": profile_series(s.values, "UCI.GAP.hourly")}


def eda_pqd():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    X, y, classes = load_pqd()
    # per-class feature summary
    feats = np.array([[signal_features(x)[k] for k in
                       ("rms", "peak", "crest", "fundamental_power_frac")]
                      for x in X])
    per_class = {}
    for ci, c in enumerate(classes):
        m = feats[y == ci].mean(0)
        per_class[c] = {"rms": float(m[0]), "peak": float(m[1]),
                        "crest": float(m[2]), "fund_pwr_frac": float(m[3])}
    # intrinsic separability: linear probe on hand features (5-fold)
    Xn = (feats - feats.mean(0)) / (feats.std(0) + 1e-9)
    lp = float(np.mean(cross_val_score(
        LogisticRegression(max_iter=500), Xn, y, cv=5)))
    # raw-signal linear probe (normalized waveform)
    Xr = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    lp_raw = float(np.mean(cross_val_score(
        LogisticRegression(max_iter=300), Xr, y, cv=3)))
    return {"n": int(len(X)), "n_classes": len(classes), "sig_len": int(X.shape[1]),
            "linear_probe_acc_features": lp,
            "linear_probe_acc_rawsignal": lp_raw,
            "per_class_features": per_class}


def eda_elecbench():
    items = elecbench.load_elecbench()
    by_metric, by_scenario = {}, {}
    for it in items:
        ql = len(it["question"].split()); al = len(it["reference"].split())
        by_metric.setdefault(it["metric"], []).append((ql, al))
        by_scenario.setdefault(it["scenario"], []).append((ql, al))
    def summ(d):
        return {k: {"n": len(v),
                    "q_words_mean": float(np.mean([a for a, _ in v])),
                    "ans_words_mean": float(np.mean([b for _, b in v]))}
                for k, v in d.items()}
    return {"n": len(items), "by_metric": summ(by_metric),
            "by_scenario": summ(by_scenario)}


def eda_hf():
    out = {}
    for name in hf.HF_FILES:
        items = hf.load_hf(name)
        ans = [it["answer"] for it in items]
        plen = float(np.mean([len(it["prompt"].split()) for it in items]))
        bal = {a: ans.count(a) / len(ans) for a in set(ans)}
        out[name] = {"n": len(items), "type": items[0]["type"],
                     "prompt_words_mean": round(plen, 1), "answer_balance": bal}
    return out


def main():
    R = {}
    print("ETT...", flush=True);        R["ETT"] = eda_ett()
    print("PQD...", flush=True);        R["PQD"] = eda_pqd()
    print("ElecBench...", flush=True);  R["ElecBench"] = eda_elecbench()
    print("HF...", flush=True);         R["HF"] = eda_hf()
    print("UCI (2M rows, slow)...", flush=True); R["UCI"] = eda_uci()
    (OUT / "eda.json").write_text(json.dumps(R, indent=2), encoding="utf-8")

    # ---- readable highlights ----
    print("\n" + "=" * 60 + "\nEDA HIGHLIGHTS\n" + "=" * 60)
    print("\n[Time series forecastability]  (spec_entropy: low=easy)")
    for n in ett.ETT_FILES:
        o = R["ETT"][n]["OT"]
        print(f"  {n}.OT  H={o['spectral_entropy']:.3f}  acf24={o['acf'].get(24,float('nan')):.2f}"
              f"  trendR2={o['trend_R2']:.2f}  period~{o['dominant_period']:.0f}  cv={o['cv']:.2f}")
    u = R["UCI"]["Global_active_power_hourly"]
    print(f"  UCI.GAP H={u['spectral_entropy']:.3f}  acf24={u['acf'].get(24,float('nan')):.2f}"
          f"  period~{u['dominant_period']:.0f}  cv={u['cv']:.2f}")
    print("\n[PQD separability]")
    print(f"  linear-probe acc (hand features) : {R['PQD']['linear_probe_acc_features']:.3f}")
    print(f"  linear-probe acc (raw waveform)  : {R['PQD']['linear_probe_acc_rawsignal']:.3f}")
    print("\n[ElecBench] 24 metrics x12, 4 scenarios; mean answer length per scenario:")
    for sc, v in R["ElecBench"]["by_scenario"].items():
        print(f"  {sc:<12} q~{v['q_words_mean']:.0f}w  ans~{v['ans_words_mean']:.0f}w")
    print("\nSaved -> results/eda/eda.json")


if __name__ == "__main__":
    main()
