"""Significance utilities: bootstrap CIs and paired tests for the rigor round."""
from __future__ import annotations
import numpy as np


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boots = [rng.choice(v, len(v), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "std": float(v.std())}


def paired_diff_test(a, b, n_boot=2000, seed=0):
    """Paired difference a-b: bootstrap CI of mean diff + Wilcoxon signed-rank p.
    Returns mean_diff, CI, p_value, and whether the 95% CI excludes 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    boots = [rng.choice(d, len(d), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = None
    try:
        from scipy.stats import wilcoxon
        if np.any(d != 0):
            p = float(wilcoxon(a, b).pvalue)
    except Exception:  # noqa: BLE001
        pass
    return {"mean_diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "wilcoxon_p": p, "significant_95ci": bool(lo > 0 or hi < 0)}
