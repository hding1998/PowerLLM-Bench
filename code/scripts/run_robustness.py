"""Robustness axis: input-noise sensitivity of LLM forecasters vs specialists.

Inject Gaussian noise (z-space sigma) into the history window; measure MSE
degradation for the LLM (csv) vs DLinear. Tests the 'small noise breaks LLM
forecasters' phenomenon on power data and quantifies relative fragility.

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_robustness
"""
from __future__ import annotations
import json
import numpy as np

from src.config import RESULTS
from src.data.ett import make_windows
from src.baselines.forecast import DLinear, _train_torch, _predict
from src.tasks.t2_forecast import run_t2_llm
from src.eval.metrics import mse

OUT = RESULTS / "robustness"; OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["qwen2.5:3b", "qwen2.5:14b"]
SIGMAS = [0.0, 0.05, 0.1, 0.2]
SEQ, PRED, NWIN = 96, 24, 60


def main():
    mk = lambda s, p, sp: make_windows("ETTh1", s, p, sp, target_only=True)
    tr = mk(SEQ, PRED, "train"); va = mk(SEQ, PRED, "val"); te = mk(SEQ, PRED, "test")
    spec = _train_torch(DLinear(SEQ, PRED), tr["X"], tr["Y"], va["X"], va["Y"], epochs=20)
    idx = np.linspace(0, len(te["X"]) - 1, NWIN).astype(int)
    X0, Y = te["X"][idx], te["Y"][idx]

    R = {"sigmas": SIGMAS, "specialist": {}, "llm": {m: {} for m in MODELS}}
    rng = np.random.default_rng(0)
    for sig in SIGMAS:
        Xn = X0 + rng.normal(0, sig, X0.shape).astype(np.float32) if sig > 0 else X0
        R["specialist"][str(sig)] = mse(Y, _predict(spec, Xn))
        # build a windows_fn that returns the noised test set so run_t2_llm uses it
        def mk_noised(s, p, split, _Xn=Xn, _Y=Y):
            if split == "test":
                return {"X": _Xn, "Y": _Y, "mean": te["mean"], "std": te["std"],
                        "cols": te["cols"], "target_idx": te["target_idx"]}
            return mk(s, p, split)
        for m in MODELS:
            r = run_t2_llm(m, mk_noised, SEQ, PRED, mode="csv", max_windows=NWIN)
            R["llm"][m][str(sig)] = r["mse"]
        print(f"sigma={sig}: spec={R['specialist'][str(sig)]:.3f} "
              + " ".join(f"{m}={R['llm'][m][str(sig)]:.3f}" for m in MODELS), flush=True)

    (OUT / "robustness.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    # degradation ratio (sigma .1 vs 0)
    print("\nDegradation (MSE at sig=.1 / sig=0):")
    print(f"  specialist: {R['specialist']['0.1']/max(R['specialist']['0.0'],1e-9):.2f}x")
    for m in MODELS:
        print(f"  {m}: {R['llm'][m]['0.1']/max(R['llm'][m]['0.0'],1e-9):.2f}x")


if __name__ == "__main__":
    main()
