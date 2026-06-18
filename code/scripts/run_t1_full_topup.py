"""T1 full-288 top-up for representative models -> the 24-metric breakdown figure
that the accelerated 96-subset can't resolve at full granularity.

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_t1_full_topup
"""
from __future__ import annotations
import json
import numpy as np

from src.config import RESULTS
from src.tasks.t1_qa import run_t1, aggregate_t1

OUT = RESULTS / "t1_full"; OUT.mkdir(parents=True, exist_ok=True)
# instruct + cloud reps only (a local reasoning model on full-288 @3072 would take
# ~12h; its 96-subset T1 already exists in the frontier results).
REPS = ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:14b", "deepseek", "minimax"]


def main():
    R = {}
    for m in REPS:
        try:
            rows = run_t1(m, n=None)        # full 288
            by = {}
            for r in rows:
                by.setdefault(r["metric"], []).append(r["judge_score"])
            R[m] = {"overall": aggregate_t1(rows)["t1_overall"],
                    "by_metric": {k: float(np.mean([s for s in v if s is not None]))
                                  for k, v in by.items() if any(s is not None for s in v)}}
            print(f"{m}: overall={R[m]['overall']:.2f}, metrics={len(R[m]['by_metric'])}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{m} FAILED: {e}", flush=True)
        (OUT / "t1_full.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("done ->", OUT / "t1_full.json")


if __name__ == "__main__":
    main()
