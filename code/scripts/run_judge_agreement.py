"""Judge reliability: agreement between two independent cloud judges (deepseek vs
minimax) on a T1 subset. Proxy for judge trustworthiness when human labels are
unavailable. Reports Pearson r, mean abs diff, within-1-point agreement.

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_judge_agreement
"""
from __future__ import annotations
import json
import numpy as np

from src.config import RESULTS
from src.tasks.t1_qa import run_t1
from src.eval.judge import Judge

OUT = RESULTS / "judge"; OUT.mkdir(parents=True, exist_ok=True)


def main():
    model = "qwen2.5:3b"          # the answers being judged (fixed)
    rows_a = run_t1(model, per_metric=2, judge=Judge("deepseek"))
    rows_b = run_t1(model, per_metric=2, judge=Judge("minimax"))
    a = {r["id"]: r["judge_score"] for r in rows_a}
    b = {r["id"]: r["judge_score"] for r in rows_b}
    ids = [i for i in a if a[i] is not None and b.get(i) is not None]
    xa = np.array([a[i] for i in ids]); xb = np.array([b[i] for i in ids])
    r = float(np.corrcoef(xa, xb)[0, 1]) if len(ids) > 2 and xa.std() > 0 and xb.std() > 0 else None
    mad = float(np.mean(np.abs(xa - xb)))
    within1 = float(np.mean(np.abs(xa - xb) <= 1.0))
    res = {"n": len(ids), "pearson_r": r, "mean_abs_diff": mad, "within_1pt": within1,
           "deepseek_mean": float(xa.mean()), "minimax_mean": float(xb.mean())}
    (OUT / "judge_agreement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("JUDGE AGREEMENT:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
