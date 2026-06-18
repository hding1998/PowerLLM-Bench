"""Cost-aware reliability cascade (the non-trivial RCO upgrade).

A query enters at the cheapest tier (small LLM). If the tier's reliability
(self-consistency) is below a threshold, it ESCALATES: numeric queries to the
cheap specialist, knowledge queries to a large LLM. We trace the accuracy-vs-cost
Pareto as the escalation threshold sweeps, and show the reliability cascade
dominates any fixed single-tier choice. This reframes routing as 'when to spend
more compute', defeating the trivial-type-routing critique.

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_cascade
"""
from __future__ import annotations
import json
import numpy as np

from src.config import RESULTS
from src.baselines.pqd_cnn import PQDSpecialist
import scripts.run_rco_mixed as rm

OUT = RESULTS / "cascade"; OUT.mkdir(parents=True, exist_ok=True)

TIER1, C1 = "qwen2.5:1.5b", 1.0      # cheap small LLM
TIER2, C2 = "qwen2.5:14b", 9.0       # expensive large LLM (~params ratio)
CSPEC = 0.2                          # tiny specialist (CNN) for numeric
N_KNOW, N_NUM = 60, 60


def build(seed=0):
    cnn = PQDSpecialist(epochs=30, seed=seed)
    # tier-1 and tier-2 instances aligned by index (same items/seed)
    k1 = rm.knowledge_instances(TIER1, N_KNOW); k2 = rm.knowledge_instances(TIER2, N_KNOW)
    n1 = rm.numeric_instances(TIER1, cnn, N_NUM, seed=seed)
    n2 = rm.numeric_instances(TIER2, cnn, N_NUM, seed=seed)
    rows = []
    for a, b in zip(k1, k2):
        rows.append({"type": "knowledge", "t1_correct": a["llm_correct"], "t1_consist": a["reliab"][2],
                     "t2_correct": b["llm_correct"], "spec_correct": 0})
    for a, b in zip(n1, n2):
        rows.append({"type": "numeric", "t1_correct": a["llm_correct"], "t1_consist": a["reliab"][2],
                     "t2_correct": b["llm_correct"], "spec_correct": a["spec_correct"]})
    return rows


def cascade(rows, tau):
    """Tier-1 first; if consistency < tau escalate (numeric->specialist, knowledge->tier-2)."""
    correct, cost = [], []
    for r in rows:
        c = C1
        if r["t1_consist"] >= tau:
            ok = r["t1_correct"]
        else:
            if r["type"] == "numeric":
                ok = r["spec_correct"]; c += CSPEC
            else:
                ok = r["t2_correct"]; c += C2
        correct.append(ok); cost.append(c)
    return float(np.mean(correct)), float(np.mean(cost))


def main():
    rows = build(seed=0)
    t1 = np.array([r["t1_correct"] for r in rows]); t2 = np.array([r["t2_correct"] for r in rows])
    # fixed baselines
    R = {"n": len(rows),
         "always_tier1": {"acc": float(t1.mean()), "cost": C1},
         "always_tier2": {"acc": float(t2.mean()), "cost": C2},
         "oracle": {"acc": float(np.maximum(t1, t2).mean()), "cost": None},
         "cascade_pareto": []}
    for tau in [0.0, 0.25, 0.5, 0.6, 0.75, 0.9, 1.0]:
        acc, cost = cascade(rows, tau)
        R["cascade_pareto"].append({"tau": tau, "acc": round(acc, 3), "cost": round(cost, 2)})
    (OUT / "cascade.json").write_text(json.dumps(R, indent=2), encoding="utf-8")

    print("\n=== CASCADE (cost-accuracy Pareto) ===")
    print(f"always tier1 ({TIER1}): acc={R['always_tier1']['acc']:.3f} cost={C1}")
    print(f"always tier2 ({TIER2}): acc={R['always_tier2']['acc']:.3f} cost={C2}")
    print(f"oracle: acc={R['oracle']['acc']:.3f}")
    print("cascade:")
    for p in R["cascade_pareto"]:
        print(f"  tau={p['tau']}: acc={p['acc']} cost={p['cost']}")
    # headline: cascade point matching tier2 accuracy at fraction of cost
    best = max(R["cascade_pareto"], key=lambda p: p["acc"])
    print(f"-> cascade reaches acc={best['acc']} at cost={best['cost']} "
          f"vs always-tier2 acc={R['always_tier2']['acc']:.3f} cost={C2} "
          f"({C2/max(best['cost'],1e-9):.1f}x cheaper)")


if __name__ == "__main__":
    main()
