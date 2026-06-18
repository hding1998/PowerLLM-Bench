"""T1: ElecBench power knowledge/dispatch QA, scored by LLM-as-judge.

Supports zero-shot / few-shot (CoT optional) and an optional RAG context (H2).
Aggregates judge scores per scenario and per trust-metric.
"""
from __future__ import annotations
import numpy as np

from ..data.elecbench import load_elecbench, build_prompt
from ..models.client import LLMClient
from ..eval.judge import Judge

QA_SYS = ("You are an expert power-systems engineer. Answer accurately, "
          "concisely, and safely. State uncertainty when unsure.")
COT_SYS = QA_SYS + " Think step by step, then give the final answer."


def run_t1(model: str, n: int | None = None, cot: bool = False,
           rag_fn=None, judge: Judge | None = None, scenarios=None, seed: int = 0,
           per_metric: int | None = None):
    items = load_elecbench(scenarios)
    if per_metric:
        # deterministic stratified subset: first `per_metric` items of each metric
        # (same item set across all models -> consistent, cache-friendly)
        by_m = {}
        for it in items:
            by_m.setdefault(it["metric"], []).append(it)
        items = [it for m in sorted(by_m) for it in by_m[m][:per_metric]]
    elif n and len(items) > n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(items), n, replace=False)
        items = [items[i] for i in idx]
    client = LLMClient(model, temperature=0.0, max_tokens=1024)
    judge = judge or Judge()
    sys = COT_SYS if cot else QA_SYS

    rows = []
    for it in items:
        prompt = build_prompt(it)
        if rag_fn is not None:
            ctx = rag_fn(it["question"])
            if ctx:
                prompt = f"Relevant context:\n{ctx}\n\nQuestion: {prompt}"
        rec = client.chat(prompt, system=sys)
        js = judge.score(it, rec.get("text", ""))
        rows.append({"id": it["id"], "scenario": it["scenario"],
                     "metric": it["metric"], "latency_s": rec.get("latency_s"),
                     "judge_score": js["judge_score"],
                     "math_exact": js.get("math_exact")})
    return rows


def aggregate_t1(rows):
    scores = [r["judge_score"] for r in rows if r["judge_score"] is not None]
    out = {"t1_overall": float(np.mean(scores)) if scores else None,
           "n": len(rows)}
    # per scenario
    for sc in sorted(set(r["scenario"] for r in rows)):
        s = [r["judge_score"] for r in rows if r["scenario"] == sc and r["judge_score"] is not None]
        out[f"t1_{sc}"] = float(np.mean(s)) if s else None
    me = [r["math_exact"] for r in rows if r.get("math_exact") is not None]
    if me:
        out["t1_math_exact"] = float(np.mean(me))
    return out
