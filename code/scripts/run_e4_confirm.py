"""E4 LINCHPIN CONFIRMATION: does the CONDITIONAL loop (3 ingredients) beat
honest baselines, where the NAIVE loop failed?

Loop B (dispatch+blackstart QA):
  single_pass | naive_loop(heuristic) | rag_single | conditional(RAG+critic+selective)
  -> judge score + agentic overhead.

Loop A (forecasting, ETTh1):
  specialist_target_only(DLinear) | specialist_multivar(Ridge, honest ceiling) |
  llm_only | naive_loop | conditional(covariate-context + val-trust-gate + selective)
  -> MSE.

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_e4_confirm --model qwen2.5:3b
Cached + resumable.
"""
from __future__ import annotations
import argparse
import json
import numpy as np

from src.config import RESULTS
from src.data.ett import make_windows
from src.data.elecbench import load_elecbench, KNOWLEDGE_METRICS
from src.agent.tools import SpecialistForecaster, Retriever
from src.agent.corpus import get_corpus
from src.agent.loop_forecast import run_loop_forecast, run_conditional_forecast
from src.agent.loop_dispatch import run_loop_dispatch
from src.agent.verifier import LLMCriticVerifier
from src.tasks.t2_forecast import run_t2_llm
from src.eval.metrics import mse
from src.eval.judge import Judge

OUT = RESULTS / "e4"; OUT.mkdir(parents=True, exist_ok=True)


# ---------------- Loop B ----------------
def loop_b(model, n_items, max_iters, critic_model):
    items = load_elecbench(["dispatch", "blackstart"])
    if n_items and len(items) > n_items:
        idx = np.linspace(0, len(items) - 1, n_items).astype(int)
        items = [items[i] for i in idx]
    judge = Judge()
    retr = Retriever(get_corpus(), model="bge-m3:latest")
    rag_fn = lambda q: retr.retrieve(q, k=3)
    critic = LLMCriticVerifier(critic_model, retriever=retr, k=3)

    always_pass = lambda a, s: {"pass": True, "feedback": ""}

    def score_condition(use_rag, verify_fn, iters, selective=False):
        """selective=True: only engage RAG/critic/loop on KNOWLEDGE_METRICS items;
        all other items get a clean single pass (ingredient iii at the metric level)."""
        scores, calls, nit = [], [], []
        for it in items:
            engage = (not selective) or (it["metric"] in KNOWLEDGE_METRICS)
            ans, st = run_loop_dispatch(
                model, it,
                rag_fn=(rag_fn if (use_rag and engage) else None),
                max_iters=(iters if engage else 1),
                verify_fn=(verify_fn if engage else always_pass))
            js = judge.score(it, ans)
            if js["judge_score"] is not None:
                scores.append(js["judge_score"])
            calls.append(st["llm_calls"]); nit.append(st["n_iters"])
        return {"score": float(np.mean(scores)) if scores else None,
                "avg_calls": float(np.mean(calls)), "avg_iters": float(np.mean(nit))}

    return {
        "n": len(items),
        "knowledge_frac": float(np.mean([it["metric"] in KNOWLEDGE_METRICS for it in items])),
        "single_pass": score_condition(False, always_pass, 1),
        "naive_loop": score_condition(False, None, max_iters),                # heuristic verifier, uniform
        "rag_all": score_condition(True, always_pass, 1),                     # RAG on every item (the old, naive way)
        "rag_selective": score_condition(True, always_pass, 1, selective=True),
        "conditional": score_condition(True, critic, max_iters, selective=True),  # RAG+critic+metric-gated
    }


# ---------------- Loop A ----------------
def _ett_contexts(name, seq_len, pred_len, idx):
    """Exogenous context from the 6 load covariates the OT-specialist ignores."""
    mv = make_windows(name, seq_len, pred_len, "test", target_only=False)
    X = mv["X"][idx]
    cov = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
    ctxs = []
    for w in X:
        recent = w[-6:, :6].mean(0)           # recent covariate levels (z)
        trend = w[-6:, :6].mean(0) - w[:6, :6].mean(0)
        hi = cov[int(np.argmax(recent))]; tr = cov[int(np.argmax(np.abs(trend)))]
        ctxs.append(f"Exogenous loads (z-scored, the statistical model ignores these): "
                    f"highest now={hi}; fastest-changing={tr}. Loads lead oil-temperature.")
    return ctxs


def loop_a(model, name, seq_len, pred_len, n_win, max_iters):
    from sklearn.linear_model import Ridge
    mk = lambda s, p, sp: make_windows(name, s, p, sp, target_only=True)
    spec = SpecialistForecaster(mk, seq_len, pred_len, epochs=20)

    te = mk(seq_len, pred_len, "test")
    idx = np.linspace(0, len(te["X"]) - 1, n_win).astype(int)
    X, Y = te["X"][idx], te["Y"][idx]
    base = spec.predict(X)

    # honest ceiling: multivariate Ridge on COMPACT robust features
    # (last value + recent-24 mean of each of the 7 channels) -> low-dim, no overfit.
    def compact(W):  # W:(n,seq,7) -> (n,14)
        return np.concatenate([W[:, -1, :], W[:, -24:, :].mean(1)], axis=1)
    trv = make_windows(name, seq_len, pred_len, "train", target_only=False)
    tev = make_windows(name, seq_len, pred_len, "test", target_only=False)
    ti = trv["target_idx"]                 # OT is index 6 in multivariate cols, NOT 0
    Xtr = compact(trv["X"]); Ytr = trv["Y"][:, :, ti]
    Xte = compact(tev["X"][idx])
    ridge = Ridge(alpha=10.0).fit(Xtr, Ytr)
    mv_pred = ridge.predict(Xte)[:, :, None]

    # LLM-only
    llm = run_t2_llm(model, mk, seq_len, pred_len, mode="csv", max_windows=n_win)

    # contexts (exogenous covariates)
    ctxs = _ett_contexts(name, seq_len, pred_len, idx)

    # validation trust-gate: did single-pass correction help on val? (discriminative)
    va = mk(seq_len, pred_len, "val")
    vidx = np.linspace(0, len(va["X"]) - 1, min(30, len(va["X"]))).astype(int)
    Xv, Yv = va["X"][vidx], va["Y"][vidx]
    base_v = spec.predict(Xv)
    ctx_v = _ett_contexts(name, seq_len, pred_len, vidx)
    corr_v, _ = run_loop_forecast(model, Xv, base_v, ctx_v, pred_len, max_iters=1)
    trust = mse(Yv, corr_v) <= mse(Yv, base_v)

    # naive loop (no context, uniform)
    naive, _ = run_loop_forecast(model, X, base, [""] * len(X), pred_len, max_iters=max_iters)
    # conditional loop (context + trust gate + selective)
    cond, stats = run_conditional_forecast(model, X, base, ctxs, pred_len,
                                           trust_global=trust, max_iters=max_iters)
    trig = float(np.mean([s["triggered"] for s in stats]))

    return {"dataset": name, "n": len(X), "trust_gate": bool(trust),
            "frac_triggered": trig,
            "specialist_target_only": mse(Y, base),
            "specialist_multivar_ridge": mse(Y, mv_pred),
            "llm_only": llm["mse"],
            "naive_loop": mse(Y, naive),
            "conditional_loop": mse(Y, cond)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--critic", default="qwen2.5:14b")
    ap.add_argument("--n_items", type=int, default=24)
    ap.add_argument("--n_win", type=int, default=40)
    a = ap.parse_args()

    R = {"model": a.model, "critic": a.critic}
    print("== E4 Loop B (dispatch+blackstart) ==", flush=True)
    R["loopB"] = loop_b(a.model, a.n_items, 3, a.critic)
    print(json.dumps(R["loopB"], indent=2), flush=True)
    print("== E4 Loop A (ETTh1) ==", flush=True)
    R["loopA_ETTh1"] = loop_a(a.model, "ETTh1", 96, 24, a.n_win, 2)
    print(json.dumps(R["loopA_ETTh1"], indent=2), flush=True)

    tag = f"{a.model}_crit_{a.critic}_n{a.n_items}_w{a.n_win}".replace(":", "_").replace(".", "")
    (OUT / f"e4_{tag}.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    verdict(R)


def verdict(R):
    b = R["loopB"]; a = R["loopA_ETTh1"]
    print("\n" + "=" * 64 + "\nE4 LINCHPIN VERDICT\n" + "=" * 64)
    print(f"Loop B (judge/10, higher=better; knowledge_frac={b.get('knowledge_frac',0):.2f}):")
    for k in ("single_pass", "naive_loop", "rag_all", "rag_selective", "conditional"):
        if k in b:
            print(f"  {k:<14} {b[k]['score']:.2f}  (avg_calls={b[k]['avg_calls']:.1f})")
    bwin = (b["conditional"]["score"] or 0) > (b["single_pass"]["score"] or 0)
    print(f"  -> conditional beats single-pass: {'YES' if bwin else 'NO'}")
    print("Loop A ETTh1 (MSE, lower=better):")
    for k in ("specialist_target_only", "specialist_multivar_ridge", "llm_only",
              "naive_loop", "conditional_loop"):
        print(f"  {k:<26} {a[k]:.4f}")
    awin = a["conditional_loop"] < a["specialist_target_only"]
    aceil = a["conditional_loop"] < a["specialist_multivar_ridge"]
    print(f"  trust_gate={a['trust_gate']} frac_triggered={a['frac_triggered']:.2f}")
    print(f"  -> conditional beats target-only specialist: {'YES' if awin else 'NO'}")
    print(f"  -> conditional beats multivariate ceiling:   {'YES' if aceil else 'NO'}")
    print("-" * 64)
    print(f"LINCHPIN: Loop B {'HOLDS' if bwin else 'weak'} | "
          f"Loop A {'HOLDS' if awin else 'does not beat specialist (honest)'}")


if __name__ == "__main__":
    main()
