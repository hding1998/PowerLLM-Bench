"""Loop A: specialist-in-the-loop forecasting.

Per window: a statistical specialist (DLinear) produces a base forecast; the LLM
iteratively *revises* it using recent history + calendar context, and a physical
verifier accepts/rejects and feeds back. The loop never sees ground truth (no
leakage); MSE is computed afterwards by the experiment harness.
"""
from __future__ import annotations
import numpy as np

from ..models.client import LLMClient
from ..serialize.numeric import serialize_csv
from ..eval.extract import extract_number_list
from .loop import run_loop
from .verifier import forecast_verifier

FC_SYS = ("You are a senior load-forecasting engineer. A statistical model gives a "
          "base forecast; you refine it ONLY where domain context justifies it "
          "(calendar effects, recent regime changes). Stay close to the base "
          "otherwise. Output ONLY the revised values as a comma-separated list.")


def _propose_fn(client, pred_len, context):
    def propose(state):
        base = state["base"]; hist = state["hist"]
        base_str = serialize_csv(base, 3)
        hist_str = serialize_csv(hist[-48:], 3)
        fb = state.get("feedback", "")
        prompt = (f"Recent history (z-scored): {hist_str}\n"
                  f"Base forecast ({pred_len} steps): {base_str}\n"
                  f"Context: {context}\n"
                  + (f"Verifier feedback on your last attempt: {fb}\n" if fb else "")
                  + f"Output the revised {pred_len} values, comma-separated.")
        rec = client.chat(prompt, system=FC_SYS)
        nums = extract_number_list(rec.get("text", ""), pred_len)
        if not nums or len(nums) < pred_len:
            pred = np.asarray(base, float)            # fall back to specialist
        else:
            pred = np.asarray(nums[:pred_len], float)
        tel = {"llm_calls": 1, "latency_s": rec.get("latency_s") or 0.0,
               "tokens": (rec.get("raw_meta") or {}).get("eval_count") or 0}
        return pred, tel
    return propose


def _update_fn(state, proposal, verdict):
    s = dict(state)
    s["feedback"] = verdict["feedback"]
    return s


def _anomaly_score(hist, recent=24):
    """How unusual is the recent window vs the full history (volatility ratio)."""
    h = np.asarray(hist, float)
    if len(h) <= recent:
        return 1.0
    full = np.std(np.diff(h)) + 1e-9
    rec = np.std(np.diff(h[-recent:])) + 1e-9
    return float(rec / full)


def run_conditional_forecast(model, X, base_preds, contexts, pred_len,
                             trust_global=True, anomaly_thresh=1.3, max_iters=2):
    """Conditional Loop A (the three ingredients):
      (i) exogenous `contexts` the target-only specialist lacks,
      (ii) physical verifier (clip), plus a discriminative GLOBAL trust gate
           (`trust_global`, set by validation: did LLM adjustment help?),
      (iii) SELECTIVE triggering: only invoke the LLM on anomalous windows
            (recent volatility >> historical) AND when globally trusted; otherwise
            keep the specialist base. -> the loop never harms 'easy' regimes.
    Returns (final_preds, stats).
    """
    client = LLMClient(model, temperature=0.0, max_tokens=512)
    finals = np.array(base_preds, copy=True)
    stats = []
    for i in range(len(X)):
        hist = X[i, :, 0]; base = base_preds[i, :, 0]
        a = _anomaly_score(hist)
        triggered = bool(trust_global and a >= anomaly_thresh)
        if not triggered:
            stats.append({"triggered": False, "anomaly": a, "n_iters": 0,
                          "llm_calls": 0, "passed": True})
            continue
        state = {"hist": hist, "base": base}
        res = run_loop(
            state,
            propose_fn=_propose_fn(client, pred_len, contexts[i] if contexts else ""),
            verify_fn=lambda p, st: forecast_verifier(p, st),
            update_fn=_update_fn, max_iters=max_iters)
        finals[i, :, 0] = res.steps[-1].verdict.get("fixed", res.final_proposal)
        ov = res.overhead
        stats.append({"triggered": True, "anomaly": a, "n_iters": res.n_iters,
                      "llm_calls": ov["llm_calls"], "passed": res.passed})
    return finals, stats


def run_loop_forecast(model, X, base_preds, contexts, pred_len, max_iters=3):
    """X:(n,seq,1), base_preds:(n,pred_len,1) specialist forecast, contexts:list[str].
    Returns (final_preds:(n,pred_len,1), stats:list[dict]).
    """
    client = LLMClient(model, temperature=0.0, max_tokens=512)
    finals = np.zeros_like(base_preds)
    stats = []
    for i in range(len(X)):
        hist = X[i, :, 0]; base = base_preds[i, :, 0]
        state = {"hist": hist, "base": base}
        res = run_loop(
            state,
            propose_fn=_propose_fn(client, pred_len, contexts[i] if contexts else ""),
            verify_fn=lambda p, st: forecast_verifier(p, st),
            update_fn=_update_fn,
            max_iters=max_iters)
        # accept the verifier-clipped version of the final proposal (safety)
        final = res.steps[-1].verdict.get("fixed", res.final_proposal)
        finals[i, :, 0] = final
        ov = res.overhead
        stats.append({"n_iters": res.n_iters, "passed": res.passed,
                      "llm_calls": ov["llm_calls"], "latency_s": ov["latency_s"]})
    return finals, stats
