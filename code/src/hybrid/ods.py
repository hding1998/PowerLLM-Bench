"""ODS-1: Transformer Operational Decision Support (fully ground-truthable).

Given recent oil-temperature (OT) history, a system must output a DECISION PACKAGE:
  - risk    : will OT exceed a high-temp threshold in the next H steps? (0/1)
  - action  : {reduce_load, monitor, normal}
  - text    : a short grounded situation assessment / justification

Ground truth (objective): risk from the ACTUAL future OT; correct action from risk.
We compare three systems on the SAME items:
  specialist : DLinear forecast + threshold rule (accurate numbers, canned decision)
  llm_only   : LLM forecasts mentally and decides (poor numbers)
  hybrid     : LLM orchestrates the DLinear tool + RAG, then decides (accurate + reasoned)

Metrics: risk accuracy/F1 & action accuracy (objective), decision quality (judge 0-10),
and faithfulness (does the hybrid's risk match the tool's forecast -> did it trust it).
"""
from __future__ import annotations
import re
import numpy as np

from ..models.client import LLMClient
from ..serialize.numeric import serialize_csv
from ..eval.extract import strip_think, extract_yes_no
from ..eval.metrics import accuracy, macro_f1

SYS = ("You are a transformer operations advisor. Decide overtemperature risk and "
       "the operational action. Reply EXACTLY as:\nRISK: <yes|no>\nACTION: "
       "<reduce_load|monitor|normal>\nREASON: <one or two sentences>")


def window_thresholds(X, delta=1.0):
    """Per-window local-excursion threshold = recent mean + delta*recent std.
    Robust to seasonal shift: 'will OT spike above its recent normal?'."""
    base = X[:, :, 0].mean(1); sd = X[:, :, 0].std(1)
    return base + delta * sd


def choose_delta(X, Y, target_rate=0.35):
    """Pick delta so the excursion-risk positive rate ~ target_rate."""
    peaks = Y[:, :, 0].max(1)
    base = X[:, :, 0].mean(1); sd = X[:, :, 0].std(1) + 1e-9
    z = (peaks - base) / sd                       # how many std the future peak rises
    return float(np.quantile(z, 1 - target_rate))


def ground_truth_risk(X, Y, delta):
    return (Y[:, :, 0].max(1) >= window_thresholds(X, delta)).astype(int)


def correct_action(risk):
    return "reduce_load" if risk else "normal"


def _parse(text):
    t = strip_think(text)
    risk = extract_yes_no(t)
    risk = 1 if risk == "Yes" else 0
    m = re.search(r"\b(reduce_load|monitor|normal)\b", t, re.IGNORECASE)
    action = m.group(1).lower() if m else ("reduce_load" if risk else "normal")
    return risk, action, t


def _forecast_implied_risk(forecast, thr):
    return int(np.max(forecast) >= thr)


# ---------------- systems ----------------
def sys_specialist(spec, X, thr):
    """Accurate numbers, but only a canned (non-reasoned) decision string."""
    fc = spec.predict(X)[:, :, 0]
    out = []
    for i in range(len(X)):
        r = _forecast_implied_risk(fc[i], thr[i])
        a = correct_action(r)
        out.append({"risk": r, "action": a,
                    "text": f"Forecast peak OT={fc[i].max():.2f} (z); "
                            f"alert level={thr[i]:.2f}; risk={'yes' if r else 'no'}; action={a}.",
                    "forecast_peak": float(fc[i].max())})
    return out


def sys_llm_only(model, X, seq_len, thr):
    client = LLMClient(model, temperature=0.0, max_tokens=512)
    out = []
    for i in range(len(X)):
        hist = serialize_csv(X[i, -seq_len:, 0], 3)
        prompt = (f"Recent oil-temperature history (z-scored): {hist}\n"
                  f"An overtemperature alert triggers if OT exceeds {thr[i]:.2f} (z) "
                  f"(its recent normal range).\n"
                  f"Will OT exceed {thr[i]:.2f} within the next 24 steps? Decide risk and action.")
        r, a, t = _parse(client.chat(prompt, system=SYS).get("text", ""))
        out.append({"risk": r, "action": a, "text": t})
    return out


def sys_hybrid(model, spec, X, thr, rag_fn=None):
    """LLM orchestrates the DLinear forecast tool (+RAG) then decides."""
    client = LLMClient(model, temperature=0.0, max_tokens=512)
    fc = spec.predict(X)[:, :, 0]
    out = []
    for i in range(len(X)):
        f = serialize_csv(fc[i], 3)
        ctx = rag_fn("transformer oil temperature overtemperature thermal limit") if rag_fn else ""
        prompt = (f"A statistical forecaster predicts the next 24 oil-temperature "
                  f"values (z-scored): {f}\n"
                  f"An overtemperature alert triggers if OT exceeds {thr[i]:.2f} (z) "
                  f"(its recent normal range).\n"
                  + (f"Reference knowledge:\n{ctx}\n" if ctx else "")
                  + "Using the forecast, decide overtemperature risk and the action.")
        r, a, t = _parse(client.chat(prompt, system=SYS).get("text", ""))
        out.append({"risk": r, "action": a, "text": t,
                    "forecast_peak": float(fc[i].max()),
                    "tool_risk": _forecast_implied_risk(fc[i], thr[i])})
    return out


# ---------------- scoring ----------------
def score_system(decisions, gt_risk):
    rp = np.array([d["risk"] for d in decisions])
    ap = [d["action"] for d in decisions]
    ag = [correct_action(r) for r in gt_risk]
    res = {"risk_acc": accuracy(gt_risk, rp),
           "risk_f1": macro_f1(gt_risk, rp, 2),
           "action_acc": accuracy(ag, ap)}
    # faithfulness: did the system's risk follow the tool's forecast?
    if all("tool_risk" in d for d in decisions):
        tr = np.array([d["tool_risk"] for d in decisions])
        res["faithfulness"] = float(np.mean(rp == tr))
    return res


DQ_SYS = (
    "You rate the QUALITY of a transformer-operations decision (0-10): reward "
    "decisions that are correct for the true situation, justified with the relevant "
    "numbers, actionable, and constraint-aware. Penalize vague, generic, or "
    "ungrounded text. Output ONLY JSON: {\"score\": <int 0-10>}.")


def decision_quality(decisions, gt_risk, judge_model="deepseek", sample=None):
    """LLM-as-judge score of decision text (the reasoning/decision-quality axis)."""
    from ..models.client import LLMClient
    client = LLMClient(judge_model, temperature=0.0, max_tokens=64)
    idx = range(len(decisions)) if sample is None else sample
    scores = []
    for i in idx:
        d = decisions[i]
        true = "HIGH overtemperature risk" if gt_risk[i] else "no overtemperature risk"
        prompt = (f"True situation: {true} in the next 24 steps.\n"
                  f"Candidate decision:\nRISK={'yes' if d['risk'] else 'no'}; "
                  f"ACTION={d['action']}\nText: {d['text']}\n\nRate 0-10. JSON only.")
        txt = client.chat(prompt, system=DQ_SYS).get("text", "")
        m = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', txt) or re.search(r"\b(\d+(?:\.\d+)?)\b", txt)
        if m:
            scores.append(max(0.0, min(10.0, float(m.group(1)))))
    return float(np.mean(scores)) if scores else None
