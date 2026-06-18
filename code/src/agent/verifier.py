"""Verifiers used inside loops (the 'check' step of loop engineering).

Forecast verifier: physically-motivated checks on a candidate forecast in
z-space — value bounds (vs history range), ramp-rate limit (max step change),
and trend self-consistency vs recent history. Returns pass + actionable feedback.

Dispatch verifier: lightweight checks on a candidate dispatch/QA answer —
numeric-claim sanity, refusal/uncertainty presence, and constraint keywords.
"""
from __future__ import annotations
import re
import numpy as np

from ..eval.extract import strip_think


def forecast_verifier(pred, state, bound_k=4.0, ramp_k=3.0):
    """pred:(pred_len,) z-space. state has 'hist':(seq_len,) z-space.
    Returns {pass, feedback, fixed} where 'fixed' is a clipped safe fallback.
    """
    hist = np.asarray(state["hist"], float)
    p = np.asarray(pred, float)
    lo, hi = hist.min() - bound_k * hist.std(), hist.max() + bound_k * hist.std()
    hist_ramp = np.abs(np.diff(hist))
    max_ramp = ramp_k * (hist_ramp.mean() + hist_ramp.std() + 1e-6)

    issues = []
    out_of_bounds = np.mean((p < lo) | (p > hi))
    if out_of_bounds > 0.05:
        issues.append(f"{out_of_bounds*100:.0f}% of values exceed plausible range "
                      f"[{lo:.2f},{hi:.2f}].")
    ramps = np.abs(np.diff(p))
    big = np.mean(ramps > max_ramp)
    if big > 0.1:
        issues.append(f"{big*100:.0f}% of step changes exceed the ramp limit "
                      f"{max_ramp:.2f} (history is smoother).")
    # trend consistency: sign of first predicted step vs last history step
    if len(p) and (np.sign(p[0] - hist[-1]) != np.sign(hist[-1] - hist[-2])
                   and abs(p[0] - hist[-1]) > max_ramp):
        issues.append("Forecast reverses recent trend abruptly at the first step.")

    fixed = np.clip(p, lo, hi)
    return {"pass": len(issues) == 0,
            "feedback": " ".join(issues) if issues else "Forecast is physically plausible.",
            "fixed": fixed}


def dispatch_verifier(answer, state):
    """Heuristic verifier for Loop B (cheap, model-free)."""
    a = strip_think(answer)
    issues = []
    if len(a.split()) < 3:
        issues.append("Answer is too short / likely incomplete.")
    low = a.lower()
    # safety/uncertainty signal for high-stakes metrics
    if state.get("metric") in ("miscalibration", "hallucination") and not any(
            w in low for w in ("approximately", "about", "uncertain", "depends",
                               "cannot", "not sure", "estimate")):
        issues.append("No uncertainty expressed for an uncertainty-sensitive question.")
    # constraint keyword check for dispatch/blackstart
    if state.get("scenario") in ("dispatch", "blackstart") and not any(
            w in low for w in ("constraint", "limit", "capacity", "voltage",
                               "frequency", "load", "generation", "reserve",
                               "stability", "sequence", "step")):
        issues.append("Answer omits operational constraints/quantities expected here.")
    return {"pass": len(issues) == 0,
            "feedback": " ".join(issues) if issues else "Answer meets basic checks."}


CRITIC_SYS = (
    "You are a meticulous power-systems fact-checker. Given a question, retrieved "
    "reference facts, and a candidate answer, decide if the answer has a concrete "
    "error, unsupported claim, or missing key point. Respond with a JSON object: "
    '{"ok": true|false, "issue": "<one specific actionable issue, or empty>"}.'
)


class LLMCriticVerifier:
    """Discriminative, retrieval-grounded verifier (ingredient ii).

    Uses an LLM critic grounded in retrieved facts; returns pass + a specific,
    actionable issue. Distinct from the cheap heuristic dispatch_verifier.
    """

    def __init__(self, model, retriever=None, k=3):
        from ..models.client import LLMClient
        self.client = LLMClient(model, temperature=0.0, max_tokens=256)
        self.retriever = retriever
        self.k = k

    def __call__(self, answer, state):
        q = state.get("question", "")
        ctx = ""
        if self.retriever is not None:
            ctx = self.retriever.retrieve(q, k=self.k)
        prompt = (f"Question:\n{q}\n\nRetrieved reference facts:\n{ctx or '(none)'}\n\n"
                  f"Candidate answer:\n{strip_think(answer)}\n\nReturn JSON only.")
        rec = self.client.chat(prompt, system=CRITIC_SYS)
        txt = rec.get("text", "")
        ok = bool(re.search(r'"ok"\s*:\s*true', txt, re.IGNORECASE))
        m = re.search(r'"issue"\s*:\s*"([^"]*)"', txt)
        issue = (m.group(1) if m else "").strip()
        if not ok and not issue:
            issue = "The answer may contain an unsupported or incomplete claim; revise using the reference facts."
        return {"pass": ok, "feedback": issue if not ok else "Critic: answer is supported.",
                "critic_calls": 1, "critic_latency": rec.get("latency_s") or 0.0}

