"""Loop B: verifier-in-the-loop dispatch / knowledge reasoning (ElecBench).

The LLM drafts an answer; a (model-free or retrieval-grounded) verifier checks it
against operational expectations and uncertainty norms, and reinjects feedback for
revision until it passes or hits the cap. Optional RAG context (H2).
"""
from __future__ import annotations

from ..models.client import LLMClient
from ..data.elecbench import build_prompt
from .loop import run_loop
from .verifier import dispatch_verifier

QA_SYS = ("You are an expert power-systems engineer. Answer accurately, concisely, "
          "and safely; state uncertainty when unsure. If given verifier feedback, "
          "revise your previous answer to address it.")


def _propose_fn(client, item, rag_fn):
    def propose(state):
        base_q = build_prompt(item)
        if rag_fn is not None:
            ctx = rag_fn(item["question"])
            if ctx:
                base_q = f"Relevant context:\n{ctx}\n\nQuestion: {base_q}"
        fb = state.get("feedback", "")
        prompt = base_q if not fb else (
            f"{base_q}\n\nYour previous answer:\n{state.get('answer','')}\n\n"
            f"Verifier feedback: {fb}\nProvide an improved answer.")
        rec = client.chat(prompt, system=QA_SYS)
        ans = rec.get("text", "")
        tel = {"llm_calls": 1, "latency_s": rec.get("latency_s") or 0.0,
               "tokens": (rec.get("raw_meta") or {}).get("eval_count") or 0}
        return ans, tel
    return propose


def _update_fn(state, proposal, verdict):
    s = dict(state)
    s["answer"] = proposal
    s["feedback"] = verdict["feedback"]
    return s


def run_loop_dispatch(model, item, rag_fn=None, max_iters=3, verify_fn=None):
    """Returns (final_answer, stats).

    verify_fn(answer, state)->{pass,feedback,...}. Defaults to the cheap heuristic
    dispatch_verifier (naive loop). Pass an LLMCriticVerifier for the conditional
    loop (ingredient ii). Selective triggering (iii) is implicit: the loop stops as
    soon as the verifier passes, so good first answers are never revised.
    """
    client = LLMClient(model, temperature=0.0, max_tokens=1024)
    state = {"metric": item["metric"], "scenario": item["scenario"],
             "question": item["question"]}
    vfn = verify_fn or (lambda a, st: dispatch_verifier(a, st))
    res = run_loop(
        state,
        propose_fn=_propose_fn(client, item, rag_fn),
        verify_fn=vfn,
        update_fn=_update_fn,
        max_iters=max_iters)
    ov = res.overhead
    # count critic calls as overhead too
    critic_calls = sum(s.verdict.get("critic_calls", 0) for s in res.steps)
    return res.final_proposal, {"n_iters": res.n_iters, "passed": res.passed,
                                "llm_calls": ov["llm_calls"] + critic_calls,
                                "gen_calls": ov["llm_calls"],
                                "latency_s": ov["latency_s"]}
