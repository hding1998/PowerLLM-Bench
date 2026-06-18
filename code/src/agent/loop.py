"""Generic agentic loop driver (loop engineering core).

A loop = repeat[ propose -> verify -> decide-continue ] until pass or cap.
Records the metrics that 2026 ATSF work expects: per-iteration improvement,
agentic overhead (LLM calls / tokens / latency), iteration count, and whether
the loop exited because the verifier passed (vs hit the cap = premature/forced).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class LoopStep:
    iter: int
    proposal: Any
    verdict: dict
    metric: float | None          # task quality of this step's proposal (lower or higher per task)
    llm_calls: int = 0
    llm_latency_s: float = 0.0
    llm_tokens: int = 0


@dataclass
class LoopResult:
    final_proposal: Any
    steps: list[LoopStep] = field(default_factory=list)
    passed: bool = False

    @property
    def n_iters(self):
        return len(self.steps)

    @property
    def overhead(self):
        return {
            "llm_calls": sum(s.llm_calls for s in self.steps),
            "latency_s": round(sum(s.llm_latency_s for s in self.steps), 3),
            "tokens": sum(s.llm_tokens for s in self.steps),
        }

    @property
    def metric_trace(self):
        return [s.metric for s in self.steps]


def run_loop(state: dict,
             propose_fn: Callable[[dict], tuple[Any, dict]],
             verify_fn: Callable[[Any, dict], dict],
             update_fn: Callable[[dict, Any, dict], dict],
             max_iters: int = 3,
             metric_fn: Callable[[Any, dict], float] | None = None,
             stop_on_pass: bool = True) -> LoopResult:
    """
    propose_fn(state) -> (proposal, telemetry{llm_calls,latency_s,tokens})
    verify_fn(proposal, state) -> verdict{pass: bool, feedback: str, ...}
    update_fn(state, proposal, verdict) -> new_state (injects feedback for next turn)
    metric_fn(proposal, state) -> float  (optional, for convergence curves)
    """
    res = LoopResult(final_proposal=None)
    for it in range(max_iters):
        proposal, tel = propose_fn(state)
        verdict = verify_fn(proposal, state)
        m = metric_fn(proposal, state) if metric_fn else None
        res.steps.append(LoopStep(
            iter=it, proposal=proposal, verdict=verdict, metric=m,
            llm_calls=tel.get("llm_calls", 1),
            llm_latency_s=tel.get("latency_s", 0.0),
            llm_tokens=tel.get("tokens", 0)))
        res.final_proposal = proposal
        if verdict.get("pass") and stop_on_pass:
            res.passed = True
            break
        state = update_fn(state, proposal, verdict)
    return res
