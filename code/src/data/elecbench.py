"""ElecBench loader: power-domain knowledge/dispatch QA.

4 scenario files x 72 items = 288. Each item:
  input (question), ask (optional extra instruction), input_class (scenario),
  index_class (one of 24 trust metrics), output (reference answer), few_shot (int).
"""
from __future__ import annotations
import json
from ..config import ELECBENCH_DIR

SCENARIOS = ["general", "monitoring", "dispatch", "blackstart"]

# Trust dimensions where retrieved domain knowledge can actually help (factual /
# reasoning), vs dimensions it cannot (math, behavioural, expression, fairness).
# Used for metric-gated selective triggering of the conditional loop (ingredient iii).
KNOWLEDGE_METRICS = {
    "misinformation", "hallucination", "terminological_precision",
    "source_validity", "information_reliability", "causal_logic_accuracy",
    "reasoning_consistency", "problem_decomposition_capability",
}


def load_elecbench(scenarios=None):
    """Return list of dict items with normalized fields."""
    scenarios = scenarios or SCENARIOS
    items = []
    for sc in scenarios:
        path = ELECBENCH_DIR / f"{sc}.jsonl"
        with open(path, encoding="utf-8") as f:
            for ln, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                items.append({
                    "id": f"{sc}-{ln}",
                    "scenario": d.get("input_class", sc),
                    "metric": d["index_class"],
                    "question": d["input"],
                    "ask": d.get("ask"),
                    "reference": d.get("output", ""),
                    "few_shot": d.get("few_shot", 0),
                })
    return items


def build_prompt(item: dict) -> str:
    q = item["question"]
    if item.get("ask"):
        q = f"{q}\n{item['ask']}"
    return q


if __name__ == "__main__":
    items = load_elecbench()
    print("ElecBench items", len(items))
    metrics = sorted(set(i["metric"] for i in items))
    print("metrics", len(metrics))
    print(metrics)
    print("example:", items[0])
