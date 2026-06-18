"""C0: general-capability control on HuggingFace sets (MCQ + binary)."""
from __future__ import annotations
import numpy as np

from ..data.hf import load_hf, HF_FILES
from ..models.client import LLMClient
from ..eval.extract import extract_mcq_letter, extract_yes_no
from ..eval.metrics import accuracy

MCQ_SYS = "Answer the multiple-choice question. Reply with ONLY the letter of the correct option."
BIN_SYS = "Answer the question. Reply with ONLY 'Yes' or 'No'."


def run_c0(model: str, task: str, n: int = 200, seed: int = 0):
    items = load_hf(task)
    rng = np.random.default_rng(seed)
    if n and len(items) > n:
        idx = rng.choice(len(items), n, replace=False)
        items = [items[i] for i in idx]
    client = LLMClient(model, temperature=0.0, max_tokens=512, reasoning_budget=False)
    gold, pred = [], []
    for it in items:
        if it["type"] == "mcq":
            prompt = it["prompt"] + "\n" + "\n".join(it["choices"])
            rec = client.chat(prompt, system=MCQ_SYS)
            labels = [c.split(".")[0] for c in it["choices"]]
            p = extract_mcq_letter(rec["text"], labels) or "?"
        else:
            rec = client.chat(it["prompt"], system=BIN_SYS)
            p = extract_yes_no(rec["text"]) or "?"
        gold.append(it["answer"]); pred.append(p)
    return {"model": model, "task": task, "n": len(items),
            "accuracy": accuracy(gold, pred)}


if __name__ == "__main__":
    print(run_c0("qwen2.5:1.5b", "sst2", n=20))
