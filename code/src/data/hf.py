"""HuggingFace general-capability control sets, normalized to a common schema.

Each item -> {id, task, prompt, choices(list|None), answer(str), type}
type in {"mcq","binary"}.  answer is the gold letter (mcq) or "Yes"/"No" / label name.
"""
from __future__ import annotations
import json
from ..config import HF_DIR

HF_FILES = ["arc_easy", "openbookqa", "boolq", "cola", "rte", "sst2"]
EXPECTED_COUNTS = {"arc_easy": 2376, "openbookqa": 500, "boolq": 3270,
                   "cola": 1043, "rte": 277, "sst2": 872}


def _read(name):
    with open(HF_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_hf(name: str, limit: int | None = None):
    raw = _read(name)
    out = []
    for i, d in enumerate(raw):
        if name in ("arc_easy", "openbookqa"):
            q = d.get("question") or d.get("question_stem")
            texts, labs = d["choices"]["text"], d["choices"]["label"]
            choices = [f"{lab}. {t}" for lab, t in zip(labs, texts)]
            out.append({"id": f"{name}-{i}", "task": name, "prompt": q,
                        "choices": choices, "answer": d["answerKey"], "type": "mcq"})
        elif name == "boolq":
            out.append({"id": f"{name}-{i}", "task": name,
                        "prompt": f"Passage: {d['passage']}\nQuestion: {d['question']}",
                        "choices": ["Yes", "No"],
                        "answer": "Yes" if d["label"] == 1 else "No", "type": "binary"})
        elif name == "cola":
            out.append({"id": f"{name}-{i}", "task": name,
                        "prompt": f"Is this sentence grammatically acceptable?\n\"{d['sentence']}\"",
                        "choices": ["Yes", "No"],
                        "answer": "Yes" if d["label"] == 1 else "No", "type": "binary"})
        elif name == "sst2":
            out.append({"id": f"{name}-{i}", "task": name,
                        "prompt": f"Is the sentiment of this sentence positive?\n\"{d['sentence']}\"",
                        "choices": ["Yes", "No"],
                        "answer": "Yes" if d["label"] == 1 else "No", "type": "binary"})
        elif name == "rte":
            # GLUE RTE: label 0 = entailment, 1 = not_entailment
            out.append({"id": f"{name}-{i}", "task": name,
                        "prompt": (f"Premise: {d['premise']}\nHypothesis: {d['hypothesis']}\n"
                                   "Does the premise entail the hypothesis?"),
                        "choices": ["Yes", "No"],
                        "answer": "Yes" if d["label"] == 0 else "No", "type": "binary"})
        if limit and len(out) >= limit:
            break
    return out


if __name__ == "__main__":
    for name in HF_FILES:
        items = load_hf(name)
        exp = EXPECTED_COUNTS[name]
        ok = "OK" if len(items) == exp else f"MISMATCH(exp {exp})"
        print(f"{name}: {len(items)} {ok}  e.g. answer={items[0]['answer']}")
