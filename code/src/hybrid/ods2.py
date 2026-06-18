"""ODS-2: Power-Quality Event Response (the clean, dramatic hybrid demonstration).

Given a waveform, a system must output a DECISION PACKAGE:
  - class    : disturbance type (objective ground truth = PQD label)
  - text     : severity + likely cause + recommended mitigation

Modality gap is huge and unambiguous (DeepCNN ~74% vs LLM ~7%), so the 2D
capability frontier is stark:
  specialist : DeepCNN class (accurate), but no mitigation/cause reasoning
  llm_only   : classifies from features (poor) -> mitigation grounded in wrong class
  hybrid     : DeepCNN class + RAG -> correct class + grounded mitigation reasoning

Metrics: class accuracy (objective), mitigation quality (judge 0-10),
faithfulness (does hybrid keep the CNN's class).
"""
from __future__ import annotations
import numpy as np

from ..models.client import LLMClient
from ..serialize.numeric import downsample, signal_features, serialize_csv
from ..eval.extract import strip_think
from ..eval.metrics import accuracy

SYS = ("You are a power-quality engineer. Given a disturbance, give a concise "
       "response: severity, likely cause, and a concrete mitigation. Start your "
       "reply with 'CLASS: <name>'.")


def _match_class(text, classes):
    t = strip_think(text).lower()
    for c in sorted(classes, key=len, reverse=True):
        if c.lower() in t:
            return c
    return None


def sys_specialist_pqd(cnn, X, classes):
    """Accurate class, canned text (no mitigation/cause reasoning)."""
    pred = cnn.predict(X)
    return [{"class": classes[p], "class_idx": int(p),
             "text": f"CLASS: {classes[p]}. Detected by classifier."} for p in pred]


def sys_llm_only_pqd(model, X, classes, n_down=64):
    client = LLMClient(model, temperature=0.0, max_tokens=512)
    cls_list = ", ".join(classes)
    out = []
    for i in range(len(X)):
        feats = signal_features(X[i]); trace = serialize_csv(downsample(X[i], n_down), 3)
        prompt = (f"Possible classes: {cls_list}\n"
                  f"Signal features: {feats}\nDownsampled waveform: {trace}\n"
                  "Identify the disturbance and give severity, cause, and mitigation.")
        t = strip_think(client.chat(prompt, system=SYS).get("text", ""))
        c = _match_class(t, classes) or classes[0]
        out.append({"class": c, "class_idx": classes.index(c), "text": t})
    return out


def sys_hybrid_pqd(model, cnn, X, classes, rag_fn=None):
    """LLM consumes the CNN's class (+RAG) and writes the grounded response."""
    client = LLMClient(model, temperature=0.0, max_tokens=512)
    pred = cnn.predict(X)
    out = []
    for i in range(len(X)):
        cls = classes[pred[i]]
        ctx = rag_fn(f"{cls} power quality disturbance cause mitigation") if rag_fn else ""
        prompt = (f"A validated classifier identified the disturbance as: {cls}.\n"
                  + (f"Reference knowledge:\n{ctx}\n" if ctx else "")
                  + "Give severity, likely cause, and a concrete mitigation for this disturbance.")
        t = strip_think(client.chat(prompt, system=SYS).get("text", ""))
        # the hybrid's class is the tool's class; faithfulness = LLM didn't contradict it
        stated = _match_class(t, classes)
        out.append({"class": cls, "class_idx": int(pred[i]), "text": t,
                    "tool_class": cls, "stated_class": stated})
    return out


def score_pqd(decisions, y_true_idx):
    pi = [d["class_idx"] for d in decisions]
    res = {"class_acc": accuracy(y_true_idx, pi)}
    if all("tool_class" in d for d in decisions):
        # faithfulness: hybrid's stated class (if any) matches the tool class
        ok = [1 for d in decisions if d.get("stated_class") in (None, d["tool_class"])]
        res["faithfulness"] = float(len(ok) / len(decisions))
    return res


DQ_SYS = ("You rate a power-quality incident response (0-10): reward correct, "
          "specific, actionable mitigation and cause that match the TRUE disturbance "
          "class; penalize generic, wrong, or empty advice. Output ONLY JSON: "
          "{\"score\": <int 0-10>}.")


def mitigation_quality(decisions, y_true_idx, classes, judge_model="deepseek", sample=None):
    import re
    client = LLMClient(judge_model, temperature=0.0, max_tokens=64)
    idx = range(len(decisions)) if sample is None else sample
    scores = []
    for i in idx:
        true_cls = classes[y_true_idx[i]]
        prompt = (f"True disturbance class: {true_cls}\n"
                  f"Candidate response:\n{decisions[i]['text']}\n\nRate 0-10. JSON only.")
        txt = client.chat(prompt, system=DQ_SYS).get("text", "")
        m = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', txt) or re.search(r"\b(\d+(?:\.\d+)?)\b", txt)
        if m:
            scores.append(max(0.0, min(10.0, float(m.group(1)))))
    return float(np.mean(scores)) if scores else None
