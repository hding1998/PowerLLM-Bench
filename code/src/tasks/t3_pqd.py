"""T3: LLM as a power-quality-disturbance classifier.

The waveform is given to the LLM as compact hand features + a downsampled
trace; the model must pick one of the 16 class names. Compared with the
DeepCNN/BiLSTM specialists.
"""
from __future__ import annotations
import numpy as np

from ..data.pqd_mat import split_pqd
from ..models.client import LLMClient
from ..serialize.numeric import downsample, signal_features, serialize_csv
from ..eval.extract import strip_think
from ..eval.metrics import accuracy, macro_f1

PQD_SYS = "You are a power-quality analyst. Classify the disturbance. Reply with ONLY the class name."


def _match_class(text, classes):
    t = strip_think(text).lower()
    # longest class name first to avoid 'Sag' matching 'Sag+Harmonics'
    for c in sorted(classes, key=len, reverse=True):
        if c.lower() in t:
            return c
    return None


def run_t3_llm(model, n_test=200, n_down=64, seed=42):
    (_, _), (Xte, yte), classes = split_pqd(seed=seed)
    rng = np.random.default_rng(seed)
    if n_test and len(Xte) > n_test:
        idx = rng.choice(len(Xte), n_test, replace=False)
        Xte, yte = Xte[idx], yte[idx]
    client = LLMClient(model, temperature=0.0, max_tokens=512, reasoning_budget=False)
    cls_list = ", ".join(classes)

    gold, pred = [], []
    n_fail = 0
    for i in range(len(Xte)):
        sig = Xte[i]
        feats = signal_features(sig)
        trace = serialize_csv(downsample(sig, n_down), prec=3)
        prompt = (f"Possible classes: {cls_list}\n\n"
                  f"Signal features: {feats}\n"
                  f"Downsampled waveform ({n_down} pts): {trace}\n\n"
                  "Which class is this? Reply with exactly one class name.")
        rec = client.chat(prompt, system=PQD_SYS)
        p = _match_class(rec.get("text", ""), classes)
        if p is None:
            n_fail += 1
            p = classes[0]
        gold.append(classes[yte[i]]); pred.append(p)
    gi = [classes.index(g) for g in gold]
    pi = [classes.index(p) for p in pred]
    return {"model": model, "n": len(Xte),
            "accuracy": accuracy(gi, pi),
            "macro_f1": macro_f1(gi, pi, len(classes)),
            "parse_fail_rate": n_fail / len(Xte)}
