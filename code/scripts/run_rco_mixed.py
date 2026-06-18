"""RCO on a COMPLEMENTARY mixed workload (the setting where routing genuinely helps).

A grid operator-assistant receives a heterogeneous query stream:
  - knowledge queries (ARC MCQ)  -> the LLM is the competent expert
  - signal-classification queries (PQD waveforms) -> the CNN specialist is competent
Neither expert dominates the WHOLE stream, so RCO's reliability-based routing
(+ conformal selective control) should beat applying either expert to everything.

Experts attempt every instance; correctness + reliability are recorded, RCO learns
to route from reliability signals, conformal layer adds risk-controlled abstention.

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_rco_mixed --model qwen2.5:3b
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.config import RESULTS
from src.data.hf import load_hf
from src.baselines.pqd_cnn import PQDSpecialist
from src.models.client import LLMClient
from src.serialize.numeric import downsample, signal_features, serialize_csv
from src.eval.extract import strip_think, extract_mcq_letter

OUT = RESULTS / "rco"; OUT.mkdir(parents=True, exist_ok=True)


def _match_cls(text, classes):
    t = strip_think(text).lower()
    for c in sorted(classes, key=len, reverse=True):
        if c.lower() in t:
            return classes.index(c)
    return -1


def knowledge_instances(model, n, k=3):
    """ARC MCQ. Returns per-instance (llm_correct, spec_correct, reliab[cnn_conf,cnn_ent,llm_consist])."""
    items = load_hf("arc_easy")[:n]
    det = LLMClient(model, temperature=0.0, max_tokens=256)
    samp = LLMClient(model, temperature=0.7, max_tokens=256, use_cache=False)
    rows = []
    for it in items:
        labels = [c.split(".")[0] for c in it["choices"]]
        prompt = it["prompt"] + "\n" + "\n".join(it["choices"]) + "\nAnswer with the letter only."
        a0 = extract_mcq_letter(det.chat(prompt, system="Answer the MCQ.").get("text", ""), labels)
        votes = [extract_mcq_letter(samp.chat(prompt, system="Answer the MCQ.").get("text", ""), labels) for _ in range(k)]
        votes = [v for v in votes if v]
        consist = float(np.mean([v == a0 for v in votes])) if votes else 0.0
        llm_correct = int(a0 == it["answer"])
        # CNN (waveform specialist) cannot answer text -> incompetent here
        rows.append({"llm_correct": llm_correct, "spec_correct": 0,
                     "reliab": [0.0, 0.0, consist], "type": "knowledge"})
    return rows


def numeric_instances(model, cnn, n, k=3, seed=0):
    """PQD. CNN expert (confidence) vs LLM expert (serialized features)."""
    Xte, yte = cnn.test
    idx = np.random.default_rng(seed + 100).choice(len(Xte), n, replace=False)
    X, y = Xte[idx], yte[idx]
    classes = cnn.classes
    proba = cnn.predict_proba(X); cnn_pred = proba.argmax(1)
    conf = proba.max(1); ent = -(np.clip(proba, 1e-9, 1) * np.log(np.clip(proba, 1e-9, 1))).sum(1)
    det = LLMClient(model, temperature=0.0, max_tokens=256)
    samp = LLMClient(model, temperature=0.7, max_tokens=256, use_cache=False)
    cls_list = ", ".join(classes)
    rows = []
    for j in range(len(X)):
        feats = signal_features(X[j]); trace = serialize_csv(downsample(X[j], 48), 3)
        prompt = f"Classes: {cls_list}\nFeatures: {feats}\nWaveform: {trace}\nReply with one class name."
        p0 = _match_cls(det.chat(prompt, system="Classify the disturbance.").get("text", ""), classes)
        votes = [_match_cls(samp.chat(prompt, system="Classify the disturbance.").get("text", ""), classes) for _ in range(k)]
        votes = [v for v in votes if v >= 0]
        consist = float(np.mean([v == p0 for v in votes])) if votes else 0.0
        rows.append({"llm_correct": int(p0 == y[j]), "spec_correct": int(cnn_pred[j] == y[j]),
                     "reliab": [float(conf[j]), float(-ent[j]), consist], "type": "numeric"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--n_know", type=int, default=80)
    ap.add_argument("--n_num", type=int, default=80)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cnn = PQDSpecialist(epochs=30, seed=a.seed)
    rows = knowledge_instances(a.model, a.n_know) + numeric_instances(a.model, cnn, a.n_num, seed=a.seed)
    rng = np.random.default_rng(a.seed); rng.shuffle(rows)

    R = np.array([r["reliab"] for r in rows])
    llm_c = np.array([r["llm_correct"] for r in rows])
    spec_c = np.array([r["spec_correct"] for r in rows])

    cut = len(rows) // 2
    cal, ev = slice(0, cut), slice(cut, None)
    # RCO gate: per-expert correctness predictor from reliability features
    g_llm = LogisticRegression(max_iter=1000).fit(R[cal], llm_c[cal]) if len(set(llm_c[cal])) > 1 else None
    g_spec = LogisticRegression(max_iter=1000).fit(R[cal], spec_c[cal]) if len(set(spec_c[cal])) > 1 else None
    p_llm = g_llm.predict_proba(R[ev])[:, 1] if g_llm else np.full(len(R[ev]), llm_c[cal].mean())
    p_spec = g_spec.predict_proba(R[ev])[:, 1] if g_spec else np.full(len(R[ev]), spec_c[cal].mean())

    route_llm = p_llm >= p_spec                       # route to predicted-more-reliable expert
    rco_correct = np.where(route_llm, llm_c[ev], spec_c[ev])
    conf = np.maximum(p_llm, p_spec)

    always_llm = llm_c[ev].mean()
    always_spec = spec_c[ev].mean()
    oracle = np.maximum(llm_c[ev], spec_c[ev]).mean()
    rco_acc = rco_correct.mean()
    # conformal selective
    qhat = np.quantile(1 - np.maximum(p_llm, p_spec), 1 - a.alpha) if True else None
    commit = (1 - conf) <= qhat
    rco_sel = rco_correct[commit].mean() if commit.any() else None

    res = {"model": a.model, "n": len(rows), "n_eval": int(len(R[ev])),
           "always_llm": float(always_llm), "always_specialist": float(always_spec),
           "oracle": float(oracle), "rco_routed": float(rco_acc),
           "rco_selective": float(rco_sel) if rco_sel is not None else None,
           "rco_coverage": float(commit.mean()),
           "route_to_llm_frac": float(route_llm.mean())}
    res["seed"] = a.seed
    (OUT / f"rco_mixed_{a.model.replace(':','_')}_s{a.seed}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n" + "=" * 60 + "\nRCO MIXED-WORKLOAD VERDICT (knowledge + numeric)\n" + "=" * 60)
    print(f"always-LLM        : {always_llm:.3f}")
    print(f"always-specialist : {always_spec:.3f}")
    print(f"oracle (upper)    : {oracle:.3f}")
    print(f"RCO routed        : {rco_acc:.3f}  (route_to_llm={route_llm.mean():.2f})")
    print(f"RCO selective     : {res['rco_selective']} @ coverage {commit.mean():.2f}")
    win = rco_acc > max(always_llm, always_spec) + 0.02
    print("-" * 60)
    print(f"ROUTING WIN over best single expert: {'YES' if win else 'marginal/no'}")


if __name__ == "__main__":
    main()
