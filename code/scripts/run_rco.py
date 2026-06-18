"""RCO validation on ODS-2 (PQD): does Reliability-Calibrated Orchestration beat
specialist-only, LLM-only, and naive-hybrid, and provide risk-controlled selective
decisions no single component offers?

Experts:
  specialist = DeepCNN (pred + softmax reliability: confidence, neg-entropy)
  llm        = LLM classifier (pred + self-consistency reliability over k samples)

Split test into calibration (fit gate + conformal) and eval (report). Compare:
  specialist-only | llm-only | oracle(best-per-instance, upper bound) |
  naive-hybrid(always specialist) | RCO(full) | RCO(selective risk-controlled).

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_rco --model qwen2.5:3b
"""
from __future__ import annotations
import argparse
import json
import numpy as np

from src.config import RESULTS
from src.baselines.pqd_cnn import PQDSpecialist
from src.models.client import LLMClient
from src.serialize.numeric import downsample, signal_features, serialize_csv
from src.eval.extract import strip_think
from src.eval.metrics import accuracy
from src.hybrid import rco

OUT = RESULTS / "rco"; OUT.mkdir(parents=True, exist_ok=True)


def _match(text, classes):
    t = strip_think(text).lower()
    for c in sorted(classes, key=len, reverse=True):
        if c.lower() in t:
            return classes.index(c)
    return -1


def llm_classifier(model, X, classes, k=3):
    """Returns (pred_idx, self_consistency) per item. k samples at temp>0 (no cache)."""
    cls_list = ", ".join(classes)
    det = LLMClient(model, temperature=0.0, max_tokens=256)
    samp = LLMClient(model, temperature=0.7, max_tokens=256, use_cache=False)
    preds, consist = [], []
    for i in range(len(X)):
        feats = signal_features(X[i]); trace = serialize_csv(downsample(X[i], 48), 3)
        prompt = (f"Possible classes: {cls_list}\nFeatures: {feats}\nWaveform: {trace}\n"
                  "Reply with ONLY the class name.")
        p0 = _match(det.chat(prompt, system="You are a power-quality classifier.").get("text", ""), classes)
        votes = [_match(samp.chat(prompt, system="You are a power-quality classifier.").get("text", ""), classes)
                 for _ in range(k)]
        votes = [v for v in votes if v >= 0]
        # self-consistency = fraction of samples agreeing with the deterministic pred
        c = float(np.mean([v == p0 for v in votes])) if votes else 0.0
        preds.append(p0 if p0 >= 0 else 0); consist.append(c)
    return np.array(preds), np.array(consist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.1)
    a = ap.parse_args()

    cnn = PQDSpecialist(epochs=a.epochs)
    Xte, yte = cnn.test
    classes = cnn.classes
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Xte), min(a.n, len(Xte)), replace=False)
    X, y = Xte[idx], yte[idx]

    # expert predictions + reliability
    cnn_proba = cnn.predict_proba(X)
    cnn_pred = cnn_proba.argmax(1)
    cnn_reliab = rco.confidence_entropy(cnn_proba)
    print("CNN acc:", round(accuracy(y, cnn_pred), 3), flush=True)
    llm_pred, llm_consist = llm_classifier(a.model, X, classes)
    print("LLM acc:", round(accuracy(y, llm_pred), 3),
          "mean self-consistency:", round(float(llm_consist.mean()), 2), flush=True)

    expert_preds = np.stack([cnn_pred, llm_pred], axis=1)
    expert_reliab = [cnn_reliab, np.stack([llm_consist, np.ones_like(llm_consist)], axis=1)]

    # split into calibration / eval
    cut = len(X) // 2
    cal, ev = np.arange(cut), np.arange(cut, len(X))
    model = rco.RCO()
    model.fit(expert_preds[cal], [r[cal] for r in expert_reliab], y[cal], alpha=a.alpha)
    pr = model.predict(expert_preds[ev], [r[ev] for r in expert_reliab])

    yev = y[ev]
    spec_acc = accuracy(yev, cnn_pred[ev])
    llm_acc = accuracy(yev, llm_pred[ev])
    oracle = float(np.mean([(yev[i] in (cnn_pred[ev][i], llm_pred[ev][i])) for i in range(len(yev))]))
    naive = spec_acc                       # naive-hybrid = always specialist label
    rco_full = accuracy(yev, pr["label"])
    # selective: accuracy on committed subset + coverage
    cm = pr["commit"]
    rco_cov = float(cm.mean())
    rco_sel_acc = float(np.mean(yev[cm] == pr["label"][cm])) if cm.any() else None
    route_to_llm = float(np.mean(pr["route"] == 1))
    curve = rco.selective_curve(yev, pr["label"], pr["confidence"])

    R = {"model": a.model, "n": len(X), "n_eval": len(ev), "alpha": a.alpha,
         "specialist_acc": spec_acc, "llm_acc": llm_acc, "oracle_acc": oracle,
         "naive_hybrid_acc": naive, "rco_full_acc": rco_full,
         "rco_selective_acc": rco_sel_acc, "rco_coverage": rco_cov,
         "route_to_llm_frac": route_to_llm, "selective_curve": curve}
    (OUT / f"rco_{a.model.replace(':','_')}.json").write_text(json.dumps(R, indent=2), encoding="utf-8")

    print("\n" + "=" * 60 + "\nRCO VERDICT (ODS-2 PQD)\n" + "=" * 60)
    print(f"specialist-only : {spec_acc:.3f}")
    print(f"llm-only        : {llm_acc:.3f}")
    print(f"naive-hybrid    : {naive:.3f}  (always specialist label)")
    print(f"oracle (upper)  : {oracle:.3f}")
    print(f"RCO full-cov    : {rco_full:.3f}  (route_to_llm={route_to_llm:.2f})")
    print(f"RCO selective   : {rco_sel_acc} @ coverage {rco_cov:.2f}  (target risk {a.alpha})")
    print("selective curve (coverage, acc):",
          [(round(c['coverage'], 2), round(c['accuracy'], 2)) for c in curve[::4]])


if __name__ == "__main__":
    main()
