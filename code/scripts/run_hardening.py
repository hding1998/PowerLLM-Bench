"""Hardening round (reviewer-proofing). Each --part writes results/hardening/<part>.json.
Parts: horizons | cloudfull | confusion | promptaxis | rcoablation | ettall

Run a part:  PYTHONIOENCODING=utf-8 python -m scripts.run_hardening --part horizons
"""
from __future__ import annotations
import argparse
import json
import numpy as np

from src.config import RESULTS
from src.data.ett import make_windows
from src.data.uci import make_windows_uci
from src.baselines.forecast import run_forecast_baselines, season_period
from src.tasks.t2_forecast import run_t2_llm

OUT = RESULTS / "hardening"; OUT.mkdir(parents=True, exist_ok=True)


def _mk(ds):
    if ds == "UCI":
        return lambda s, p, sp: make_windows_uci(s, p, sp)
    return lambda s, p, sp: make_windows(ds, s, p, sp, target_only=True)


# 1) multi-horizon T2: specialists at all H; LLM at short/medium H (long-horizon LLM
#    mostly degenerates -> itself a finding, but bounded for cost)
def part_horizons():
    R = {}
    for ds, hs, llm_hs in [("ETTh1", [96, 192, 336, 720], [24, 96]),
                           ("UCI", [24, 96, 168], [24, 96])]:
        mk = _mk(ds); R[ds] = {"specialist": {}, "llm": {}}
        for H in hs:
            fc = run_forecast_baselines(mk, 96, H, period=season_period(ds), epochs=15, max_test=80)
            R[ds]["specialist"][str(H)] = {k: v["mse"] for k, v in fc.items()}
        for m in ["qwen2.5:3b", "qwen2.5:14b"]:
            R[ds]["llm"][m] = {}
            for H in llm_hs:
                r = run_t2_llm(m, mk, 96, H, mode="csv", max_windows=60)
                R[ds]["llm"][m][str(H)] = {"mse": r["mse"], "parse_fail": r["parse_fail_rate"]}
        print(f"{ds} horizons done", flush=True)
    (OUT / "horizons.json").write_text(json.dumps(R, indent=2), encoding="utf-8")


# 2) cloud frontier high-end on the full task suite (extends scaling curve cleanly)
def part_cloudfull():
    from src.tasks.t3_pqd import run_t3_llm
    from src.tasks.c0_general import run_c0
    R = {}
    for m in ["deepseek", "minimax"]:
        rec = {"T2": {}}
        for ds in ["ETTh1", "UCI"]:
            r = run_t2_llm(m, _mk(ds), 96, 24, mode="csv", max_windows=80)
            rec["T2"][ds] = {"mse": r["mse"], "parse_fail": r["parse_fail_rate"]}
        t3 = run_t3_llm(m, n_test=120); rec["T3"] = {"accuracy": t3["accuracy"], "macro_f1": t3["macro_f1"]}
        rec["C0"] = {t: run_c0(m, t, n=100)["accuracy"] for t in ["arc_easy", "boolq", "sst2"]}
        rec["C0_mean"] = float(np.mean(list(rec["C0"].values())))
        R[m] = rec; print(f"cloud {m} full done: T3={rec['T3']['accuracy']:.3f}", flush=True)
    (OUT / "cloudfull.json").write_text(json.dumps(R, indent=2), encoding="utf-8")


# 3) PQD confusion matrices (specialist + best LLM) -> 'systematic wall' figure
def part_confusion():
    from src.baselines.pqd_cnn import PQDSpecialist
    from src.tasks.t3_pqd import run_t3_llm
    from src.serialize.numeric import downsample, signal_features, serialize_csv
    from src.models.client import LLMClient
    from src.eval.extract import strip_think
    cnn = PQDSpecialist(epochs=30); Xte, yte = cnn.test; classes = cnn.classes
    nC = len(classes)
    cm_cnn = np.zeros((nC, nC), int)
    for t, p in zip(yte, cnn.predict(Xte)):
        cm_cnn[t, p] += 1
    # LLM confusion on a subset
    rng = np.random.default_rng(0); idx = rng.choice(len(Xte), 200, replace=False)
    client = LLMClient("qwen2.5:14b", temperature=0.0, max_tokens=512)
    cls_list = ", ".join(classes); cm_llm = np.zeros((nC, nC), int)
    for j in idx:
        feats = signal_features(Xte[j]); trace = serialize_csv(downsample(Xte[j], 64), 3)
        txt = strip_think(client.chat(f"Classes: {cls_list}\nFeatures: {feats}\nWaveform: {trace}\nReply one class name.",
                                      system="Classify the PQD.").get("text", "")).lower()
        p = next((i for i, c in enumerate(sorted(classes, key=len, reverse=True))
                  if c.lower() in txt), -1)
        pi = classes.index(sorted(classes, key=len, reverse=True)[p]) if p >= 0 else 0
        cm_llm[yte[j], pi] += 1
    R = {"classes": classes, "cnn_confusion": cm_cnn.tolist(), "llm_confusion": cm_llm.tolist()}
    (OUT / "confusion.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("confusion done", flush=True)


# 4) prompt-regime axis on T1 (zero/few/CoT)
def part_promptaxis():
    from src.tasks.t1_qa import run_t1, aggregate_t1
    R = {}
    for m in ["qwen2.5:3b", "qwen2.5:14b", "deepseek"]:
        R[m] = {}
        for name, kw in [("zero", {}), ("cot", {"cot": True})]:
            rows = run_t1(m, per_metric=4, **kw)
            R[m][name] = aggregate_t1(rows)["t1_overall"]
        print(f"prompt axis {m}: {R[m]}", flush=True)
    (OUT / "promptaxis.json").write_text(json.dumps(R, indent=2), encoding="utf-8")


# 5) RCO reliability-feature ablation + multi-alpha (method robustness)
def part_rcoablation():
    import subprocess, sys
    # reuse run_rco_mixed for base; ablation via a focused reimplementation
    from src.baselines.pqd_cnn import PQDSpecialist
    from sklearn.linear_model import LogisticRegression
    import scripts.run_rco_mixed as rm
    model = "qwen2.5:3b"
    cnn = PQDSpecialist(epochs=30, seed=0)
    rows = rm.knowledge_instances(model, 80) + rm.numeric_instances(model, cnn, 80, seed=0)
    rng = np.random.default_rng(0); rng.shuffle(rows)
    Rf = np.array([r["reliab"] for r in rows]); llm_c = np.array([r["llm_correct"] for r in rows])
    spec_c = np.array([r["spec_correct"] for r in rows])
    cut = len(rows) // 2; cal = slice(0, cut); ev = slice(cut, None)

    def route(feat_idx):
        Xc = Rf[:, feat_idx]
        g1 = LogisticRegression(max_iter=1000).fit(Xc[cal], llm_c[cal]) if len(set(llm_c[cal])) > 1 else None
        g2 = LogisticRegression(max_iter=1000).fit(Xc[cal], spec_c[cal]) if len(set(spec_c[cal])) > 1 else None
        p1 = g1.predict_proba(Xc[ev])[:, 1] if g1 else np.full(cut, llm_c[cal].mean())
        p2 = g2.predict_proba(Xc[ev])[:, 1] if g2 else np.full(cut, spec_c[cal].mean())
        rl = p1 >= p2
        correct = np.where(rl, llm_c[ev], spec_c[ev]).astype(float)
        return float(correct.mean()), correct, np.maximum(p1, p2)
    full, correct_full, conf = route([0, 1, 2])
    no_cnn, _, _ = route([2])             # drop cnn conf+entropy -> only self-consistency
    no_sc, _, _ = route([0, 1])           # drop self-consistency -> only cnn reliability
    R = {"routed_full": full, "routed_no_cnnconf": no_cnn, "routed_no_selfconsist": no_sc,
         "always_llm": float(llm_c[ev].mean()), "always_spec": float(spec_c[ev].mean()),
         "selective": {}}
    order = np.argsort(-conf)
    for a in [0.05, 0.1, 0.2]:
        q = np.quantile(1 - conf, 1 - a); cm = (1 - conf) <= q
        R["selective"][str(a)] = {"acc": float(correct_full[cm].mean()) if cm.any() else None,
                                  "coverage": float(cm.mean())}
    (OUT / "rcoablation.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("rco ablation:", json.dumps(R), flush=True)


# 6) all ETT variants (specialists + one LLM) at H=24 (dataset breadth)
def part_ettall():
    R = {}
    for ds in ["ETTh2", "ETTm1", "ETTm2"]:
        mk = _mk(ds)
        fc = run_forecast_baselines(mk, 96, 24, period=season_period(ds), epochs=15, max_test=80)
        llm = run_t2_llm("qwen2.5:3b", mk, 96, 24, mode="csv", max_windows=60)
        R[ds] = {"specialist": {k: v["mse"] for k, v in fc.items()}, "llm_qwen2.5_3b": llm["mse"]}
        print(f"{ds} done", flush=True)
    (OUT / "ettall.json").write_text(json.dumps(R, indent=2), encoding="utf-8")


PARTS = {"horizons": part_horizons, "cloudfull": part_cloudfull, "confusion": part_confusion,
         "promptaxis": part_promptaxis, "rcoablation": part_rcoablation, "ettall": part_ettall}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=list(PARTS))
    PARTS[ap.parse_args().part]()


if __name__ == "__main__":
    main()
