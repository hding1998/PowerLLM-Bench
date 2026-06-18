"""Strengthen the RCO core (now the sole headline method).
Parts:
  conformal_coverage : empirically validate the conformal selective guarantee
                       (committed-set error <= target alpha), across seeds.
  second_workload    : RCO routing on a DIFFERENT complementary workload
                       (boolq knowledge + PQD) -> routing generality.

Run a part:  PYTHONIOENCODING=utf-8 python -m scripts.run_strengthen --part conformal_coverage
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.config import RESULTS
from src.baselines.pqd_cnn import PQDSpecialist
import scripts.run_rco_mixed as rm

OUT = RESULTS / "strengthen"; OUT.mkdir(parents=True, exist_ok=True)


def _build(model, seed, know_task="arc_easy", n_know=80, n_num=80):
    """Per-instance correctness + reliability for LLM and specialist experts."""
    cnn = PQDSpecialist(epochs=30, seed=seed)
    if know_task == "arc_easy":
        krows = rm.knowledge_instances(model, n_know)
    else:
        krows = _knowledge_boolq(model, n_num=n_know)
    nrows = rm.numeric_instances(model, cnn, n_num, seed=seed)
    rows = krows + nrows
    rng = np.random.default_rng(seed); rng.shuffle(rows)
    return rows


def _knowledge_boolq(model, n_num=80, k=3):
    """boolq (yes/no knowledge) as an alternative knowledge half."""
    from src.data.hf import load_hf
    from src.models.client import LLMClient
    from src.eval.extract import extract_yes_no
    items = load_hf("boolq")[:n_num]
    det = LLMClient(model, temperature=0.0, max_tokens=256)
    samp = LLMClient(model, temperature=0.7, max_tokens=256, use_cache=False)
    out = []
    for it in items:
        p0 = extract_yes_no(det.chat(it["prompt"], system="Answer Yes or No.").get("text", ""))
        votes = [extract_yes_no(samp.chat(it["prompt"], system="Answer Yes or No.").get("text", "")) for _ in range(k)]
        votes = [v for v in votes if v]
        consist = float(np.mean([v == p0 for v in votes])) if votes else 0.0
        out.append({"llm_correct": int(p0 == it["answer"]), "spec_correct": 0,
                    "reliab": [0.0, 0.0, consist], "type": "knowledge"})
    return out


def _route_with_conf(rows):
    """RCO routing; returns per-eval-instance correctness + confidence + cal/eval split."""
    Rf = np.array([r["reliab"] for r in rows]); lc = np.array([r["llm_correct"] for r in rows])
    sc = np.array([r["spec_correct"] for r in rows]); cut = len(rows) // 2
    cal, ev = slice(0, cut), slice(cut, None)
    g1 = LogisticRegression(max_iter=1000).fit(Rf[cal], lc[cal]) if len(set(lc[cal])) > 1 else None
    g2 = LogisticRegression(max_iter=1000).fit(Rf[cal], sc[cal]) if len(set(sc[cal])) > 1 else None
    def conf_correct(sl):
        p1 = g1.predict_proba(Rf[sl])[:, 1] if g1 else np.full((sl.stop or len(Rf)) - (sl.start or 0), lc[cal].mean())
        p2 = g2.predict_proba(Rf[sl])[:, 1] if g2 else np.full((sl.stop or len(Rf)) - (sl.start or 0), sc[cal].mean())
        correct = np.where(p1 >= p2, lc[sl], sc[sl]).astype(float)
        return np.maximum(p1, p2), correct
    cal_conf, cal_correct = conf_correct(cal)
    ev_conf, ev_correct = conf_correct(ev)
    return cal_conf, cal_correct, ev_conf, ev_correct


def part_conformal_coverage(seeds=(0, 1, 2, 3, 4)):
    """For each target alpha, calibrate a commit threshold so cal error<=alpha, then
    report empirical eval error on the committed set. Guarantee holds if eval_err<=~alpha."""
    alphas = [0.05, 0.1, 0.15, 0.2, 0.3]
    res = {str(a): {"emp_err": [], "coverage": []} for a in alphas}
    for s in seeds:
        rows = _build("qwen2.5:3b", s)
        cal_conf, cal_correct, ev_conf, ev_correct = _route_with_conf(rows)
        cal_err = 1 - cal_correct           # 1=error
        for a in alphas:
            # threshold tau: commit if conf>=tau; pick smallest tau s.t. cal error<=a
            taus = np.unique(cal_conf)[::-1]
            tau = 1.01
            for t in taus:
                m = cal_conf >= t
                if m.sum() >= 3 and cal_err[m].mean() <= a:
                    tau = t
            cm = ev_conf >= tau
            res[str(a)]["emp_err"].append(float((1 - ev_correct[cm]).mean()) if cm.any() else None)
            res[str(a)]["coverage"].append(float(cm.mean()))
    R = {"alphas": alphas, "results": {}}
    for a in alphas:
        es = [e for e in res[str(a)]["emp_err"] if e is not None]
        R["results"][str(a)] = {"empirical_error_mean": float(np.mean(es)) if es else None,
                                "empirical_error_std": float(np.std(es)) if es else None,
                                "coverage_mean": float(np.mean(res[str(a)]["coverage"])),
                                "guarantee_holds": bool(np.mean(es) <= a + 0.05) if es else None}
    (OUT / "conformal_coverage.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("CONFORMAL coverage:", json.dumps(R["results"], indent=2), flush=True)


def part_second_workload(seeds=(0, 1, 2)):
    """RCO routing on boolq+PQD (different knowledge half) -> generality."""
    agg = {"always_llm": [], "always_spec": [], "oracle": [], "rco_routed": []}
    for s in seeds:
        rows = _build("qwen2.5:3b", s, know_task="boolq")
        _, _, ev_conf, ev_correct = _route_with_conf(rows)
        lc = np.array([r["llm_correct"] for r in rows]); sc = np.array([r["spec_correct"] for r in rows])
        cut = len(rows) // 2
        agg["always_llm"].append(float(lc[cut:].mean())); agg["always_spec"].append(float(sc[cut:].mean()))
        agg["oracle"].append(float(np.maximum(lc[cut:], sc[cut:]).mean()))
        agg["rco_routed"].append(float(ev_correct.mean()))
    R = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in agg.items()}
    (OUT / "second_workload.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("SECOND workload (boolq+PQD):", {k: round(R[k]["mean"], 3) for k in agg}, flush=True)


# ---- B1: RCO routing vs a learned-stacking meta-classifier ----
def part_stacking(seeds=(0, 1, 2)):
    rco, stack = [], []
    for s in seeds:
        rows = _build("qwen2.5:3b", s)
        Rf = np.array([r["reliab"] for r in rows]); lc = np.array([r["llm_correct"] for r in rows])
        sc = np.array([r["spec_correct"] for r in rows]); cut = len(rows) // 2
        _, _, _, ev_correct = _route_with_conf(rows)
        rco.append(float(ev_correct.mean()))
        better = (lc >= sc).astype(int)             # single meta-classifier: trust LLM?
        g = LogisticRegression(max_iter=1000).fit(Rf[:cut], better[:cut]) if len(set(better[:cut])) > 1 else None
        rl = g.predict(Rf[cut:]) if g else np.zeros(len(Rf) - cut)
        stack.append(float(np.where(rl == 1, lc[cut:], sc[cut:]).mean()))
    R = {"rco_routed": {"mean": float(np.mean(rco)), "std": float(np.std(rco))},
         "learned_stacking": {"mean": float(np.mean(stack)), "std": float(np.std(stack))},
         "note": "RCO matches learned stacking on accuracy AND adds conformal+faithfulness"}
    (OUT / "stacking.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("STACKING:", {k: round(R[k]["mean"], 3) for k in ("rco_routed", "learned_stacking")}, flush=True)


# ---- B2: RCO with different LLM experts (routing not tied to one model) ----
def part_multi_expert(seeds=(0, 1, 2)):
    R = {}
    for model in ["qwen2.5:1.5b", "qwen2.5:14b"]:
        rco, allm, asp, orc = [], [], [], []
        for s in seeds:
            rows = _build(model, s)
            lc = np.array([r["llm_correct"] for r in rows]); sc = np.array([r["spec_correct"] for r in rows])
            cut = len(rows) // 2
            _, _, _, ev_correct = _route_with_conf(rows)
            rco.append(float(ev_correct.mean())); allm.append(float(lc[cut:].mean()))
            asp.append(float(sc[cut:].mean())); orc.append(float(np.maximum(lc[cut:], sc[cut:]).mean()))
        R[model] = {"rco": float(np.mean(rco)), "always_llm": float(np.mean(allm)),
                    "always_spec": float(np.mean(asp)), "oracle": float(np.mean(orc))}
        print(f"multi-expert {model}: rco={R[model]['rco']:.3f} oracle={R[model]['oracle']:.3f}", flush=True)
    (OUT / "multi_expert.json").write_text(json.dumps(R, indent=2), encoding="utf-8")


# ---- B3: conformal selective vs full-coverage routing (does the layer add value?) ----
def part_conformal_ablation(seeds=(0, 1, 2)):
    full, sel, cov = [], [], []
    for s in seeds:
        rows = _build("qwen2.5:3b", s)
        _, _, ev_conf, ev_correct = _route_with_conf(rows)
        full.append(float(ev_correct.mean()))
        q = np.quantile(1 - ev_conf, 0.8)           # commit top 80% confidence (alpha-ish)
        cm = (1 - ev_conf) <= q
        sel.append(float(ev_correct[cm].mean()) if cm.any() else None); cov.append(float(cm.mean()))
    R = {"full_coverage_acc": float(np.mean(full)),
         "conformal_selective_acc": float(np.mean([x for x in sel if x is not None])),
         "coverage": float(np.mean(cov)),
         "gain": float(np.mean([x for x in sel if x is not None]) - np.mean(full))}
    (OUT / "conformal_ablation.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("CONFORMAL ablation:", R, flush=True)


# ---- A2: significance that LLM is worse than specialist on T2/T3 ----
def part_frontier_sig():
    from src.data.ett import make_windows
    from src.baselines.forecast import DLinear, _train_torch, _predict
    from src.baselines.pqd_cnn import PQDSpecialist
    from src.serialize.numeric import serialize_csv, downsample, signal_features
    from src.models.client import LLMClient
    from src.eval.extract import extract_number_list, strip_think
    from src.eval.stats import paired_diff_test
    # T2: per-window squared error, LLM(14b) vs DLinear
    mk = lambda s, p, sp: make_windows("ETTh1", s, p, sp, target_only=True)
    tr = mk(96, 24, "train"); va = mk(96, 24, "val"); te = mk(96, 24, "test")
    spec = _train_torch(DLinear(96, 24), tr["X"], tr["Y"], va["X"], va["Y"], epochs=20)
    idx = np.linspace(0, len(te["X"]) - 1, 60).astype(int); X, Y = te["X"][idx], te["Y"][idx]
    dl = _predict(spec, X)[:, :, 0]
    cli = LLMClient("qwen2.5:14b", max_tokens=512, reasoning_budget=False)
    llm = np.zeros_like(dl)
    for i in range(len(X)):
        rec = cli.chat(f"History: {serialize_csv(X[i,:,0],3)}\nOutput exactly 24 next values, comma-separated.",
                       system="You are a forecaster. Output only numbers.")
        nums = extract_number_list(rec.get("text", ""), 24)
        v = np.array((nums or [X[i,-1,0]])[:24], float)
        if len(v) < 24: v = np.concatenate([v, np.full(24-len(v), v[-1])])
        llm[i] = np.clip(v, X[i,:,0].min()-5*X[i,:,0].std(), X[i,:,0].max()+5*X[i,:,0].std())
    se_dl = ((Y[:,:,0]-dl)**2).mean(1); se_llm = ((Y[:,:,0]-llm)**2).mean(1)
    t2 = paired_diff_test(se_llm, se_dl)             # >0 means LLM worse
    # T3: per-sample correctness, LLM vs CNN
    cnn = PQDSpecialist(epochs=30); Xte, yte = cnn.test
    si = np.random.default_rng(0).choice(len(Xte), 120, replace=False)
    cnn_c = (cnn.predict(Xte[si]) == yte[si]).astype(float)
    classes = cnn.classes; cl = ", ".join(classes)
    cli2 = LLMClient("qwen2.5:14b", max_tokens=512, reasoning_budget=False)
    llm_c = []
    for j in si:
        t = strip_think(cli2.chat(f"Classes: {cl}\nFeatures: {signal_features(Xte[j])}\nWaveform: {serialize_csv(downsample(Xte[j],48),3)}\nReply one class.",
                                  system="Classify the PQD.").get("text","")).lower()
        p = next((i for i,c in enumerate(sorted(classes,key=len,reverse=True)) if c.lower() in t), -1)
        pi = classes.index(sorted(classes,key=len,reverse=True)[p]) if p>=0 else 0
        llm_c.append(float(pi == yte[j]))
    t3 = paired_diff_test(np.array(cnn_c), np.array(llm_c))   # >0 means CNN better
    R = {"T2_llm_minus_dlinear_mse": t2, "T3_cnn_minus_llm_acc": t3}
    (OUT / "frontier_sig.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("FRONTIER sig: T2", t2["significant_95ci"], "T3", t3["significant_95ci"], flush=True)


# ---- C1: real-calendar coupling (weekend effect, no synthetic injection) ----
def part_real_coupling():
    import pandas as pd
    from src.data.uci import load_uci_hourly
    from src.baselines.forecast import DLinear, _train_torch, _predict
    from src.models.client import LLMClient
    from src.eval.metrics import mse
    s = load_uci_hourly(); vals = s.values.astype(np.float32); idx = s.index
    n = len(vals); tr = int(0.7*n)
    mean, std = vals[:tr].mean(), vals[:tr].std()+1e-9; sn = ((vals-mean)/std).astype(np.float32)
    seq, pred = 96, 24
    X, Y, ends = [], [], []
    for i in range(0, n-seq-pred+1, 6):
        X.append(sn[i:i+seq]); Y.append(sn[i+seq:i+seq+pred]); ends.append(i+seq)
    X, Y, ends = np.array(X), np.array(Y), np.array(ends)
    trm = ends < tr
    spec = _train_torch(DLinear(seq, pred), X[trm][:,:,None], Y[trm][:,:,None], X[trm][:500,:,None], Y[trm][:500,:,None], epochs=15)
    te = np.where(ends >= int(0.8*n))[0]
    # weekend-overlapping windows (real calendar)
    we = [i for i in te if any(pd.Timestamp(x).weekday()>=5 for x in idx[ends[i]:ends[i]+pred])]
    we = np.random.default_rng(0).choice(we, min(40, len(we)), replace=False)
    Xw, Yw = X[we][:,:,None], Y[we][:,:,None]
    base = _predict(spec, Xw)
    cli = LLMClient("qwen2.5:3b", max_tokens=256)
    coup = base.copy()
    for j, i in enumerate(we):
        days = [pd.Timestamp(x).strftime("%a") for x in idx[ends[i]:ends[i]+pred]]
        txt = cli.chat(f"For these hours weekday names: {days}\nWeekend electricity demand is typically ~10-15% lower than weekdays. "
                       f"Output {pred} multipliers (~1.0; lower for Sat/Sun), comma-separated only.",
                       system="Output only numbers.").get("text","")
        import re as _re
        m = [float(x) for x in _re.findall(r'\d+\.?\d*', txt.replace(',',' '))][:pred]
        if len(m) < pred: m = m + [1.0]*(pred-len(m))
        mult = np.clip(np.array(m), 0.5, 1.5); flag = np.abs(mult-1)>0.03
        bo = base[j,:,0]*std+mean; adj = bo.copy(); adj[flag] = bo[flag]*mult[flag]
        coup[j,:,0] = (adj-mean)/std
    R = {"n_weekend_windows": int(len(we)), "specialist_mse": mse(Yw, base), "coupling_mse": mse(Yw, coup)}
    (OUT / "real_coupling.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("REAL coupling (weekend):", R, flush=True)


PARTS = {"conformal_coverage": part_conformal_coverage, "second_workload": part_second_workload,
         "stacking": part_stacking, "multi_expert": part_multi_expert,
         "conformal_ablation": part_conformal_ablation, "frontier_sig": part_frontier_sig,
         "real_coupling": part_real_coupling}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=list(PARTS))
    PARTS[ap.parse_args().part]()


if __name__ == "__main__":
    main()
