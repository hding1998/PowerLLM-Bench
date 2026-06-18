"""Rigor reinforcement: multi-seed + significance for the thin cells.
Parts: loop | ablation_seeds | cascade_seeds | robust_plus | ettall_plus
Run a part:  PYTHONIOENCODING=utf-8 python -m scripts.run_rigor --part loop
"""
from __future__ import annotations
import argparse
import json
import numpy as np

from src.config import RESULTS
from src.eval.stats import bootstrap_ci, paired_diff_test

OUT = RESULTS / "rigor"; OUT.mkdir(parents=True, exist_ok=True)


# ---- P0a: conditional loop with larger n + per-item significance ----
def part_loop(n_items=72):
    from src.data.elecbench import load_elecbench, KNOWLEDGE_METRICS
    from src.agent.tools import Retriever
    from src.agent.corpus import get_corpus
    from src.agent.loop_dispatch import run_loop_dispatch
    from src.agent.verifier import LLMCriticVerifier
    from src.eval.judge import Judge
    model, critic_model = "qwen2.5:3b", "qwen2.5:14b"
    items = load_elecbench(["dispatch", "blackstart"])
    if n_items and len(items) > n_items:
        idx = np.linspace(0, len(items) - 1, n_items).astype(int)
        items = [items[i] for i in idx]
    judge = Judge()
    retr = Retriever(get_corpus(), model="bge-m3:latest")
    rag = lambda q: retr.retrieve(q, k=3)
    critic = LLMCriticVerifier(critic_model, retriever=retr, k=3)
    always_pass = lambda a, s: {"pass": True, "feedback": ""}

    def run_condition(use_rag, vfn, iters, selective):
        scores = []
        for it in items:
            engage = (not selective) or (it["metric"] in KNOWLEDGE_METRICS)
            ans, _ = run_loop_dispatch(model, it, rag_fn=(rag if (use_rag and engage) else None),
                                       max_iters=(iters if engage else 1),
                                       verify_fn=(vfn if engage else always_pass))
            js = judge.score(it, ans)
            scores.append(js["judge_score"] if js["judge_score"] is not None else np.nan)
        return np.array(scores, float)

    conds = {
        "single_pass": run_condition(False, always_pass, 1, False),
        "naive_loop": run_condition(False, None, 3, False),
        "rag_all": run_condition(True, always_pass, 1, False),
        "rag_selective": run_condition(True, always_pass, 1, True),
        "conditional": run_condition(True, critic, 3, True),
    }
    # align on items both scored
    valid = ~np.any([np.isnan(v) for v in conds.values()], axis=0)
    R = {"n_items": int(valid.sum()), "ci": {}, "tests": {}}
    for k, v in conds.items():
        R["ci"][k] = bootstrap_ci(v[valid])
    R["tests"]["conditional_vs_single"] = paired_diff_test(conds["conditional"][valid], conds["single_pass"][valid])
    R["tests"]["conditional_vs_ragselective"] = paired_diff_test(conds["conditional"][valid], conds["rag_selective"][valid])
    R["tests"]["ragall_vs_single"] = paired_diff_test(conds["rag_all"][valid], conds["single_pass"][valid])
    (OUT / "loop_rigor.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("LOOP rigor:", json.dumps(R["tests"], indent=2), flush=True)


# ---- P0b: RCO reliability ablation x seeds ----
def part_ablation_seeds(seeds=(0, 1, 2)):
    from src.baselines.pqd_cnn import PQDSpecialist
    from sklearn.linear_model import LogisticRegression
    import scripts.run_rco_mixed as rm
    model = "qwen2.5:3b"
    agg = {"routed_full": [], "routed_no_cnnconf": [], "routed_no_selfconsist": [],
           "always_llm": [], "always_spec": []}
    for s in seeds:
        cnn = PQDSpecialist(epochs=30, seed=s)
        rows = rm.knowledge_instances(model, 80) + rm.numeric_instances(model, cnn, 80, seed=s)
        rng = np.random.default_rng(s); rng.shuffle(rows)
        Rf = np.array([r["reliab"] for r in rows]); lc = np.array([r["llm_correct"] for r in rows])
        sc = np.array([r["spec_correct"] for r in rows]); cut = len(rows) // 2
        cal, ev = slice(0, cut), slice(cut, None)

        def route(fi):
            X = Rf[:, fi]
            g1 = LogisticRegression(max_iter=1000).fit(X[cal], lc[cal]) if len(set(lc[cal])) > 1 else None
            g2 = LogisticRegression(max_iter=1000).fit(X[cal], sc[cal]) if len(set(sc[cal])) > 1 else None
            p1 = g1.predict_proba(X[ev])[:, 1] if g1 else np.full(cut, lc[cal].mean())
            p2 = g2.predict_proba(X[ev])[:, 1] if g2 else np.full(cut, sc[cal].mean())
            return float(np.where(p1 >= p2, lc[ev], sc[ev]).mean())
        agg["routed_full"].append(route([0, 1, 2]))
        agg["routed_no_cnnconf"].append(route([2]))
        agg["routed_no_selfconsist"].append(route([0, 1]))
        agg["always_llm"].append(float(lc[ev].mean())); agg["always_spec"].append(float(sc[ev].mean()))
    R = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "vals": v} for k, v in agg.items()}
    R["full_vs_nocnnconf"] = paired_diff_test(agg["routed_full"], agg["routed_no_cnnconf"])
    (OUT / "ablation_seeds.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("ABLATION seeds:", {k: round(R[k]["mean"], 3) for k in agg}, flush=True)


# ---- P0c: cost cascade x seeds ----
def part_cascade_seeds(seeds=(0, 1, 2)):
    import scripts.run_cascade as rc
    taus = [0.0, 0.5, 0.75, 1.0]
    pareto = {str(t): {"acc": [], "cost": []} for t in taus}
    base = {"always_tier1": [], "always_tier2": []}
    for s in seeds:
        rows = rc.build(seed=s)
        base["always_tier1"].append(float(np.mean([r["t1_correct"] for r in rows])))
        base["always_tier2"].append(float(np.mean([r["t2_correct"] for r in rows])))
        for t in taus:
            a, c = rc.cascade(rows, t)
            pareto[str(t)]["acc"].append(a); pareto[str(t)]["cost"].append(c)
    R = {"always_tier1": bootstrap_ci(base["always_tier1"]) if len(base["always_tier1"]) > 1 else {"mean": base["always_tier1"][0]},
         "always_tier2": {"mean": float(np.mean(base["always_tier2"])), "std": float(np.std(base["always_tier2"]))},
         "cascade": {t: {"acc_mean": float(np.mean(pareto[t]["acc"])), "acc_std": float(np.std(pareto[t]["acc"])),
                         "cost_mean": float(np.mean(pareto[t]["cost"]))} for t in pareto}}
    (OUT / "cascade_seeds.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    print("CASCADE seeds:", {t: round(R["cascade"][t]["acc_mean"], 3) for t in R["cascade"]}, flush=True)


# ---- P2: robustness on more models/datasets ----
def part_robust_plus():
    from src.data.ett import make_windows
    from src.baselines.forecast import DLinear, _train_torch, _predict
    from src.tasks.t2_forecast import run_t2_llm
    from src.eval.metrics import mse
    R = {}
    for ds in ["ETTh1", "ETTh2"]:
        mk = lambda s, p, sp: make_windows(ds, s, p, sp, target_only=True)
        tr = mk(96, 24, "train"); va = mk(96, 24, "val"); te = mk(96, 24, "test")
        spec = _train_torch(DLinear(96, 24), tr["X"], tr["Y"], va["X"], va["Y"], epochs=20)
        idx = np.linspace(0, len(te["X"]) - 1, 60).astype(int); X0, Y = te["X"][idx], te["Y"][idx]
        rng = np.random.default_rng(0); R[ds] = {"specialist": {}, "llm": {m: {} for m in ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:14b"]}}
        for sig in [0.0, 0.1, 0.2]:
            Xn = X0 + rng.normal(0, sig, X0.shape).astype(np.float32) if sig > 0 else X0
            R[ds]["specialist"][str(sig)] = mse(Y, _predict(spec, Xn))
            def mkn(s, p, split, _Xn=Xn, _Y=Y):
                return {"X": _Xn, "Y": _Y, "mean": te["mean"], "std": te["std"], "cols": te["cols"], "target_idx": te["target_idx"]} if split == "test" else mk(s, p, split)
            for m in R[ds]["llm"]:
                R[ds]["llm"][m][str(sig)] = run_t2_llm(m, mkn, 96, 24, mode="csv", max_windows=60)["mse"]
        print(f"robust+ {ds} done", flush=True)
    (OUT / "robust_plus.json").write_text(json.dumps(R, indent=2), encoding="utf-8")


def part_ettall_plus():
    from src.data.ett import make_windows
    from src.baselines.forecast import season_period
    from src.tasks.t2_forecast import run_t2_llm
    R = {}
    for ds in ["ETTh2", "ETTm1", "ETTm2"]:
        mk = lambda s, p, sp: make_windows(ds, s, p, sp, target_only=True)
        R[ds] = {m: run_t2_llm(m, mk, 96, 24, mode="csv", max_windows=60)["mse"]
                 for m in ["qwen2.5:3b", "qwen2.5:14b"]}
        print(f"ettall+ {ds}: {R[ds]}", flush=True)
    (OUT / "ettall_plus.json").write_text(json.dumps(R, indent=2), encoding="utf-8")


PARTS = {"loop": part_loop, "ablation_seeds": part_ablation_seeds, "cascade_seeds": part_cascade_seeds,
         "robust_plus": part_robust_plus, "ettall_plus": part_ettall_plus}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=list(PARTS))
    PARTS[ap.parse_args().part]()


if __name__ == "__main__":
    main()
