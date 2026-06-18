"""P0 BACKBONE: the Power-System LLM Competence Frontier (formal Stage-1).

Controlled model ladder x {T1 full ElecBench, T2 ETTh1+UCI, T3 PQD, C0 control}.
Writes results/frontier/frontier.json INCREMENTALLY per model (resumable; LLM calls
cached). Also populates the per-model T1/T3 caches that RCO/loop (P1) reuse.

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_frontier
"""
from __future__ import annotations
import json
import time
import numpy as np

from src.config import RESULTS, is_reasoning
from src.data.ett import make_windows
from src.data.uci import make_windows_uci
from src.baselines.forecast import run_forecast_baselines, season_period
from src.baselines.pqd_cnn import run_pqd_baselines
from src.tasks.t1_qa import run_t1, aggregate_t1
from src.tasks.t2_forecast import run_t2_llm
from src.tasks.t3_pqd import run_t3_llm
from src.tasks.c0_general import run_c0

OUT = RESULTS / "frontier"; OUT.mkdir(parents=True, exist_ok=True)
RESFILE = OUT / "frontier.json"

# Controlled ladder (size in B). FAST instruct models first (incremental results
# within hours); SLOW reasoning models (<think>, 2048-token budget) last.
LADDER = [
    # fast instruct tier
    ("smollm:1.7b", 1.7), ("qwen2.5-coder:1.5b", 1.5), ("qwen2.5:1.5b", 1.5),
    ("gemma2:2b", 2.0), ("qwen2.5:3b", 3.0), ("llama3.2:3b", 3.0),
    ("phi4-mini:3.8b", 3.8), ("llama3.1:8b", 8.0), ("qwen2.5:14b", 14.0),
    # reasoning axis: deepseek-r1 (distilled on qwen2.5 -> clean base-vs-reasoning
    # pair at 14b). qwen3.5 thinking models dropped (91% empty content under budget,
    # and not a clean same-base comparison).
    ("deepseek-r1:1.5b", 1.5), ("deepseek-r1:7b", 7.0), ("deepseek-r1:14b", 14.0),
]
CLOUD_T1 = ["deepseek", "minimax"]

SEQ, PRED = 96, 24
T1_PER_METRIC = 4          # accelerated: 4 items x 24 metrics = 96 (vs full 288)
T2_WIN = 150
T3_N = 200
C0_SETS = ["arc_easy", "boolq", "sst2"]
C0_N = 120


def load_done():
    if RESFILE.exists():
        return json.loads(RESFILE.read_text(encoding="utf-8"))
    return {"baselines": None, "models": {}}


def save(R):
    RESFILE.write_text(json.dumps(R, indent=2), encoding="utf-8")


def run_model(name):
    rec = {}
    # T1 (accelerated: 96-item stratified subset, 4 per metric — same set across models)
    t1rows = run_t1(name, per_metric=T1_PER_METRIC)
    agg = aggregate_t1(t1rows)
    rec["T1"] = agg
    # per-metric breakdown (24 dims)
    by_metric = {}
    for r in t1rows:
        by_metric.setdefault(r["metric"], []).append(r["judge_score"])
    rec["T1_by_metric"] = {k: float(np.mean([s for s in v if s is not None]))
                           for k, v in by_metric.items() if any(s is not None for s in v)}
    # T2 forecasting (csv) on ETTh1 (easy) + UCI (hard)
    rec["T2"] = {}
    for ds, mk in [("ETTh1", lambda s, p, sp: make_windows("ETTh1", s, p, sp, target_only=True)),
                   ("UCI", lambda s, p, sp: make_windows_uci(s, p, sp))]:
        r = run_t2_llm(name, mk, SEQ, PRED, mode="csv", max_windows=T2_WIN)
        rec["T2"][ds] = {"mse": r["mse"], "mae": r["mae"], "parse_fail": r["parse_fail_rate"]}
    # T3 PQD + C0: full for instruct; trimmed for reasoning models (T3 = known
    # universal wall, C0 scaling already established by fast tier -> low info, high
    # cost on slow <think> models). T1+T2 kept full for the reasoning axis.
    reasoning = is_reasoning(name)
    t3 = run_t3_llm(name, n_test=(60 if reasoning else T3_N))
    rec["T3"] = {"accuracy": t3["accuracy"], "macro_f1": t3["macro_f1"], "parse_fail": t3["parse_fail_rate"]}
    c0_sets = ["arc_easy"] if reasoning else C0_SETS
    c0n = 60 if reasoning else C0_N
    rec["C0"] = {t: run_c0(name, t, n=c0n)["accuracy"] for t in c0_sets}
    rec["C0_mean"] = float(np.mean(list(rec["C0"].values())))
    return rec


def main():
    t0 = time.time()
    R = load_done()

    if R["baselines"] is None:
        print("== specialist baselines ==", flush=True)
        fc = {}
        for ds, mk in [("ETTh1", lambda s, p, sp: make_windows("ETTh1", s, p, sp, target_only=True)),
                       ("UCI", lambda s, p, sp: make_windows_uci(s, p, sp))]:
            fc[ds] = run_forecast_baselines(mk, SEQ, PRED, period=season_period(ds),
                                            epochs=20, max_test=T2_WIN)
        pqd, _ = run_pqd_baselines(epochs=30)
        R["baselines"] = {"T2": fc, "T3_PQD": pqd}
        save(R)
        print("  baselines:", json.dumps(R["baselines"])[:200], flush=True)

    for name, size in LADDER:
        if name in R["models"]:
            print(f"-- skip {name} (cached in results)", flush=True); continue
        print(f"== {name} ({size}B) ==", flush=True)
        try:
            rec = run_model(name); rec["size"] = size
            R["models"][name] = rec
            save(R)
            print(f"   T1={rec['T1']['t1_overall']:.2f} T2_ETTh1={rec['T2']['ETTh1']['mse']:.3f} "
                  f"T2_UCI={rec['T2']['UCI']['mse']:.3f} T3={rec['T3']['accuracy']:.3f} "
                  f"C0={rec['C0_mean']:.3f}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"   FAILED {name}: {e}", flush=True)

    # cloud T1 reference
    for c in CLOUD_T1:
        key = f"cloud:{c}"
        if key not in R["models"]:
            try:
                rows = run_t1(c, per_metric=T1_PER_METRIC); R["models"][key] = {"T1": aggregate_t1(rows), "size": None}
                save(R)
                print(f"== cloud {c}: T1={R['models'][key]['T1']['t1_overall']:.2f}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"   cloud {c} FAILED: {e}", flush=True)

    R["runtime_min"] = round((time.time() - t0) / 60, 1)
    save(R)
    print(f"\n=== FRONTIER DONE ({R['runtime_min']} min) -> {RESFILE} ===", flush=True)


if __name__ == "__main__":
    main()
