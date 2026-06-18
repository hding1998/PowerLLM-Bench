"""COMPLETE PREFLIGHT VALIDATION for PowerLLM-Bench.

Exercises every component end-to-end with tiny inputs and prints a PASS/FAIL
matrix, so the expensive full-scale run cannot fail on an untested path.

Covers: data loaders, serialization (csv+llmtime), specialist baselines
(forecast+PQD), local/cloud/reasoning/frontier LLM clients, embeddings+RAG,
all task runners (T1/T2/T3/C0), the judge, and the loop stack (Loop A + Loop B).

Run:  PYTHONIOENCODING=utf-8 python -m scripts.preflight
Exit code 0 = all green.  Cached + resumable.
"""
from __future__ import annotations
import time
import traceback
import numpy as np

RESULTS = []


def strip(x):
    from src.eval.extract import strip_think
    return strip_think(x)


def check(name):
    """Decorator-ish context: call fn, capture pass/fail/detail/time."""
    def run(fn):
        t0 = time.time()
        try:
            detail = fn()
            RESULTS.append((name, True, detail, round(time.time() - t0, 1)))
        except Exception as e:  # noqa: BLE001
            RESULTS.append((name, False, f"{type(e).__name__}: {e}", round(time.time() - t0, 1)))
            traceback.print_exc()
    return run


# ---------------- data ----------------
@check("data: loaders+shapes")
def _():
    from src.data import ett, uci, elecbench, hf
    from src.data.pqd_mat import load_pqd
    assert ett.load_ett("ETTh1").shape == (17420, 8)
    X, y, c = load_pqd(); assert X.shape == (7680, 640) and len(c) == 16
    assert len(elecbench.load_elecbench()) == 288
    assert len(hf.load_hf("sst2")) == 872
    s = uci.make_windows_uci(96, 24, "test", max_windows=5)
    assert s["X"].shape[1:] == (96, 1)
    return "ETT/UCI/PQD/ElecBench/HF all load with expected shapes"


# ---------------- serialization ----------------
@check("serialize: csv + llmtime round-trip")
def _():
    from src.serialize.numeric import (serialize_csv, serialize_llmtime,
                                        deserialize_llmtime, downsample, signal_features)
    v = np.linspace(1, 5, 24)
    assert len(serialize_csv(v).split(",")) == 24
    s, meta = serialize_llmtime(v)
    rec = deserialize_llmtime(np.linspace(0, 100, 24), meta)
    assert rec.min() >= v.min() - 1e-6 and rec.max() <= v.max() + 1e-6
    assert len(downsample(np.arange(640), 64)) == 64
    assert "rms" in signal_features(np.random.randn(640))
    return "csv + llmtime serialize/deserialize + features OK"


# ---------------- specialists ----------------
@check("baseline: forecast (DLinear/PatchTST/naive)")
def _():
    from src.data.ett import make_windows
    from src.baselines.forecast import run_forecast_baselines
    r = run_forecast_baselines(
        lambda s, p, sp: make_windows("ETTh1", s, p, sp, target_only=True),
        96, 24, period=24, epochs=2, max_test=50)
    assert all(k in r for k in ("seasonal_naive", "DLinear", "PatchTST"))
    return f"DLinear MSE={r['DLinear']['mse']:.4f} (2-epoch smoke)"


@check("baseline: PQD CNN/LSTM")
def _():
    from src.baselines.pqd_cnn import run_pqd_baselines
    r, classes = run_pqd_baselines(epochs=2)
    assert "DeepCNN" in r and "BiLSTM" in r
    return f"DeepCNN acc={r['DeepCNN']['accuracy']:.3f} (2-epoch smoke)"


# ---------------- LLM clients ----------------
@check("client: local ollama")
def _():
    from src.models.client import LLMClient
    t = LLMClient("smollm:1.7b", max_tokens=16, use_cache=False).chat("Say OK")["text"]
    assert t.strip() != ""
    return f"got: {t[:40]!r}"


@check("client: cloud deepseek + minimax")
def _():
    from src.models.client import LLMClient
    out = {}
    for m in ("deepseek", "minimax"):
        out[m] = LLMClient(m, max_tokens=16, use_cache=False).chat("Say OK").get("text", "")[:20]
    assert out["deepseek"].strip() and out["minimax"].strip()
    return f"deepseek={out['deepseek']!r} minimax={out['minimax']!r}"


@check("client: reasoning model <think> handling")
def _():
    from src.models.client import LLMClient
    from src.eval.extract import strip_think
    raw = LLMClient("deepseek-r1:1.5b", max_tokens=2048, use_cache=False).chat(
        "What is 17+25? Put the final number after </think>.")["text"]
    clean = strip_think(raw)
    has_num = any(ch.isdigit() for ch in clean)
    return f"think_present={'<think>' in raw.lower()} clean_has_answer={has_num} clean[:40]={clean[:40]!r}"


@check("client: frontier local 27b fits in VRAM")
def _():
    from src.models.client import LLMClient
    t = LLMClient("qwen3.5:27b", max_tokens=2048, num_ctx=4096, use_cache=False).chat(
        "Reply with one word: OK")["text"]
    assert t.strip() != ""
    return f"27b ran, out[:40]={strip(t)[:40]!r}"


# ---------------- embeddings + RAG ----------------
@check("RAG: embeddings (bge-m3) + faiss retrieve")
def _():
    from src.agent.tools import Retriever
    corpus = ["Black start is restoring a grid without external power.",
              "Spinning reserve provides fast frequency response.",
              "Transformer oil temperature reflects loading and cooling.",
              "Economic dispatch minimizes generation cost under constraints."]
    r = Retriever(corpus, model="bge-m3:latest")
    hit = r.retrieve("How do you restart a grid after a blackout?", k=2)
    assert "black start" in hit.lower() or "restoring" in hit.lower()
    return f"top hit ok: {hit.splitlines()[0][:50]!r}"


# ---------------- task runners ----------------
@check("task: C0 (mcq + binary)")
def _():
    from src.tasks.c0_general import run_c0
    a = run_c0("qwen2.5:1.5b", "sst2", n=3)
    b = run_c0("qwen2.5:1.5b", "arc_easy", n=3)
    return f"sst2 acc={a['accuracy']:.2f}, arc acc={b['accuracy']:.2f}"


@check("task: T1 + judge + math-exact")
def _():
    from src.tasks.t1_qa import run_t1, aggregate_t1
    rows = run_t1("qwen2.5:1.5b", n=3)
    agg = aggregate_t1(rows)
    assert agg["t1_overall"] is not None
    return f"t1_overall={agg['t1_overall']:.2f} over n={agg['n']}"


@check("task: T2 csv + llmtime modes")
def _():
    from src.data.ett import make_windows
    from src.tasks.t2_forecast import run_t2_llm
    mk = lambda s, p, sp: make_windows("ETTh1", s, p, sp, target_only=True)
    c = run_t2_llm("qwen2.5:1.5b", mk, 96, 24, mode="csv", max_windows=3)
    l = run_t2_llm("qwen2.5:1.5b", mk, 96, 24, mode="llmtime", max_windows=3)
    return f"csv MSE={c['mse']:.3f}(fail {c['parse_fail_rate']:.0%}), llmtime MSE={l['mse']:.3f}(fail {l['parse_fail_rate']:.0%})"


@check("task: T3 PQD via LLM")
def _():
    from src.tasks.t3_pqd import run_t3_llm
    r = run_t3_llm("qwen2.5:1.5b", n_test=3)
    return f"acc={r['accuracy']:.2f} fail={r['parse_fail_rate']:.0%}"


# ---------------- loops ----------------
@check("loop A: specialist-in-the-loop forecast (e2e)")
def _():
    from src.data.ett import make_windows
    from src.agent.tools import SpecialistForecaster
    from src.agent.loop_forecast import run_loop_forecast
    mk = lambda s, p, sp: make_windows("ETTh1", s, p, sp, target_only=True)
    spec = SpecialistForecaster(mk, 96, 24, epochs=3)
    te = mk(96, 24, "test"); X = te["X"][:2]; base = spec.predict(X)
    finals, stats = run_loop_forecast("qwen2.5:1.5b", X, base, [""] * 2, 24, max_iters=2)
    assert finals.shape == base.shape
    return f"ran {len(stats)} windows, avg_iters={np.mean([s['n_iters'] for s in stats]):.1f}"


@check("loop B: verifier-in-the-loop dispatch (e2e)")
def _():
    from src.data.elecbench import load_elecbench
    from src.agent.loop_dispatch import run_loop_dispatch
    it = load_elecbench(["dispatch"])[0]
    ans, st = run_loop_dispatch("qwen2.5:1.5b", it, rag_fn=None, max_iters=2)
    assert isinstance(ans, str) and len(ans) > 0
    return f"answer_len={len(ans)} n_iters={st['n_iters']} passed={st['passed']}"


# ---------------- hybrid / RCO / coupling (method contributions) ----------------
@check("baseline: PQD specialist predict + proba")
def _():
    from src.baselines.pqd_cnn import PQDSpecialist
    cnn = PQDSpecialist(epochs=2)
    Xte, yte = cnn.test
    p = cnn.predict(Xte[:8]); pr = cnn.predict_proba(Xte[:8])
    assert p.shape == (8,) and pr.shape[1] == len(cnn.classes)
    return f"pred ok, proba sums={pr.sum(1).mean():.2f}"


@check("RCO: gate routing + conformal selective (synthetic)")
def _():
    from src.hybrid import rco
    rng = np.random.default_rng(0); n = 300
    y = rng.integers(0, 16, n)
    cnn = y.copy(); fl = rng.random(n) < 0.25; cnn[fl] = rng.integers(0, 16, fl.sum())
    conf = np.where(fl, rng.uniform(.2, .5, n), rng.uniform(.6, .99, n))
    pa = np.full((n, 16), 0.0); pa[np.arange(n), cnn] = conf; pa += (1 - conf[:, None]) / 16
    llm = y.copy(); f2 = rng.random(n) < 0.7; llm[f2] = rng.integers(0, 16, f2.sum())
    cons = np.where(f2, rng.uniform(0, .5, n), rng.uniform(.6, 1, n))
    preds = np.stack([cnn, llm], 1); rel = [rco.confidence_entropy(pa), np.stack([cons, np.ones(n)], 1)]
    c = n // 2
    m = rco.RCO(); m.fit(preds[:c], [r[:c] for r in rel], y[:c], alpha=0.1)
    pr = m.predict(preds[c:], [r[c:] for r in rel]); yv = y[c:]
    acc = float(np.mean(yv == pr["label"]))
    return f"RCO acc={acc:.2f} vs spec={np.mean(yv==cnn[c:]):.2f}, commit={pr['commit'].mean():.2f}"


@check("hybrid ODS-2: specialist/llm/hybrid PQD (e2e)")
def _():
    from src.baselines.pqd_cnn import PQDSpecialist
    from src.agent.tools import Retriever
    from src.agent.corpus import get_corpus
    from src.hybrid import ods2
    cnn = PQDSpecialist(epochs=2); Xte, yte = cnn.test
    X, y, cl = Xte[:4], yte[:4], cnn.classes
    retr = Retriever(get_corpus(), model="bge-m3:latest")
    sp = ods2.score_pqd(ods2.sys_specialist_pqd(cnn, X, cl), y)
    hy = ods2.sys_hybrid_pqd("qwen2.5:1.5b", cnn, X, cl, rag_fn=lambda q: retr.retrieve(q, 2))
    hs = ods2.score_pqd(hy, y)
    return f"spec_acc={sp['class_acc']:.2f} hybrid_acc={hs['class_acc']:.2f} faith={hs.get('faithfulness')}"


@check("hybrid ODS-1: excursion risk systems (e2e)")
def _():
    from src.data.ett import make_windows
    from src.agent.tools import SpecialistForecaster
    from src.hybrid import ods
    mk = lambda s, p, sp: make_windows("ETTh1", s, p, sp, target_only=True)
    spec = SpecialistForecaster(mk, 96, 24, epochs=3)
    te = mk(96, 24, "test"); delta = ods.choose_delta(te["X"], te["Y"])
    X = te["X"][:3]; thr = ods.window_thresholds(X, delta)
    d = ods.sys_hybrid("qwen2.5:1.5b", spec, X, thr)
    s = ods.score_system(d, ods.ground_truth_risk(X, te["Y"][:3], delta))
    return f"delta={delta:.2f} faith={s.get('faithfulness')}"


@check("coupling: event injection + LLM multiplier extraction")
def _():
    import pandas as pd
    from src.hybrid import coupling
    d = coupling.prepare_uci_with_events(n_events=20, seed=0)
    ev = d["events"][0]
    hd = d["index"][d["index"].normalize() == pd.Timestamp(ev["date"])][:24]
    txt = coupling._event_text(d["events"], hd)
    mult = coupling.llm_extract_multiplier("qwen2.5:1.5b", txt, hd, 24)
    assert len(mult) == 24
    return f"event={ev['type']}({ev['effect']:+.0%}) extracted_mult_mean={mult.mean():.2f}"


# ---------------- report ----------------
def main():
    print("=" * 72)
    print("PREFLIGHT VALIDATION  (every component, tiny inputs)")
    print("=" * 72)
    npass = sum(1 for _, ok, _, _ in RESULTS if ok)
    for name, ok, detail, dt in RESULTS:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name:<44} {dt:>5}s  {detail}")
    print("-" * 72)
    print(f"{npass}/{len(RESULTS)} checks passed")
    print("ALL GREEN - safe to launch full-scale run" if npass == len(RESULTS)
          else "SOME CHECKS FAILED - fix before scaling up")
    import sys
    sys.exit(0 if npass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
