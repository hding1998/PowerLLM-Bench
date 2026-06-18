"""Generate headline figures + summary table from all result JSONs. Robust to
missing pieces (skips what isn't there). Run:  python -m scripts.make_figures
"""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import RESULTS, FIGURES


def _load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def fig_frontier_curves(fr):
    m = {k: v for k, v in fr["models"].items() if "T2" in v}
    if not m:
        return
    items = sorted(m.items(), key=lambda kv: (kv[1].get("size") or 0))
    sz = [v["size"] for _, v in items]
    t1 = [v["T1"]["t1_overall"] or 0 for _, v in items]
    t2 = [v["T2"]["ETTh1"]["mse"] for _, v in items]
    t3 = [v["T3"]["accuracy"] for _, v in items]
    c0 = [v["C0_mean"] for _, v in items]
    b = fr["baselines"]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for a, y, ttl, ylab in [(ax[0], t1, "T1 knowledge (judge/10)", "score"),
                            (ax[1], t2, "T2 forecast MSE (ETTh1)", "MSE"),
                            (ax[2], t3, "T3 PQD accuracy", "acc"),
                            (ax[3], c0, "C0 control accuracy", "acc")]:
        a.scatter(sz, y); a.set_xscale("log"); a.set_xlabel("params (B)")
        a.set_title(ttl); a.set_ylabel(ylab)
    ax[1].axhline(b["T2"]["ETTh1"]["DLinear"]["mse"], ls="--", c="r", label="DLinear")
    ax[2].axhline(b["T3_PQD"]["DeepCNN"]["accuracy"], ls="--", c="r", label="DeepCNN")
    ax[2].axhline(1 / 16, ls=":", c="gray", label="chance")
    ax[1].legend(); ax[2].legend()
    fig.suptitle("Competence Frontier: LLM vs specialists across modalities")
    fig.tight_layout(); fig.savefig(FIGURES / "fig1_frontier_curves.png", dpi=130); plt.close(fig)


def fig_rco(rco_mixed_files):
    data = [_load(f) for f in rco_mixed_files]
    data = [d for d in data if d]
    if not data:
        return
    keys = ["always_llm", "always_specialist", "oracle", "rco_routed", "rco_selective"]
    means = {k: np.mean([d[k] for d in data if d.get(k) is not None]) for k in keys}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(keys)), [means[k] for k in keys],
           color=["#bbb", "#bbb", "#8c8", "#39c", "#36a"])
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=20)
    ax.set_ylabel("accuracy"); ax.set_title(f"RCO on mixed workload (mean of {len(data)} seeds)")
    fig.tight_layout(); fig.savefig(FIGURES / "fig3_rco_mixed.png", dpi=130); plt.close(fig)


def fig_loop(e4):
    b = e4.get("loopB") if e4 else None
    if not b:
        return
    keys = [k for k in ["single_pass", "naive_loop", "rag_all", "rag_selective", "conditional"] if k in b]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(keys)), [b[k]["score"] for k in keys])
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=20)
    ax.set_ylabel("judge /10"); ax.set_title("Conditional loop ablation (dispatch)")
    fig.tight_layout(); fig.savefig(FIGURES / "fig4_loop_ablation.png", dpi=130); plt.close(fig)


def fig_frontier_heatmap(fr):
    m = {k: v for k, v in fr["models"].items() if "T2" in v}
    if not m:
        return
    items = sorted(m.items(), key=lambda kv: (kv[1].get("size") or 0))
    names = [k for k, _ in items]
    b = fr["baselines"]
    dlin = b["T2"]["ETTh1"]["DLinear"]["mse"]; cnn = b["T3_PQD"]["DeepCNN"]["accuracy"]
    # relative competence vs specialist (1=matches specialist, <0 worse), T1/C0 self-normalized
    rows = []
    for _, v in items:
        t1 = (v["T1"]["t1_overall"] or 0) / 10.0
        t2 = dlin / max(v["T2"]["ETTh1"]["mse"], 1e-9)     # ratio: 1=as good as DLinear
        t3 = v["T3"]["accuracy"] / cnn
        c0 = v["C0_mean"]
        rows.append([t1, min(t2, 1.0), t3, c0])
    M = np.array(rows)
    fig, ax = plt.subplots(figsize=(6, max(4, 0.4 * len(names))))
    im = ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(["T1 know", "T2 fcst/spec", "T3 cls/spec", "C0"])
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_title("Competence frontier (green=strong, red=far below specialist)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIGURES / "fig2_frontier_heatmap.png", dpi=130); plt.close(fig)


def fig_cascade(cas):
    if not cas:
        return
    pts = cas.get("cascade_pareto") or [{"cost": cas["cascade"][t]["cost_mean"],
                                         "acc": cas["cascade"][t]["acc_mean"]} for t in cas.get("cascade", {})]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p["cost"] for p in pts], [p["acc"] for p in pts], "o-", label="RCO cascade")
    if "always_tier1" in cas:
        a1 = cas["always_tier1"]; a2 = cas.get("always_tier2", {})
        ax.scatter([a1.get("cost", 1)], [a1.get("acc", a1.get("mean"))], c="gray", marker="s", label="always small")
        ax.scatter([9], [a2.get("acc", a2.get("mean"))], c="k", marker="D", label="always large")
    ax.set_xlabel("relative cost"); ax.set_ylabel("accuracy")
    ax.set_title("Cost-accuracy Pareto: reliability cascade dominates"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "fig6_cascade.png", dpi=130); plt.close(fig)


def fig_confusion(cf):
    if not cf:
        return
    cl = cf["classes"]; cnn = np.array(cf["cnn_confusion"], float); llm = np.array(cf["llm_confusion"], float)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for a, M, t in [(ax[0], cnn, "DeepCNN"), (ax[1], llm, "LLM (qwen2.5:14b)")]:
        Mn = M / np.clip(M.sum(1, keepdims=True), 1, None)
        im = a.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
        a.set_title(f"{t} confusion (row-normalized)"); a.set_xticks(range(len(cl))); a.set_yticks(range(len(cl)))
        a.set_xticklabels(cl, rotation=90, fontsize=6); a.set_yticklabels(cl, fontsize=6)
    fig.suptitle("PQD: specialist diagonal vs LLM systematic collapse")
    fig.tight_layout(); fig.savefig(FIGURES / "fig7_confusion.png", dpi=120); plt.close(fig)


def fig_t1_metrics(t1f):
    if not t1f:
        return
    models = list(t1f.keys())
    metrics = sorted({m for v in t1f.values() for m in v.get("by_metric", {})})
    if not metrics:
        return
    M = np.array([[t1f[mod].get("by_metric", {}).get(me, np.nan) for me in metrics] for mod in models])
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(metrics)), 0.6 * len(models) + 2))
    im = ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=0, vmax=10)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels(metrics, rotation=90, fontsize=6)
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models, fontsize=8)
    ax.set_title("T1 by trust dimension (judge/10) across representative models")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(FIGURES / "fig8_t1_metrics.png", dpi=130); plt.close(fig)


def fig_robustness(rb):
    if not rb:
        return
    sig = rb["sigmas"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sig, [rb["specialist"][str(s)] for s in sig], "o-", label="DLinear")
    for m, d in rb["llm"].items():
        ax.plot(sig, [d[str(s)] for s in sig], "s-", label=m)
    ax.set_xlabel("input noise sigma (z)"); ax.set_ylabel("MSE")
    ax.set_title("Robustness: LLM vs specialist under input noise"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "fig5_robustness.png", dpi=130); plt.close(fig)


def summary_table(fr, rco_files, e4, rb):
    L = ["# Results summary (auto-generated)\n"]
    if fr:
        m = {k: v for k, v in fr["models"].items() if "T2" in v}
        b = fr["baselines"]
        L.append(f"## Frontier ({len(m)} models). Specialist: T2 ETTh1 "
                 f"{b['T2']['ETTh1']['DLinear']['mse']:.3f}, T3 PQD {b['T3_PQD']['DeepCNN']['accuracy']:.3f}\n")
        L.append("| model | size | T1 | T2_ETTh1 | T2_UCI | T3 | C0 |")
        L.append("|---|---|---|---|---|---|---|")
        for k, v in sorted(m.items(), key=lambda kv: (kv[1].get("size") or 0)):
            L.append(f"| {k} | {v['size']} | {v['T1']['t1_overall']:.2f} | {v['T2']['ETTh1']['mse']:.3f} "
                     f"| {v['T2']['UCI']['mse']:.2f} | {v['T3']['accuracy']:.3f} | {v['C0_mean']:.3f} |")
    rco = [_load(f) for f in rco_files]; rco = [d for d in rco if d]
    if rco:
        L.append(f"\n## RCO mixed (mean of {len(rco)} seeds)")
        for k in ["always_llm", "always_specialist", "oracle", "rco_routed", "rco_selective"]:
            vals = [d[k] for d in rco if d.get(k) is not None]
            if vals:
                L.append(f"- {k}: {np.mean(vals):.3f} ± {np.std(vals):.3f}")
    if e4 and e4.get("loopB"):
        b = e4["loopB"]
        L.append("\n## Conditional loop (dispatch judge/10)")
        for k in ["single_pass", "naive_loop", "rag_all", "rag_selective", "conditional"]:
            if k in b:
                L.append(f"- {k}: {b[k]['score']:.2f}")
    (RESULTS / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")


def main():
    fr = _load(RESULTS / "frontier" / "frontier.json")
    rco_files = [str(p) for p in (RESULTS / "rco").glob("rco_mixed_*.json")] if (RESULTS / "rco").exists() else []
    e4 = None
    if (RESULTS / "e4").exists():
        e4s = sorted((RESULTS / "e4").glob("e4_*crit*.json"))
        e4 = _load(e4s[-1]) if e4s else None
    rb = _load(RESULTS / "robustness" / "robustness.json")
    cas = _load(RESULTS / "cascade" / "cascade.json") or _load(RESULTS / "rigor" / "cascade_seeds.json")
    cf = _load(RESULTS / "hardening" / "confusion.json")
    t1f = _load(RESULTS / "t1_full" / "t1_full.json")
    if fr:
        fig_frontier_curves(fr); fig_frontier_heatmap(fr)
    fig_rco(rco_files); fig_loop(e4); fig_robustness(rb)
    fig_cascade(cas); fig_confusion(cf); fig_t1_metrics(t1f)
    summary_table(fr, rco_files, e4, rb)
    print("figures ->", FIGURES, "| summary ->", RESULTS / "SUMMARY.md")


if __name__ == "__main__":
    main()
