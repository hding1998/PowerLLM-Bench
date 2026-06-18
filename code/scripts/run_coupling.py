"""Bidirectional coupling validation (2nd method highlight).

On real UCI load with injected controlled events, compare on EVENT-OVERLAPPING
windows (where exogenous text info matters):
  specialist-only | llm-only | coupling (specialist * LLM-extracted multiplier).
Reports MSE on event windows and on normal windows (coupling must not harm normals).

Run:  PYTHONIOENCODING=utf-8 python -m scripts.run_coupling --model qwen2.5:3b
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd

from src.config import RESULTS
from src.baselines.forecast import DLinear, _train_torch, _predict
from src.hybrid import coupling
from src.tasks.t2_forecast import run_t2_llm
from src.eval.metrics import mse

OUT = RESULTS / "coupling"; OUT.mkdir(parents=True, exist_ok=True)


def _windows(series, idx, seq_len, pred_len):
    X, Y, ends = [], [], []
    for i in range(0, len(series) - seq_len - pred_len + 1):
        X.append(series[i:i + seq_len])
        Y.append(series[i + seq_len:i + seq_len + pred_len])
        ends.append(i + seq_len)
    return np.array(X), np.array(Y), np.array(ends)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--pred", type=int, default=24)
    ap.add_argument("--n_event", type=int, default=30)
    ap.add_argument("--n_normal", type=int, default=30)
    a = ap.parse_args()

    d = coupling.prepare_uci_with_events(seed=0)
    s, idx, events = d["series"], d["index"], d["events"]
    # standardize by train stats
    n = len(s); tr = int(0.7 * n)
    mean, std = s[:tr].mean(), s[:tr].std() + 1e-9
    sn = ((s - mean) / std).astype(np.float32)

    Xall, Yall, ends = _windows(sn, idx, a.seq, a.pred)
    # train DLinear specialist on train region
    tr_mask = ends < tr
    spec = _train_torch(DLinear(a.seq, a.pred),
                        Xall[tr_mask][:, :, None], Yall[tr_mask][:, :, None],
                        Xall[tr_mask][:, :, None][:500], Yall[tr_mask][:, :, None][:500],
                        epochs=15)

    # test windows; classify event-overlap by horizon dates
    te_idx = np.where(ends >= int(0.8 * n))[0]
    event_days = {e["date"] for e in events}
    def overlaps(i):
        h = idx[ends[i]:ends[i] + a.pred]
        return any(pd.Timestamp(x).strftime("%Y-%m-%d") in event_days for x in h)
    ev_w = [i for i in te_idx if overlaps(i)]
    nm_w = [i for i in te_idx if not overlaps(i)]
    rng = np.random.default_rng(0)
    ev_w = rng.choice(ev_w, min(a.n_event, len(ev_w)), replace=False)
    nm_w = rng.choice(nm_w, min(a.n_normal, len(nm_w)), replace=False)
    print(f"event windows={len(ev_w)} normal windows={len(nm_w)}", flush=True)

    def eval_set(W):
        X = Xall[W][:, :, None]; Y = Yall[W][:, :, None]
        base = _predict(spec, X)                      # specialist-only
        coup = base.copy()
        event_hour = np.zeros((len(W), a.pred), dtype=bool)
        for j, i in enumerate(W):
            hd = idx[ends[i]:ends[i] + a.pred]
            et = coupling._event_text(events, hd)
            mult = coupling.llm_extract_multiplier(a.model, et, hd, a.pred)
            # GATE: only adjust hours the LLM flags as event-affected (|mult-1|>0.05);
            # keep the specialist base elsewhere -> no harm on normal hours.
            flag = np.abs(mult - 1.0) > 0.05
            event_hour[j] = flag
            base_orig = base[j, :, 0] * std + mean
            adj = base_orig.copy(); adj[flag] = base_orig[flag] * mult[flag]
            coup[j, :, 0] = (adj - mean) / std
        spec_mse = mse(Y, base); coup_mse = mse(Y, coup)
        # MSE specifically on event-affected hours (where exogenous info matters)
        eh = event_hour
        if eh.any():
            sm_e = float(np.mean((Y[:, :, 0][eh] - base[:, :, 0][eh]) ** 2))
            cm_e = float(np.mean((Y[:, :, 0][eh] - coup[:, :, 0][eh]) ** 2))
        else:
            sm_e = cm_e = None
        return spec_mse, coup_mse, sm_e, cm_e, float(eh.mean())

    res = {}
    for name, W in [("event", ev_w), ("normal", nm_w)]:
        sm, cm, sm_e, cm_e, ehfrac = eval_set(W)
        res[name] = {"specialist_mse": sm, "coupling_mse": cm,
                     "specialist_mse_eventhours": sm_e, "coupling_mse_eventhours": cm_e,
                     "event_hour_frac": ehfrac, "n": len(W)}
        print(f"{name}: full spec={sm:.4f} coup={cm:.4f} | event-hours spec={sm_e} coup={cm_e} "
              f"(flagged {ehfrac:.0%})", flush=True)

    (OUT / f"coupling_{a.model.replace(':','_')}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n" + "=" * 56 + "\nCOUPLING VERDICT\n" + "=" * 56)
    e = res["event"]; nrm = res["normal"]
    print(f"EVENT-HOURS  : specialist {e['specialist_mse_eventhours']} -> coupling {e['coupling_mse_eventhours']} "
          f"({'IMPROVED' if (e['coupling_mse_eventhours'] or 9) < (e['specialist_mse_eventhours'] or 0) else 'no gain'})")
    print(f"EVENT windows (full): specialist {e['specialist_mse']:.4f} -> coupling {e['coupling_mse']:.4f}")
    print(f"NORMAL windows: specialist {nrm['specialist_mse']:.4f} -> coupling {nrm['coupling_mse']:.4f} "
          f"({'no harm' if nrm['coupling_mse'] <= nrm['specialist_mse']*1.02 else 'HARM'})")


if __name__ == "__main__":
    main()
