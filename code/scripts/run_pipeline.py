"""Master autonomous pipeline: runs the full PowerLLM-Bench study end-to-end as a
single long-lived process. Resumable (stage markers), error-tolerant (a failed
stage is logged and skipped), regenerates figures after every stage.

Stages: P0 frontier -> RCO mixed (3 seeds) -> RCO PQD conformal -> conditional
loop (E4) -> coupling -> robustness -> T1 full top-up -> judge agreement -> figures.

Run:  PYTHONIOENCODING=utf-8 python -u -m scripts.run_pipeline
Cron self-heals it: if the process dies it is restarted and resumes.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time

from src.config import RESULTS

os.environ["PYTHONIOENCODING"] = "utf-8"
PY = [sys.executable, "-u", "-m"]
STATE = RESULTS / "pipeline_state.json"
STAGE_TIMEOUT = 39600          # 11h per stage cap (frontier is the long one)

STAGES = [
    ("frontier",     PY + ["scripts.run_frontier"]),
    ("rco_mixed_s0", PY + ["scripts.run_rco_mixed", "--model", "qwen2.5:3b", "--seed", "0"]),
    ("rco_mixed_s1", PY + ["scripts.run_rco_mixed", "--model", "qwen2.5:3b", "--seed", "1"]),
    ("rco_mixed_s2", PY + ["scripts.run_rco_mixed", "--model", "qwen2.5:3b", "--seed", "2"]),
    ("rco_pqd",      PY + ["scripts.run_rco", "--model", "qwen2.5:3b", "--n", "160"]),
    ("loop_e4",      PY + ["scripts.run_e4_confirm", "--model", "qwen2.5:3b",
                           "--critic", "qwen2.5:14b", "--n_items", "24", "--n_win", "40"]),
    ("coupling",     PY + ["scripts.run_coupling", "--model", "qwen2.5:3b"]),
    ("robustness",   PY + ["scripts.run_robustness"]),
    ("t1_topup",     PY + ["scripts.run_t1_full_topup"]),
    ("judge_agree",  PY + ["scripts.run_judge_agreement"]),
    # --- hardening round (reviewer-proofing); auto-chains after core ---
    ("hard_confusion",   PY + ["scripts.run_hardening", "--part", "confusion"]),
    ("hard_horizons",    PY + ["scripts.run_hardening", "--part", "horizons"]),
    ("hard_ettall",      PY + ["scripts.run_hardening", "--part", "ettall"]),
    ("hard_rcoablation", PY + ["scripts.run_hardening", "--part", "rcoablation"]),
    ("hard_cascade",     PY + ["scripts.run_cascade"]),
    ("hard_promptaxis",  PY + ["scripts.run_hardening", "--part", "promptaxis"]),
    ("hard_cloudfull",   PY + ["scripts.run_hardening", "--part", "cloudfull"]),
]


def load():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"done": []}


def save(s):
    STATE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def figures():
    try:
        subprocess.run([sys.executable, "-m", "scripts.make_figures"], timeout=600)
    except Exception as e:  # noqa: BLE001
        print(f"[figures] err: {e}", flush=True)


def main():
    s = load()
    print(f"=== PIPELINE START (done so far: {s['done']}) ===", flush=True)
    for name, cmd in STAGES:
        if name in s["done"]:
            print(f"-- skip {name} (done)", flush=True)
            continue
        print(f"\n=== STAGE {name} START @ {time.strftime('%H:%M:%S')} ===", flush=True)
        t = time.time()
        ok = False
        try:
            r = subprocess.run(cmd, timeout=STAGE_TIMEOUT)
            ok = (r.returncode == 0)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] EXC: {e}", flush=True)
        if ok:
            s["done"].append(name); save(s)
            print(f"=== STAGE {name} DONE ({(time.time()-t)/60:.1f} min) ===", flush=True)
        else:
            print(f"=== STAGE {name} FAILED - continuing to next ===", flush=True)
        figures()
    figures()
    print("\n=== PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
