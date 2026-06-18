"""Phase-1 data sanity checks (plan verification section). Run from repo root:
    python -m scripts.check_data
"""
from __future__ import annotations
import sys
from src.data import ett, uci, pqd_mat, elecbench, hf


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    return cond


def main():
    ok = True

    # ETT: ETTh1 should have 17420 data rows (+header) x 8 cols
    df = ett.load_ett("ETTh1")
    ok &= check("ETTh1 rows==17420", df.shape[0] == 17420, f"got {df.shape[0]}")
    ok &= check("ETTh1 cols==8", df.shape[1] == 8, f"got {df.shape[1]}")
    for n in ett.ETT_FILES:
        d = ett.load_ett(n)
        print(f"      {n}: {d.shape}")

    # UCI: ~2.07M raw rows
    raw = uci.load_uci_raw()
    ok &= check("UCI raw rows ~2.07M", abs(raw.shape[0] - 2_075_259) < 5,
                f"got {raw.shape[0]}")

    # PQD: 7680 signals, 16 classes, len 640
    X, y, classes = pqd_mat.load_pqd()
    ok &= check("PQD n==7680", X.shape[0] == 7680, f"got {X.shape[0]}")
    ok &= check("PQD len==640", X.shape[1] == 640, f"got {X.shape[1]}")
    ok &= check("PQD classes==16", len(classes) == 16, f"got {len(classes)}")

    # ElecBench: 288 items x 24 metrics
    items = elecbench.load_elecbench()
    metrics = set(i["metric"] for i in items)
    ok &= check("ElecBench items==288", len(items) == 288, f"got {len(items)}")
    ok &= check("ElecBench metrics==24", len(metrics) == 24, f"got {len(metrics)}")

    # HF: per-file counts
    for name in hf.HF_FILES:
        its = hf.load_hf(name)
        exp = hf.EXPECTED_COUNTS[name]
        ok &= check(f"HF {name}=={exp}", len(its) == exp, f"got {len(its)}")

    print("\n=== ALL PASS ===" if ok else "\n=== SOME FAILED ===")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
