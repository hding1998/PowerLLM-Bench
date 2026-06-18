"""Power Quality Disturbance (PQD) .mat loader.

16PQDs_480_NoNoise.mat -> struct SignalsDataBase (1, 7680), each with
fields 'signals' (length-640 waveform) and 'labels' (class-name string).
16 balanced classes x 480 = 7680.
"""
from __future__ import annotations
import numpy as np
import scipy.io as sio
from ..config import PQD_MAT

SIG_LEN = 640
N_CLASSES = 16


def load_pqd():
    """Return X (n,640) float32, y (n,) int, classes (list[str])."""
    m = sio.loadmat(PQD_MAT)
    db = m["SignalsDataBase"][0]
    n = len(db)
    X = np.zeros((n, SIG_LEN), dtype=np.float32)
    labels = []
    for i in range(n):
        X[i] = np.asarray(db[i]["signals"]).ravel().astype(np.float32)
        labels.append(str(np.asarray(db[i]["labels"]).ravel()[0]))
    classes = sorted(set(labels))
    cls2idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls2idx[l] for l in labels], dtype=np.int64)
    return X, y, classes


def split_pqd(test_frac=0.2, seed=42):
    """Stratified train/test split."""
    X, y, classes = load_pqd()
    rng = np.random.default_rng(seed)
    idx_tr, idx_te = [], []
    for c in range(len(classes)):
        ci = np.where(y == c)[0]
        rng.shuffle(ci)
        k = int(len(ci) * (1 - test_frac))
        idx_tr += ci[:k].tolist()
        idx_te += ci[k:].tolist()
    idx_tr, idx_te = np.array(idx_tr), np.array(idx_te)
    rng.shuffle(idx_tr); rng.shuffle(idx_te)
    return (X[idx_tr], y[idx_tr]), (X[idx_te], y[idx_te]), classes


if __name__ == "__main__":
    X, y, classes = load_pqd()
    print("PQD X", X.shape, "y", y.shape, "n_classes", len(classes))
    (Xtr, ytr), (Xte, yte), _ = split_pqd()
    print("train", Xtr.shape, "test", Xte.shape)
