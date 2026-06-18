"""Forecasting specialist baselines on standardized windows.

Models:
  - seasonal_naive : repeat last seasonal period (period=24 for hourly)
  - DLinear        : decomposition + linear (Zeng et al. 2023), strong & cheap
  - PatchTST       : compact patch transformer (Nie et al. 2023)

All operate on univariate target windows X:(n,L,1) -> Y:(n,H,1) in z-space.
Metrics (MSE/MAE) are computed in z-space (Informer convention) and also raw.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from ..eval.metrics import mse, mae

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- naive ----------------
def season_period(dataset_name: str) -> int:
    """Daily seasonal period in samples: 96 for 15-min ETTm, else 24 (hourly)."""
    return 96 if dataset_name.startswith("ETTm") else 24


def seasonal_naive(X, H, period=24):
    """X:(n,L,1) -> pred (n,H,1) by repeating last `period` values."""
    L = X.shape[1]
    preds = np.zeros((X.shape[0], H, 1), dtype=np.float32)
    last = X[:, -period:, 0]                       # (n, period)
    for h in range(H):
        preds[:, h, 0] = last[:, h % period]
    return preds


# ---------------- DLinear ----------------
class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len, kernel=25):
        super().__init__()
        self.kernel = kernel
        self.avg = nn.AvgPool1d(kernel, stride=1, padding=0)
        self.lin_trend = nn.Linear(seq_len, pred_len)
        self.lin_season = nn.Linear(seq_len, pred_len)

    def _decomp(self, x):  # x:(B,L)
        pad = self.kernel // 2
        xp = torch.cat([x[:, :1].repeat(1, pad), x, x[:, -1:].repeat(1, pad)], dim=1)
        trend = self.avg(xp.unsqueeze(1)).squeeze(1)
        trend = trend[:, :x.shape[1]]
        season = x - trend
        return season, trend

    def forward(self, x):                          # x:(B,L,1)
        s, t = self._decomp(x[..., 0])
        out = self.lin_season(s) + self.lin_trend(t)
        return out.unsqueeze(-1)                    # (B,H,1)


# ---------------- PatchTST (compact) ----------------
class PatchTST(nn.Module):
    def __init__(self, seq_len, pred_len, patch=16, stride=8, d_model=128,
                 nhead=8, layers=3, dropout=0.1):
        super().__init__()
        self.patch, self.stride = patch, stride
        self.n_patches = (seq_len - patch) // stride + 1
        self.embed = nn.Linear(patch, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                         batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(self.n_patches * d_model, pred_len)

    def forward(self, x):                           # x:(B,L,1)
        b = x.shape[0]
        xp = x[..., 0].unfold(1, self.patch, self.stride)   # (B,n_patches,patch)
        h = self.embed(xp) + self.pos
        h = self.encoder(h).reshape(b, -1)
        return self.head(h).unsqueeze(-1)


def _train_torch(model, Xtr, Ytr, Xva, Yva, epochs=15, bs=256, lr=1e-3):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    tr = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(Ytr)),
                    batch_size=bs, shuffle=True)
    best, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        # val
        model.eval()
        with torch.no_grad():
            pv = model(torch.tensor(Xva).to(DEVICE)).cpu().numpy()
        v = mse(Yva, pv)
        if v < best:
            best, best_state = v, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _predict(model, X, bs=512):
    model.eval()
    outs = []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs]).to(DEVICE)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, 0)


def run_forecast_baselines(make_windows_fn, seq_len, pred_len, period=24,
                           epochs=15, max_test=2000):
    """make_windows_fn(seq_len, pred_len, split) -> dict(X,Y,mean,std,...).
    Returns {model: {mse, mae}} in z-space.
    """
    tr = make_windows_fn(seq_len, pred_len, "train")
    va = make_windows_fn(seq_len, pred_len, "val")
    te = make_windows_fn(seq_len, pred_len, "test")
    Xte, Yte = te["X"], te["Y"]
    if max_test and len(Xte) > max_test:
        idx = np.linspace(0, len(Xte) - 1, max_test).astype(int)
        Xte, Yte = Xte[idx], Yte[idx]

    res = {}
    # naive
    pn = seasonal_naive(Xte, pred_len, period)
    res["seasonal_naive"] = {"mse": mse(Yte, pn), "mae": mae(Yte, pn)}
    # DLinear
    dl = _train_torch(DLinear(seq_len, pred_len), tr["X"], tr["Y"], va["X"], va["Y"],
                      epochs=epochs)
    pd_ = _predict(dl, Xte)
    res["DLinear"] = {"mse": mse(Yte, pd_), "mae": mae(Yte, pd_)}
    # PatchTST
    pt = _train_torch(PatchTST(seq_len, pred_len), tr["X"], tr["Y"], va["X"], va["Y"],
                      epochs=epochs)
    pp = _predict(pt, Xte)
    res["PatchTST"] = {"mse": mse(Yte, pp), "mae": mae(Yte, pp)}
    return res
