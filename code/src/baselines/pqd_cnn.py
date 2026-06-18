"""PQD classification specialists: 1D DeepCNN (port of the provided Keras
DeepCNN.py architecture, Wang & Chen 2019 style) and a BiLSTM, in PyTorch.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from ..data.pqd_mat import split_pqd
from ..eval.metrics import accuracy, macro_f1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class DeepCNN1D(nn.Module):
    """3 conv-units (32/64/128) x2 + GMP, then dense 256->128->16, per DeepCNN.py."""
    def __init__(self, n_classes=16):
        super().__init__()
        def unit(cin, cout, pool):
            layers = [nn.Conv1d(cin, cout, 3), nn.ReLU(),
                      nn.Conv1d(cout, cout, 3), nn.ReLU()]
            layers += [pool, nn.BatchNorm1d(cout)]
            return nn.Sequential(*layers)
        self.u1 = unit(1, 32, nn.MaxPool1d(3, 1))
        self.u2 = unit(32, 64, nn.MaxPool1d(3, 1))
        self.u3 = unit(64, 128, nn.AdaptiveMaxPool1d(1))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128),
            nn.Linear(128, n_classes))

    def forward(self, x):                  # x:(B,1,L)
        return self.head(self.u3(self.u2(self.u1(x))))


class BiLSTM(nn.Module):
    def __init__(self, n_classes=16, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True,
                            bidirectional=True, dropout=0.1)
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):                  # x:(B,L,1)
        o, _ = self.lstm(x)
        return self.head(o[:, -1])


def _train(model, Xtr, ytr, Xte, yte, is_cnn, epochs=30, bs=128, lr=1e-3):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    # normalize per-signal
    def prep(X):
        Xn = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
        t = torch.tensor(Xn, dtype=torch.float32)
        return t.unsqueeze(1) if is_cnn else t.unsqueeze(-1)
    Xtr_t, Xte_t = prep(Xtr), prep(Xte)
    ds = DataLoader(TensorDataset(Xtr_t, torch.tensor(ytr)), batch_size=bs, shuffle=True)
    for ep in range(epochs):
        model.train()
        for xb, yb in ds:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        logits = []
        for i in range(0, len(Xte_t), 512):
            logits.append(model(Xte_t[i:i+512].to(DEVICE)).cpu())
        pred = torch.cat(logits).argmax(1).numpy()
    return pred


class PQDSpecialist:
    """Trained DeepCNN exposed as an in-loop tool: predict class index for signals."""

    def __init__(self, epochs=30, seed=42):
        (Xtr, ytr), (Xte, yte), classes = split_pqd(seed=seed)
        self.classes = classes
        self.model = DeepCNN1D(len(classes)).to(DEVICE)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        lossf = nn.CrossEntropyLoss()
        def prep(X):
            Xn = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
            return torch.tensor(Xn, dtype=torch.float32).unsqueeze(1)
        ds = DataLoader(TensorDataset(prep(Xtr), torch.tensor(ytr)),
                        batch_size=128, shuffle=True)
        for _ in range(epochs):
            self.model.train()
            for xb, yb in ds:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad(); lossf(self.model(xb), yb).backward(); opt.step()
        self._prep = prep
        self.test = (Xte, yte)

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        t = self._prep(X).to(DEVICE)
        return self.model(t).argmax(1).cpu().numpy()

    @torch.no_grad()
    def predict_proba(self, X):
        """Softmax probabilities (for reliability signals: confidence, entropy)."""
        self.model.eval()
        t = self._prep(X).to(DEVICE)
        return torch.softmax(self.model(t), dim=1).cpu().numpy()


def run_pqd_baselines(epochs=30):
    (Xtr, ytr), (Xte, yte), classes = split_pqd()
    res = {}
    for name, model, is_cnn in [("DeepCNN", DeepCNN1D(len(classes)), True),
                                ("BiLSTM", BiLSTM(len(classes)), False)]:
        pred = _train(model, Xtr, ytr, Xte, yte, is_cnn, epochs=epochs)
        res[name] = {"accuracy": accuracy(yte, pred),
                     "macro_f1": macro_f1(yte, pred, len(classes))}
    return res, classes


if __name__ == "__main__":
    res, classes = run_pqd_baselines(epochs=5)
    print(res)
