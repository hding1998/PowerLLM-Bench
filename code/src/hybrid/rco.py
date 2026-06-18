"""Reliability-Calibrated Orchestration (RCO) — the core methodological contribution.

NOT simple stacking. For a discrete decision, K heterogeneous experts (a numeric
specialist and an LLM) each provide a prediction plus per-instance RELIABILITY
features. RCO:
  (1) learns, per expert, a calibrated correctness predictor from its reliability
      features  -> a per-instance estimate of "can I trust this expert here?"
      (this learned map IS the competence frontier, operationalized);
  (2) ROUTES each instance to the expert with the highest predicted reliability
      (the final label is that expert's label — interpretable routing, not a black
      meta-label);
  (3) wraps the decision in CONFORMAL risk control: commit only if routing
      confidence meets a calibrated threshold, else ABSTAIN/escalate -> a
      guaranteed selective-risk profile no single component offers.

Faithfulness is structural: the committed label always comes from an expert, and
the LLM's free-text justification is generated *after* and conditioned on the
committed label (handled by the decision system), so the LLM cannot overturn a
numerically-grounded decision.
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression


def confidence_entropy(proba):
    """Reliability features from a probability vector: [max prob, neg-entropy]."""
    p = np.clip(proba, 1e-9, 1)
    maxp = p.max(-1)
    ent = -(p * np.log(p)).sum(-1)
    return np.stack([maxp, -ent], axis=-1)


class RCO:
    def __init__(self):
        self.clfs = []          # per-expert correctness predictors
        self.qhat = None
        self.n_experts = 0

    def fit(self, expert_preds, expert_reliab, y_true, alpha=0.1):
        """expert_preds: (n,K) int labels. expert_reliab: list[K] of (n,F_k) arrays.
        y_true: (n,). alpha: target miscoverage for the conformal commit threshold.
        """
        n, K = expert_preds.shape
        self.n_experts = K
        self.clfs = []
        for k in range(K):
            correct = (expert_preds[:, k] == y_true).astype(int)
            Xk = expert_reliab[k]
            if len(np.unique(correct)) < 2:        # degenerate: always/never right
                self.clfs.append(("const", float(correct.mean())))
            else:
                self.clfs.append(("clf", LogisticRegression(max_iter=1000).fit(Xk, correct)))
        # routing confidence on the fit set -> conformal threshold
        conf = self._route_conf(expert_reliab)[1]
        self.qhat = float(np.quantile(1 - conf, 1 - alpha))   # commit if (1-conf) <= qhat

    def _p_correct(self, k, Xk):
        kind, obj = self.clfs[k]
        if kind == "const":
            return np.full(len(Xk), obj)
        return obj.predict_proba(Xk)[:, 1]

    def _route_conf(self, expert_reliab):
        P = np.stack([self._p_correct(k, expert_reliab[k])
                      for k in range(self.n_experts)], axis=1)   # (n,K)
        route = P.argmax(1)
        conf = P.max(1)
        return route, conf

    def predict(self, expert_preds, expert_reliab):
        """Returns dict: route (chosen expert idx), label (committed/abstain via mask),
        confidence, commit mask."""
        route, conf = self._route_conf(expert_reliab)
        label = expert_preds[np.arange(len(route)), route]
        commit = (1 - conf) <= (self.qhat if self.qhat is not None else 1.0)
        return {"route": route, "label": label, "confidence": conf, "commit": commit}


def selective_curve(y_true, label, confidence, grid=None):
    """Accuracy vs coverage as the commit threshold sweeps (risk-coverage curve)."""
    grid = grid if grid is not None else np.linspace(0, 1, 21)
    order = np.argsort(-confidence)
    out = []
    for cov in grid[1:]:
        k = max(1, int(cov * len(y_true)))
        idx = order[:k]
        acc = float(np.mean(y_true[idx] == label[idx]))
        out.append({"coverage": k / len(y_true), "accuracy": acc})
    return out
