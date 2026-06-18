"""Tools the loop can call.

- SpecialistForecaster: trains a DLinear once, exposes predict() on windows.
- calendar_context: human-readable temporal context for a forecast origin.
- Retriever: lightweight RAG over a power-knowledge corpus (faiss + ollama embed).
"""
from __future__ import annotations
import numpy as np
import requests

from ..config import OLLAMA_HOST, EMBED_MODELS
from ..baselines.forecast import DLinear, _train_torch, _predict


class SpecialistForecaster:
    """DLinear specialist used as an in-loop tool (train once, reuse)."""

    def __init__(self, make_windows_fn, seq_len, pred_len, epochs=20):
        self.seq_len, self.pred_len = seq_len, pred_len
        tr = make_windows_fn(seq_len, pred_len, "train")
        va = make_windows_fn(seq_len, pred_len, "val")
        self.model = _train_torch(DLinear(seq_len, pred_len),
                                  tr["X"], tr["Y"], va["X"], va["Y"], epochs=epochs)

    def predict(self, X):
        """X:(n,seq_len,1) -> (n,pred_len,1) z-space forecast."""
        return _predict(self.model, X)


def calendar_context(timestamps, pred_len, freq_hours=1):
    """Build a short textual context describing the forecast horizon's calendar.
    timestamps: pandas DatetimeIndex aligned with history; we describe the
    *next* pred_len steps (hour-of-day, weekday/weekend, simple holiday flag).
    """
    if timestamps is None or len(timestamps) == 0:
        return ""
    last = timestamps[-1]
    future = [last + (i + 1) * np.timedelta64(freq_hours, "h") for i in range(pred_len)]
    future = [np.datetime64(t) for t in future]
    import pandas as pd
    fts = pd.to_datetime(future)
    hours = fts.hour.tolist()
    weekend = bool(fts[0].weekday() >= 5)
    return (f"Forecast horizon starts at hour {hours[0]:02d}, spans hours "
            f"{hours[0]:02d}-{hours[-1]:02d}; {'weekend' if weekend else 'weekday'}. "
            "Demand typically dips overnight and peaks morning/evening.")


def _embed(texts, model=EMBED_MODELS[0]):
    vecs = []
    for t in texts:
        r = requests.post(f"{OLLAMA_HOST}/api/embeddings",
                          json={"model": model, "prompt": t}, timeout=120)
        r.raise_for_status()
        vecs.append(r.json()["embedding"])
    return np.asarray(vecs, dtype=np.float32)


class Retriever:
    """Tiny faiss retriever over a list of knowledge snippets (H2 / Loop B)."""

    def __init__(self, corpus: list[str], model=EMBED_MODELS[0]):
        import faiss
        self.corpus = corpus
        self.model = model
        emb = _embed(corpus, model)
        emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def retrieve(self, query: str, k: int = 3) -> str:
        q = _embed([query], self.model)
        q /= (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        _, idx = self.index.search(q, k)
        return "\n".join(f"- {self.corpus[i]}" for i in idx[0] if i >= 0)
