"""Second method highlight: LLM-as-feature-extractor bidirectional coupling.

A numeric specialist forecasts from history alone, so it cannot anticipate a
one-off FUTURE event (holiday, maintenance, heatwave) described only in text. The
coupling lets the LLM do what it is good at — parse a natural-language event log
into a STRUCTURED per-step exogenous adjustment — which is fed back to the
specialist's forecast. "LLM parses, specialist computes."

To isolate the mechanism on data without native text events, we inject CONTROLLED
events (known numeric effect + a text log entry) into the real UCI load series.
The forecast horizon's event text is the only way to anticipate the deviation, so:
  specialist-only : misses future events
  llm-only        : poor base numerics
  coupling (ours) : specialist base * LLM-extracted multiplier -> recovers events
We report MSE specifically on event-overlapping windows (where exogenous info matters).
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

from ..data.uci import load_uci_hourly
from ..models.client import LLMClient
from ..eval.extract import strip_think

EVENT_TYPES = [
    ("public holiday", -0.30), ("major public holiday", -0.40),
    ("industrial maintenance shutdown", -0.18), ("heatwave (high cooling demand)", 0.22),
    ("cold snap (high heating demand)", 0.18), ("large public event", 0.12),
]


def prepare_uci_with_events(n_events=60, horizon=24, seed=0):
    """Inject controlled day-long events into the real hourly load series.
    Returns dict with series (np), index (DatetimeIndex), and events list."""
    s = load_uci_hourly()
    vals = s.values.astype(float).copy()
    idx = s.index
    rng = np.random.default_rng(seed)
    days = pd.Series(idx.normalize())
    unique_days = days.drop_duplicates().values
    chosen = rng.choice(len(unique_days), size=min(n_events, len(unique_days)), replace=False)
    events = []
    mult = np.ones(len(vals))
    for di in chosen:
        day = unique_days[di]
        etype, eff = EVENT_TYPES[rng.integers(len(EVENT_TYPES))]
        mask = (idx.normalize().values == day)
        mult[mask] *= (1 + eff)
        events.append({"date": pd.Timestamp(day).strftime("%Y-%m-%d"),
                       "type": etype, "effect": eff})
    vals = vals * mult
    return {"series": vals, "index": idx, "events": events, "mult": mult}


def _event_text(events, horizon_dates):
    """Natural-language event log entries (with stated approximate magnitude, as a
    real operator calendar would have) overlapping the horizon. The LLM's job is to
    PARSE this into multipliers (its strength), not to guess magnitudes."""
    days = {pd.Timestamp(d).strftime("%Y-%m-%d") for d in horizon_dates.normalize()}
    lines = []
    for e in events:
        if e["date"] in days:
            pct = int(round(abs(e["effect"]) * 100))
            direction = "lower" if e["effect"] < 0 else "higher"
            lines.append(f"- {e['date']}: {e['type']}; expected demand ~{pct}% {direction} than normal")
    return "\n".join(lines) if lines else "- (no notable events scheduled; demand normal)"


def llm_extract_multiplier(model, event_text, horizon_dates, pred_len):
    """LLM parses the event log into a per-step demand multiplier (~1.0 baseline)."""
    client = LLMClient(model, temperature=0.0, max_tokens=512)
    hrs = [pd.Timestamp(d).strftime("%m-%d %H:00") for d in horizon_dates]
    sys = ("You convert a power-demand event log into numeric multipliers. Output "
           "ONLY a comma-separated list of multipliers (around 1.0; e.g. 0.7 means "
           "30% lower demand) — one per listed hour, no words.")
    prompt = (f"Event log for the horizon:\n{event_text}\n\n"
              f"Horizon hours ({pred_len}): {', '.join(hrs)}\n"
              f"Give {pred_len} demand multipliers.")
    txt = strip_think(client.chat(prompt, system=sys).get("text", ""))
    nums = re.findall(r"\d+\.?\d*", txt.replace(",", " "))
    m = [float(x) for x in nums][:pred_len]
    if len(m) < pred_len:
        m = m + [1.0] * (pred_len - len(m))
    return np.clip(np.array(m), 0.3, 2.0)
