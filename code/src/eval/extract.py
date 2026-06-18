"""Answer extraction helpers shared across tasks (handles reasoning <think> tags)."""
from __future__ import annotations
import re

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove reasoning traces so we score the final answer only."""
    t = THINK_RE.sub("", text)
    # also drop an unclosed leading <think> ... (truncated reasoning)
    if "<think>" in t.lower():
        t = re.split(r"</?think>", t, flags=re.IGNORECASE)[-1]
    return t.strip()


def extract_mcq_letter(text: str, choices_labels=("A", "B", "C", "D", "E")) -> str | None:
    """Label-set aware: handles letter labels (A-E) AND numeric labels (1-5),
    which both occur in ARC. Matching is restricted to the actual choice labels.
    """
    t = strip_think(text)
    labels = [str(x) for x in choices_labels]
    alt = "|".join(re.escape(l) for l in sorted(labels, key=len, reverse=True))
    # "Answer: B" / "answer - 3" / "(B)"
    m = re.search(rf"answer\s*[:\-]?\s*\(?({alt})\)?", t, re.IGNORECASE)
    if m:
        return _norm_label(m.group(1), labels)
    # standalone label token (first occurrence that is a real choice label)
    m = re.search(rf"(?<![A-Za-z0-9])({alt})(?![A-Za-z0-9])", t)
    if m:
        return _norm_label(m.group(1), labels)
    return None


def _norm_label(found, labels):
    for l in labels:
        if l.upper() == found.upper():
            return l
    return found.upper()


def extract_llmtime_numbers(text: str, n: int):
    """Parse LLMTime digit-spaced output robustly, e.g. '5 3 . 2 , 4 1 . 0'
    -> [53.2, 41.0]. Values are comma-separated; within a value characters are
    space-separated. Robust to the model dropping commas or emitting whole-number
    tokens; absurd values (from ambiguous un-delimited runs) are discarded.
    """
    t = strip_think(text).replace(",", " , ")
    vals, cur = [], ""

    def flush():
        nonlocal cur
        if cur not in ("", "-", "."):
            try:
                vals.append(float(cur))
            except ValueError:
                pass
        cur = ""

    for tok in t.split():
        if tok == ",":
            flush()
        elif re.fullmatch(r"[-\d.]", tok):          # single char of a spaced number
            cur += tok
        elif re.fullmatch(r"-?\d+\.?\d*", tok):     # a full (un-spaced) number token
            flush()
            try:
                vals.append(float(tok))
            except ValueError:
                pass
        else:
            flush()
    flush()
    vals = [v for v in vals if abs(v) < 1e6]         # drop absurd merged runs
    if not vals:
        return None
    return vals[-n:] if len(vals) >= n else vals


def extract_yes_no(text: str) -> str | None:
    t = strip_think(text).lower()
    m = re.search(r"\b(yes|no|true|false)\b", t)
    if not m:
        return None
    w = m.group(1)
    return "Yes" if w in ("yes", "true") else "No"


def extract_number_list(text: str, n: int):
    """Pull the last n numbers from text (for numeric forecasting outputs)."""
    t = strip_think(text)
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", t.replace(",", " "))
    vals = []
    for x in nums:
        try:
            vals.append(float(x))
        except ValueError:
            pass
    if len(vals) >= n:
        return vals[-n:]
    return vals if vals else None
