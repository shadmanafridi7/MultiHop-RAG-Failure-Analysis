"""Metric definitions (also documented in the README and the report)."""
from __future__ import annotations

import math
import random
import re
import string

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def covered_fraction(evidence: dict, chunks: list[dict]) -> float:
    """Share of the evidence sentence's characters present in the union of the
    retrieved chunks that come from the same document."""
    start, end = evidence["start"], evidence["end"]
    pieces = sorted(
        (max(c["start"], start), min(c["end"], end))
        for c in chunks
        if c["doc_id"] == evidence["doc_id"] and c["start"] < end and c["end"] > start
    )
    covered, reach = 0, start
    for s, e in pieces:
        if e > reach:
            covered += e - max(s, reach)
            reach = e
    return covered / (end - start)


def evidence_hits(evidence: list[dict], chunks: list[dict], threshold: float) -> list[bool]:
    return [covered_fraction(e, chunks) >= threshold - 1e-9 for e in evidence]


def recall_and_completeness(hits: list[bool]) -> tuple[float, bool]:
    if not hits:
        raise ValueError("retrieval metrics are undefined for questions without evidence")
    return sum(hits) / len(hits), all(hits)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

AFFIRMATIVE = frozenset({
    "yes", "true", "consistent", "consistently", "consistency", "agree", "agreement",
    "align", "aligned", "similar", "same",
})
NEGATIVE = frozenset({
    "no", "false", "inconsistent", "disagree", "disagreement", "different", "contradictory",
})

GENERIC_SUFFIXES = frozenset({"football club", "fc", "cricket team", "team", "inc", "company", "corporation"})

_ABSTAIN_PATTERNS = re.compile(
    r"insufficient information|not enough information|do(es)? not (contain|provide|mention|include|specify)"
    r"|cannot (be )?(answer|determin)|can't (answer|determine)|no (relevant )?information"
    r"|not (mentioned|provided|specified|stated)",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("-", " ")
    text = re.sub(r"'s\b", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation + "“”‘"))
    return " ".join(t for t in text.split() if t not in {"a", "an", "the"})


_YES_NO_LEAD = re.compile(r"^\s*(yes|no)\s*([,.;:]|$)", re.IGNORECASE)


def is_abstention(answer: str) -> bool:
    """True when the answer declines to answer. An answer that leads with a clear
    "Yes," / "No." counts as an answer even if it goes on to mention missing detail."""
    return not _YES_NO_LEAD.match(answer) and bool(_ABSTAIN_PATTERNS.search(answer))


def clean_prediction(answer: str) -> str:
    """First non-empty line, without a leading 'Answer:' label."""
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    return re.sub(r"^(final )?answer\s*(is)?\s*[:\-]\s*", "", first, flags=re.IGNORECASE)


def polarity(token: str) -> str | None:
    if token in AFFIRMATIVE:
        return "affirmative"
    if token in NEGATIVE:
        return "negative"
    return None


def _contains(haystack: list[str], needle: list[str]) -> bool:
    n = len(needle)
    return any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def answer_correct(prediction: str, gold: str) -> bool:
    """Strict normalised match.

    * Unanswerable gold ("Insufficient information."): the system must abstain.
    * Yes/No-style gold: the first word of the answer must have the same polarity.
    * Other gold (names, short phrases): exact match; or the gold phrase appears in an
      answer of at most (gold length + 8) words; or the answer is the final word(s)
      of the gold name (for example a surname only).
    """
    pred_text = clean_prediction(prediction)
    gold_norm = normalize(gold)
    if gold_norm == "insufficient information":
        return is_abstention(pred_text)
    if is_abstention(pred_text):
        return False
    pred = normalize(pred_text).split()
    target = gold_norm.split()
    if not pred:
        return False
    if pred == target:
        return True
    if len(target) == 1 and polarity(target[0]):
        return polarity(pred[0]) == polarity(target[0])
    if len(pred) <= len(target) + 8 and _contains(pred, target):
        return True
    if len(target) > 1 and len(pred) < len(target):
        if pred == target[-len(pred):]:
            return len(pred[-1]) > 3
        # The gold name minus a generic organisation suffix ("Everton Football Club").
        if pred == target[:len(pred)] and " ".join(target[len(pred):]) in GENERIC_SUFFIXES:
            return True
    return False


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------

def bootstrap_diff_ci(a: list[float], b: list[float], samples: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) over paired questions with a 95% percentile bootstrap interval."""
    import numpy as np

    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(samples, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def mcnemar_exact(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """(gained, lost, two-sided exact p-value) for paired binary outcomes."""
    gained = sum((not x) and y for x, y in zip(a, b))
    lost = sum(x and (not y) for x, y in zip(a, b))
    n = gained + lost
    if n == 0:
        return gained, lost, 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return gained, lost, min(1.0, 2 * tail)
