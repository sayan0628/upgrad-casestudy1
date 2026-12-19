"""Metric functions. Pure and small so they can be unit-tested by hand."""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """relevant items in the top-k divided by k."""
    if k <= 0:
        raise ValueError("k must be positive")
    hits = sum(1 for d in list(retrieved)[:k] if d in relevant)
    return hits / k


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """relevant items in the top-k divided by the total number of relevant items."""
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    hits = sum(1 for d in list(retrieved)[:k] if d in relevant)
    return hits / len(relevant)


def percentile(values: Iterable[float], pct: float) -> float:
    """Nearest-rank percentile (pct in 0..100)."""
    xs = sorted(values)
    if not xs:
        raise ValueError("no values")
    rank = max(1, math.ceil(pct / 100 * len(xs)))
    return xs[rank - 1]


def rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def hallucination_rate(unsupported: int, total: int) -> float | None:
    return rate(unsupported, total)


def deflection_rate(resolved: int, eligible: int) -> float | None:
    """resolved by the assistant (answered with a correct citation, no escalation) / eligible queries."""
    return rate(resolved, eligible)


def balanced_accuracy(tp: int, fn: int, tn: int, fp: int) -> float | None:
    """(sensitivity + specificity) / 2. Used to choose the confidence threshold."""
    pos, neg = tp + fn, tn + fp
    if pos == 0 or neg == 0:
        return None
    return (tp / pos + tn / neg) / 2
