"""Scores for the two benchmarks, computed the way each dataset's paper does.

PrivacyQA (EMNLP 2019) scores the set of policy sentences a system picks as
evidence. Each test question has evidence sets from several experts. A
prediction is scored against every subset of experts that leaves one out,
using its best match in each subset, and those scores are averaged. Experts
are scored the same way, each against the others, so the system's number and
the human number can be compared directly. Two conventions match the paper's
published numbers: a tie between experts goes to the first one, and the F1
reported is the harmonic mean of the averaged precision and recall. With them
the released test file gives the paper's human row (68.8 / 69.0 / 68.9) exactly.

RAGTruth (ACL 2024) labels the made-up parts of model responses. At the
response level, a response counts as hallucinated if it has any labelled
span. At the span level, the characters a system flags are compared with the
labelled characters, pooled over all responses.

All scores are fractions from 0 to 1; reports multiply by 100.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")

BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261224


@dataclass(frozen=True)
class PRF:
    precision: float
    recall: float
    f1: float

    def as_percent(self) -> dict[str, float]:
        return {"precision": round(100 * self.precision, 1), "recall": round(100 * self.recall, 1),
                "f1": round(100 * self.f1, 1)}


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def set_prf(predicted: frozenset, reference: frozenset) -> PRF:
    """Overlap between two evidence sets. Both empty is a full match; one empty is no match."""
    if not predicted and not reference:
        return PRF(1.0, 1.0, 1.0)
    overlap = len(predicted & reference)
    if not overlap:
        return PRF(0.0, 0.0, 0.0)
    p, r = overlap / len(predicted), overlap / len(reference)
    return PRF(p, r, _f1(p, r))


def best_match(predicted: frozenset, references: Sequence[frozenset]) -> PRF:
    """The score against the reference it matches best by F1. On a tie, the first of them, as the paper does."""
    if not references:
        raise ValueError("no references to score against")
    return max((set_prf(predicted, ref) for ref in references), key=lambda s: s.f1)  # max keeps the first of equals


def mean_prf(scores: Sequence[PRF]) -> PRF:
    if not scores:
        raise ValueError("nothing to average")
    n = len(scores)
    return PRF(sum(s.precision for s in scores) / n, sum(s.recall for s in scores) / n, sum(s.f1 for s in scores) / n)


def macro_prf(scores: Sequence[PRF]) -> PRF:
    """Precision and recall averaged over items, and the F1 of those two averages: PrivacyQA's reported numbers."""
    mean = mean_prf(scores)
    return PRF(mean.precision, mean.recall, _f1(mean.precision, mean.recall))


def score_against_experts(predicted: frozenset, references: Sequence[frozenset]) -> PRF:
    """PrivacyQA's score for one question: the average best match over every leave-one-out subset.

    With a single reference (the training split) it is simply the score against it.
    """
    if len(references) < 2:
        return best_match(predicted, references)
    return mean_prf([best_match(predicted, list(references[:i]) + list(references[i + 1:]))
                     for i in range(len(references))])


def expert_agreement(references: Sequence[frozenset]) -> PRF | None:
    """How well the experts agree on one question: each scored against the others. None with fewer than two."""
    if len(references) < 2:
        return None
    return mean_prf([best_match(references[i], list(references[:i]) + list(references[i + 1:]))
                     for i in range(len(references))])


UNANSWERABLE_RULES: dict[str, Callable[[Sequence[frozenset]], bool]] = {
    "majority": lambda refs: 2 * sum(1 for r in refs if not r) > len(refs),
    "all": lambda refs: all(not r for r in refs),
    "any": lambda refs: any(not r for r in refs),
}
"""Ways to call a question unanswerable from its experts' evidence sets."""


@dataclass(frozen=True)
class Counts:
    """A confusion matrix for one positive class."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def prf(self) -> PRF:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        return PRF(p, r, _f1(p, r))

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0


def confusion(gold: Sequence[bool], predicted: Sequence[bool]) -> Counts:
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted lengths differ")
    tp = sum(1 for g, p in zip(gold, predicted) if g and p)
    fp = sum(1 for g, p in zip(gold, predicted) if not g and p)
    fn = sum(1 for g, p in zip(gold, predicted) if g and not p)
    return Counts(tp, fp, fn, len(gold) - tp - fp - fn)


def merge_spans(spans: Iterable[tuple[int, int]], length: int) -> list[tuple[int, int]]:
    """Clip spans to [0, length), drop empty ones, and merge any that overlap or touch."""
    clipped = sorted((max(0, s), min(length, e)) for s, e in spans if min(length, e) > max(0, s))
    merged: list[tuple[int, int]] = []
    for start, end in clipped:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def span_counts(predicted: Iterable[tuple[int, int]], gold: Iterable[tuple[int, int]], length: int) -> tuple[int, int, int]:
    """(overlapping, predicted, gold) character counts for one response."""
    pred, true = merge_spans(predicted, length), merge_spans(gold, length)
    overlap, i, j = 0, 0, 0
    while i < len(pred) and j < len(true):
        lo, hi = max(pred[i][0], true[j][0]), min(pred[i][1], true[j][1])
        overlap += max(0, hi - lo)
        if pred[i][1] < true[j][1]:
            i += 1
        else:
            j += 1
    return overlap, sum(e - s for s, e in pred), sum(e - s for s, e in true)


def pooled_span_prf(rows: Iterable[tuple[int, int, int]]) -> PRF:
    """Character-level scores pooled over responses, from span_counts rows."""
    overlap = predicted = gold = 0
    for o, p, g in rows:
        overlap, predicted, gold = overlap + o, predicted + p, gold + g
    p = overlap / predicted if predicted else 0.0
    r = overlap / gold if gold else 0.0
    return PRF(p, r, _f1(p, r))


def bootstrap_ci(
    items: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """A percentile bootstrap interval for statistic(items), resampling items with replacement."""
    if not items:
        raise ValueError("nothing to resample")
    rng = random.Random(seed)
    n = len(items)
    stats = sorted(statistic([items[rng.randrange(n)] for _ in range(n)]) for _ in range(samples))
    alpha = 1 - level
    return stats[math.floor(alpha / 2 * samples)], stats[math.ceil((1 - alpha / 2) * samples) - 1]
