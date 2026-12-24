"""Sentence-level bootstrap confidence intervals and paired comparisons (stdlib only).

Micro-averaged P/R/F1 are recomputed on resamples of the SENTENCES (with replacement), the usual way to quantify test-set
uncertainty for NER. A paired bootstrap uses the same resamples for two systems, so the CI of their difference is meaningful.
"""
from __future__ import annotations

import random

from .data import Sentence, Span
from .evaluation import _overlap, canonicalize


def sentence_counts(gold: list[Sentence], pred: dict[str, list[Span]], mode: str = "strict") -> list[tuple[int, int, int, int]]:
    """Per sentence: (correct predictions, predictions, recalled gold, gold) under the matching mode."""
    if mode == "canonical":
        gold, pred = canonicalize(gold, pred)
        mode = "strict"
    match = (lambda a, b: a == b) if mode == "strict" else _overlap
    rows = []
    for s in gold:
        g, p = s.spans, pred.get(s.id, [])
        rows.append((sum(any(match(x, y) for y in g) for x in p), len(p), sum(any(match(y, x) for x in p) for y in g), len(g)))
    return rows


def _prf(tp_p: int, n_p: int, tp_g: int, n_g: int) -> tuple[float, float, float]:
    p = tp_p / n_p if n_p else 0.0
    r = tp_g / n_g if n_g else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _resamples(rows: list, n: int, seed: int):
    """Yield per-resample sums over len(rows) draws with replacement. Rows with no gold and no predictions are no-ops and are skipped."""
    active = [r for r in rows if any(r)]
    m, total = len(active), len(rows)
    rng = random.Random(seed)
    for _ in range(n):
        sums = [0, 0, 0, 0]
        for _ in range(total):
            i = rng.randrange(total)
            if i < m:
                for j, v in enumerate(active[i]):
                    sums[j] += v
        yield sums


def bootstrap_ci(gold, pred, mode="strict", n=1000, seed=0) -> dict:
    rows = sentence_counts(gold, pred, mode)
    point = _prf(*(sum(r[j] for r in rows) for j in range(4)))
    draws = [_prf(*s) for s in _resamples(rows, n, seed)]
    out = {}
    for j, name in enumerate(("precision", "recall", "f1")):
        xs = sorted(d[j] for d in draws)
        out[name] = {"point": point[j], "lo": xs[int(0.025 * n)], "hi": xs[int(0.975 * n) - 1]}
    return out


def paired_bootstrap(gold, pred_a, pred_b, mode="strict", n=1000, seed=0) -> dict:
    """F1(A) - F1(B) with a 95% CI and the share of resamples in which A is not better than B (one-sided 'p')."""
    ra, rb = sentence_counts(gold, pred_a, mode), sentence_counts(gold, pred_b, mode)
    both = [a + b for a, b in zip(ra, rb)]              # 8 numbers per sentence; split again after resampling
    point = _prf(*(sum(r[j] for r in ra) for j in range(4)))[2] - _prf(*(sum(r[j] for r in rb) for j in range(4)))[2]
    active = [r for r in both if any(r)]
    m, total, rng = len(active), len(both), random.Random(seed)
    diffs = []
    for _ in range(n):
        sums = [0] * 8
        for _ in range(total):
            i = rng.randrange(total)
            if i < m:
                for j, v in enumerate(active[i]):
                    sums[j] += v
        diffs.append(_prf(*sums[:4])[2] - _prf(*sums[4:])[2])
    diffs.sort()
    return {"diff": point, "lo": diffs[int(0.025 * n)], "hi": diffs[int(0.975 * n) - 1], "p_not_better": sum(d <= 0 for d in diffs) / n}
