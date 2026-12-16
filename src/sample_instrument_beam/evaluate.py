"""Scoring helpers matching the official ``score_origin.py`` (macro-F1 x 100, averaged with the contested subset)."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

ORIGINS = ("sample", "instrument", "beam")
CONTESTED = ("gr", "bio")


def macro_f1(truth: Sequence[str], pred: Sequence[str]) -> float:
    f = []
    for o in ORIGINS:
        tp = sum(t == o and p == o for t, p in zip(truth, pred))
        fp = sum(t != o and p == o for t, p in zip(truth, pred))
        fn = sum(t == o and p != o for t, p in zip(truth, pred))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return 100 * sum(f) / len(f)


def challenge_score(truth: Sequence[str], pred: Sequence[str], specimen: Sequence[str]) -> dict:
    """``all``, ``contested`` and ``final`` exactly as the organizers compute them."""
    hard = [i for i, s in enumerate(specimen) if s in CONTESTED]
    a = macro_f1(truth, pred)
    b = macro_f1([truth[i] for i in hard], [pred[i] for i in hard])
    return {"all": round(a, 1), "contested": round(b, 1), "final": round((a + b) / 2, 1), "cases": len(truth)}


def confusion(truth: Iterable[str], pred: Iterable[str]) -> np.ndarray:
    """Rows: true origin, columns: predicted origin, in ``ORIGINS`` order."""
    m = np.zeros((3, 3), int)
    for t, p in zip(truth, pred):
        m[ORIGINS.index(t), ORIGINS.index(p)] += 1
    return m


def per_class(truth: Sequence[str], pred: Sequence[str]) -> dict:
    out = {}
    for o in ORIGINS:
        tp = sum(t == o and p == o for t, p in zip(truth, pred))
        fp = sum(t != o and p == o for t, p in zip(truth, pred))
        fn = sum(t == o and p != o for t, p in zip(truth, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[o] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    return out


def bootstrap_score(truth, pred, specimen, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval of the final score over cases (resampled with replacement)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(truth))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        t = [truth[i] for i in s]
        p = [pred[i] for i in s]
        sp = [specimen[i] for i in s]
        if not any(x in CONTESTED for x in sp):
            continue
        vals.append(challenge_score(t, p, sp)["final"])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
