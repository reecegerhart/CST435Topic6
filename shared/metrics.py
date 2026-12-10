"""Task-appropriate metrics + bootstrap confidence intervals (numpy only).

Headline metric: macro-F1 (every class counts equally). Secondary: accuracy.
Uncertainty: percentile bootstrap over the evaluation examples (95% by default).
Improvement over the baseline: PAIRED bootstrap -- the same resampled examples are
scored for both models, so the CI on the difference reflects the paired structure.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


def _confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    idx = y_true * n_classes + y_pred
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def accuracy(y_true, y_pred, n_classes: Optional[int] = None) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if y_true.size else 0.0


def macro_f1(y_true, y_pred, n_classes: Optional[int] = None) -> float:
    """Unweighted mean of per-class F1. A class with no support and no predictions scores 0."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    k = n_classes or int(max(y_true.max(), y_pred.max()) + 1)
    cm = _confusion(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    precision_den = cm.sum(axis=0).astype(float)
    recall_den = cm.sum(axis=1).astype(float)
    denom = precision_den + recall_den
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def bootstrap_ci(
    y_true, y_pred, metric: Callable = macro_f1, n_classes: Optional[int] = None,
    n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> Tuple[float, float, float]:
    """(point estimate, ci_low, ci_high) with a percentile bootstrap."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        stats[b] = metric(y_true[i], y_pred[i], n_classes)
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y_true, y_pred, n_classes)), float(lo), float(hi)


def paired_delta_ci(
    y_true, pred_a, pred_b, metric: Callable = macro_f1, n_classes: Optional[int] = None,
    n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> Tuple[float, float, float]:
    """Paired bootstrap CI for metric(a) - metric(b) on the SAME examples."""
    y_true = np.asarray(y_true, dtype=int)
    pred_a, pred_b = np.asarray(pred_a, dtype=int), np.asarray(pred_b, dtype=int)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        d[b] = metric(y_true[i], pred_a[i], n_classes) - metric(y_true[i], pred_b[i], n_classes)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    point = metric(y_true, pred_a, n_classes) - metric(y_true, pred_b, n_classes)
    return float(point), float(lo), float(hi)


def intervals_overlap(lo_a: float, hi_a: float, lo_b: float, hi_b: float) -> bool:
    return not (hi_a < lo_b or hi_b < lo_a)
