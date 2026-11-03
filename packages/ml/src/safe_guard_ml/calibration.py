"""Probability calibration with temperature scaling (task M2-11).

``p = sigmoid(logit / T)``. ``T`` is fitted on the validation windows by minimising the
weighted negative log-likelihood (1-D search over ``log T``).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Arr = npt.NDArray[np.float64]


def sigmoid(x: npt.ArrayLike) -> Arr:
    z = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def nll(logits: Arr, y: Arr, w: Arr, temperature: float) -> float:
    p = np.clip(sigmoid(logits / temperature), 1e-7, 1 - 1e-7)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float((loss * w).sum() / max(w.sum(), 1e-12))


def fit_temperature(
    logits: npt.ArrayLike, labels: npt.ArrayLike, weights: npt.ArrayLike | None = None
) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0 or len(np.unique(y[w > 0])) < 2:
        return 1.0
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 241))
    losses = [nll(z, y, w, float(t)) for t in grid]
    best = int(np.argmin(losses))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    for _ in range(40):  # golden-section refinement in log space
        a, b = np.log(lo), np.log(hi)
        m1, m2 = a + (b - a) * 0.382, a + (b - a) * 0.618
        if nll(z, y, w, float(np.exp(m1))) < nll(z, y, w, float(np.exp(m2))):
            hi = np.exp(m2)
        else:
            lo = np.exp(m1)
    return float(np.sqrt(lo * hi))


def expected_calibration_error(
    probs: npt.ArrayLike,
    labels: npt.ArrayLike,
    weights: npt.ArrayLike | None = None,
    bins: int = 10,
) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64)
    total = w.sum()
    if total <= 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = (idx == b) & (w > 0)
        if m.any():
            wb = w[m].sum()
            ece += (
                wb / total * abs(float((p[m] * w[m]).sum() / wb) - float((y[m] * w[m]).sum() / wb))
            )
    return ece


def average_precision(
    scores: npt.ArrayLike, labels: npt.ArrayLike, weights: npt.ArrayLike | None = None
) -> float:
    """Area under the precision-recall curve (step-wise, as in scikit-learn); samples with
    weight 0 are left out."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if weights is not None:
        keep = np.asarray(weights) > 0
        s, y = s[keep], y[keep]
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    # group ties: evaluate precision/recall at the last index of each distinct score
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = (distinct + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / n_pos
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))
