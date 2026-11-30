"""Descriptive coverage–set-size curves for probability thresholds."""
import numpy as np


def threshold_frontier(p: np.ndarray, labels: np.ndarray, nonempty: bool = False) -> dict:
    """Every attainable probability-threshold point; tied candidates enter together.

    This is descriptive evaluation, never a test-label-dependent deploy policy.
    Top1 completion is applied to *every* threshold for the nonempty panel.
    """
    p = np.asarray(p)
    labels = np.asarray(labels)
    if p.ndim != 2 or len(p) == 0 or labels.shape != (len(p),):
        raise ValueError("Incompatible probabilities/labels")
    if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid probabilities")
    if np.any(labels < 0) or np.any(labels >= p.shape[1]):
        raise ValueError("Invalid labels")
    n, k = p.shape
    truth = np.zeros((n, k), dtype=bool)
    truth[np.arange(n), labels] = True
    eligible = np.ones((n, k), dtype=bool)
    base_size = base_true = 0
    if nonempty:
        top = p.argmax(1)
        eligible[np.arange(n), top] = False
        base_size, base_true = n, int((top == labels).sum())
    values, correct = p[eligible], truth[eligible]
    order = np.argsort(-values, kind="stable")
    sorted_values = values[order]
    if len(order):
        ends = np.r_[np.flatnonzero(sorted_values[1:] != sorted_values[:-1]), len(order) - 1]
        count = np.r_[base_size, base_size + ends + 1]
        hit = np.r_[base_true, base_true + np.cumsum(correct[order], dtype=np.int64)[ends]]
        threshold = np.r_[np.nextafter(float(p.max()), np.inf), sorted_values[ends]]
    else:
        count, hit = np.array([base_size]), np.array([base_true])
        threshold = np.array([np.nextafter(float(p.max()), np.inf)])
    return {"ass": count / n, "coverage": hit / n, "threshold": threshold}
