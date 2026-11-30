"""Reveal calibration labels while freezing scores and all inference modules.

Only U labels are accepted. T labels cannot enter threshold construction.
"""
from __future__ import annotations

import numpy as np
from .scores import conformal_quantile


def nested_label_subsets(ids, budgets, seed):
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError('Unique calibration IDs required')
    if any(not isinstance(b, (int, np.integer)) or b < 1 or b > len(ids) for b in budgets):
        raise ValueError('Label budgets must be integers in [1,len(U)]')
    canonical = np.argsort(ids, kind='stable')
    permutation = np.random.default_rng(seed).permutation(canonical)
    return {int(b): np.sort(permutation[:b]) for b in budgets}


def calibrate_frozen_scores(scores_u, scores_t, labels_u, indices, nominal):
    u, t = np.asarray(scores_u, float), np.asarray(scores_t, float)
    y, ix = np.asarray(labels_u), np.asarray(indices)
    if u.ndim != 2 or t.ndim != 2 or u.shape[1] != t.shape[1] or not np.isfinite(u).all() or not np.isfinite(t).all():
        raise ValueError('Finite aligned frozen candidate scores required')
    if (y.shape != (len(u),) or not np.issubdtype(y.dtype, np.integer)
        or (y < 0).any() or (y >= u.shape[1]).any()):
        raise ValueError('Only aligned valid calibration labels are accepted')
    if (ix.ndim != 1 or not len(ix) or not np.issubdtype(ix.dtype, np.integer)
        or len(np.unique(ix)) != len(ix) or (ix < 0).any() or (ix >= len(u)).any()):
        raise ValueError('Unique valid calibration subset indices required')
    threshold = conformal_quantile(u[ix, y[ix]], 1-nominal)
    return t <= threshold, threshold


def calibration_metrics(mask, labels, nominal):
    mask, labels = np.asarray(mask, bool), np.asarray(labels)
    if mask.ndim != 2 or not len(mask) or labels.shape != (len(mask),):
        raise ValueError('Aligned nonempty evaluation predictions required')
    hits = mask[np.arange(len(mask)), labels]
    sizes = mask.sum(1)
    coverage = float(hits.mean())
    return dict(samples=len(mask), coverage=coverage, ass=float(sizes.mean()),
        signed_error_pp=100*(coverage-nominal), absolute_error_pp=100*abs(coverage-nominal),
        undercoverage_pp=100*max(0., nominal-coverage),
        empty_rate=float((sizes == 0).mean()), singleton_rate=float((sizes == 1).mean()))
