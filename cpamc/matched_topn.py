"""Per-frame cardinality-matched original-classifier baseline.

The baseline inherits A's N(x); it measures label selection conditional on that
budget, not independent budget allocation or an independently calibrated method.
"""
from __future__ import annotations

import numpy as np


def original_ranks(logits):
    logits = np.asarray(logits)
    if logits.ndim != 2 or not len(logits) or not np.isfinite(logits).all():
        raise ValueError('Finite nonempty original classifier logits required')
    order = np.argsort(-logits, axis=1, kind='stable')
    ranks = np.empty(order.shape, np.int32)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(logits.shape[1]), order.shape), axis=1)
    return ranks


def sets_from_ranks(ranks, sizes):
    sizes = np.asarray(sizes)
    if (sizes.shape != (len(ranks),) or not np.issubdtype(sizes.dtype, np.integer)
        or (sizes < 0).any() or (sizes > ranks.shape[1]).any()):
        raise ValueError('One integer size in [0,C] per sample required')
    result = ranks < sizes[:, None]
    np.testing.assert_array_equal(result.sum(1), sizes)
    return result


def matched_topn(logits, sizes):
    return sets_from_ranks(original_ranks(logits), sizes)


def paired_metrics(method_sets, topn_sets, labels):
    a, b = np.asarray(method_sets, bool), np.asarray(topn_sets, bool)
    labels = np.asarray(labels)
    if a.shape != b.shape or labels.shape != (len(a),):
        raise ValueError('Aligned prediction sets and labels required')
    sizes = a.sum(1)
    np.testing.assert_array_equal(sizes, b.sum(1))
    row = np.arange(len(labels))
    hit_a, hit_b = a[row, labels], b[row, labels]
    changed = np.any(a != b, axis=1)
    gain, loss = hit_a & ~hit_b, hit_b & ~hit_a
    delta = float(hit_a.mean()-hit_b.mean())
    np.testing.assert_allclose(delta, (gain.sum()-loss.sum())/len(labels), atol=1e-15)
    return dict(samples=len(labels), ass=float(sizes.mean()), topn_ass=float(b.sum(1).mean()),
        coverage_a=float(hit_a.mean()), coverage_topn=float(hit_b.mean()), coverage_delta_pp=100*delta,
        gained=int(gain.sum()), lost=int(loss.sum()), changed=int(changed.sum()),
        changed_fraction=float(changed.mean()),
        coverage_a_changed=float(hit_a[changed].mean()) if changed.any() else None,
        coverage_topn_changed=float(hit_b[changed].mean()) if changed.any() else None,
        replaced_labels_per_sample=float((a & ~b).sum()/len(labels)),
        empty_rate=float((sizes == 0).mean()))
