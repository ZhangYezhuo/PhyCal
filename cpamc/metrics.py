from __future__ import annotations

import numpy as np


def evaluate(sets: np.ndarray, labels: np.ndarray, snrs: np.ndarray, probabilities: np.ndarray,
             family_ids: np.ndarray, alpha: float) -> dict:
    sets = np.asarray(sets, bool)
    labels = np.asarray(labels, np.int64)
    family_ids = np.asarray(family_ids, np.int64)
    n, c = sets.shape
    if n == 0 or labels.shape != (n,) or probabilities.shape != (n, c):
        raise ValueError("Inconsistent evaluation inputs")
    covered = sets[np.arange(n), labels]
    sizes = sets.sum(1)
    top = probabilities.argmax(1)
    family_top, family_true = family_ids[top], family_ids[labels]
    family_count = np.stack([sets[:, family_ids == g].any(1) for g in np.unique(family_ids)], axis=1).sum(1)
    out_count = (sets & (family_ids[None, :] != family_top[:, None])).sum(1)
    class_correct = top == labels
    family_correct = family_top == family_true

    def stats(mask):
        count = int(mask.sum())
        if not count:
            return {"samples": 0, "coverage": None, "ass": None, "anf": None}
        errors = ~class_correct[mask]
        return {"samples": count, "coverage": float(covered[mask].mean()),
                "ass": float(sizes[mask].mean()), "anf": float(family_count[mask].mean()),
                "class_accuracy": float(class_correct[mask].mean()),
                "family_accuracy": float(family_correct[mask].mean()),
                "within_family_error_ratio": float(family_correct[mask][errors].mean()) if errors.any() else None,
                "out_of_family_candidates": float(out_count[mask].mean()),
                "singleton_rate": float((sizes[mask] == 1).mean()),
                "empty_rate": float((sizes[mask] == 0).mean())}

    result = stats(np.ones(n, bool))
    result["alpha"] = float(alpha)
    result["per_class"] = {str(k): stats(labels == k) for k in range(c)}
    result["per_family"] = {str(k): stats(family_true == k) for k in np.unique(family_ids)}
    result["per_snr"] = {str(k): stats(snrs == k) for k in np.unique(snrs)}
    result["per_set_size"] = {str(k): stats(sizes == k) for k in np.unique(sizes)}
    coverages = [row["coverage"] for row in result["per_class"].values() if row["samples"]]
    result["worst_class_undercoverage_gap"] = max(0.0, 1 - alpha - min(coverages))
    return result
