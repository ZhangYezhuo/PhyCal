"""Randomized classification scores; smaller means more conforming.

Ranks are one-based. Ties are broken by ascending class index. The same U is
used for every candidate label of one sample and for the paired MA-CS score.
RAPS uses cumulative mass strictly before y + U*p_y + reg*(rank-k)_+.
SAPS uses U*p_max at rank 1, else p_max + (rank-2+U)*weight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, np.float64)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite (N,C) logits, C>=2")
    x = x - x.max(1, keepdims=True)
    x = np.exp(x)
    return x / x.sum(1, keepdims=True)


def sample_uniforms(ids: np.ndarray, seed: int) -> np.ndarray:
    """SplitMix64 keyed by stable sample ID; independent of labels and batching."""
    x = np.asarray(ids, dtype=np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B1)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / (2 ** 53)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    values = np.asarray(scores, np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Need a nonempty finite calibration score vector")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    k = int(np.ceil((len(values) + 1) * (1 - alpha)))
    return float(np.partition(values, k - 1)[k - 1]) if k <= len(values) else float("inf")


@dataclass(frozen=True)
class ScoreParameters:
    method: str
    regularization: float = 0.0
    k: int = 1
    weight: float = 0.1


class ScoreContext:
    def __init__(self, probabilities: np.ndarray, uniforms: np.ndarray):
        p = np.asarray(probabilities, np.float64)
        u = np.asarray(uniforms, np.float64)
        if p.ndim != 2 or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(1), 1):
            raise ValueError("Invalid probabilities")
        if u.shape != (len(p),) or np.any(u < 0) or np.any(u > 1) or not np.isfinite(u).all():
            raise ValueError("Uniforms must be in [0,1], one per sample")
        self.p = p
        self.u = u[:, None]
        self.order = np.argsort(-p, axis=1, kind="stable")
        self.ranks = np.empty_like(self.order, dtype=np.int16)
        np.put_along_axis(self.ranks, self.order, np.broadcast_to(np.arange(1, p.shape[1] + 1), p.shape), axis=1)
        sorted_p = np.take_along_axis(p, self.order, axis=1)
        # Shift cumsum, rather than subtracting p, to avoid cancellation at rank 1.
        before = np.zeros_like(sorted_p)
        before[:, 1:] = np.cumsum(sorted_p[:, :-1], axis=1)
        self.before = np.empty_like(before)
        np.put_along_axis(self.before, self.order, before, axis=1)
        self.top = self.order[:, 0]
        self.max_p = np.take_along_axis(p, self.top[:, None], axis=1)

    def base(self, parameters: ScoreParameters) -> np.ndarray:
        method = parameters.method.lower()
        if method == "lac":
            return 1 - self.p
        if method in ("aps", "raps"):
            result = self.before + self.u * self.p
            if method == "raps":
                if parameters.regularization < 0 or parameters.k < 1:
                    raise ValueError("Invalid RAPS parameters")
                result = result + parameters.regularization * np.maximum(self.ranks - parameters.k, 0)
            return result
        if method == "saps":
            if parameters.weight <= 0:
                raise ValueError("SAPS weight must be positive")
            return np.where(self.ranks == 1, self.u * self.max_p,
                            self.max_p + (self.ranks - 2 + self.u) * parameters.weight)
        raise ValueError(f"Unknown score {method}")

    def penalty(self, family_ids: np.ndarray) -> np.ndarray:
        family_ids = np.asarray(family_ids)
        if family_ids.shape != (self.p.shape[1],):
            raise ValueError("Need one family ID per class")
        return family_ids[None, :] != family_ids[self.top, None]

    def scores(self, parameters: ScoreParameters, family_ids=None, lam: float = 0.0) -> np.ndarray:
        if lam < 0 or not np.isfinite(lam):
            raise ValueError("MA-CS lambda must be finite and nonnegative")
        result = self.base(parameters)
        if lam:
            if family_ids is None:
                raise ValueError("Families are required for MA-CS")
            result = result + lam * self.penalty(family_ids)
        return result


def prediction_sets(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.asarray(scores) <= threshold
