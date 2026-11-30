"""Conditional domain adversarial adaptation and independent-feature SFCP.

CDAN uses detached class probabilities in the outer product and gradient
reversal on features, following the original CDAN (without entropy weighting).
"""
import numpy as np
import torch
from torch import nn
from scipy.special import softmax

from .scores import conformal_quantile
from .shift_calibrators import qtc_threshold
from .unlabeled_cdf import SourceReference, scores_from_logits, estimate_cdf, threshold_from_cdf, cdf_mass
from .uda_shift_baselines import threshold_record

METHODS = ('source_lac', 'raw_soft', 'dr_raw', 'qtc', 'hard_pseudo',
           'sfcp_shared_features', 'sfcp_independent', 'independent_argmax')
CDF_METHODS = tuple(m for m in METHODS if m != 'qtc')


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, coefficient):
        ctx.coefficient = float(coefficient)
        return values.view_as(values)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


def conditional_features(features, logits, coefficient):
    probabilities = torch.softmax(logits.float(), dim=1).detach()
    reversed_features = Reverse.apply(features.float(), coefficient)
    return torch.bmm(probabilities.unsqueeze(2), reversed_features.unsqueeze(1)).flatten(1)


class DomainDiscriminator(nn.Module):
    def __init__(self, dimensions=512, classes=11, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dimensions*classes, hidden), nn.ReLU(), nn.Dropout(.5),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(.5), nn.Linear(hidden, 1))

    def forward(self, values):
        return self.net(values).flatten()


def domain_loss(discriminator, features, logits, source_count, coefficient):
    if len(features) != source_count*2:
        raise ValueError('Equal source and target batch sizes required')
    values = discriminator(conditional_features(features, logits, coefficient))
    labels = torch.cat((torch.ones(source_count, device=values.device),
                        torch.zeros(source_count, device=values.device)))
    loss = nn.functional.binary_cross_entropy_with_logits(values, labels)
    accuracy = ((values.detach() >= 0) == labels.bool()).float().mean()
    return loss, accuracy


def prototype_labels(a_features, a_source_logits, query_features):
    """Fit only on A; adding, removing, or permuting queries never refits centers."""
    a = np.asarray(a_features, np.float64)
    query = np.asarray(query_features, np.float64)
    p = softmax(np.asarray(a_source_logits, np.float64), axis=1)
    if len(a) != len(p) or a.ndim != 2 or query.ndim != 2 or a.shape[1] != query.shape[1]:
        raise ValueError('Aligned A probabilities/features and query feature dimension required')
    if not np.isfinite(a).all() or not np.isfinite(query).all():
        raise ValueError('Finite features required')
    centers = p.T @ a / np.maximum(p.sum(0)[:, None], 1e-12)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    normalized = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-12)
    return np.argmax(normalized @ centers.T, axis=1).astype(np.int64), centers


def calibrate(source_ids, source_logits, source_labels, source_weights, u_logits, pseudo_labels, coverages):
    """Pure fitting boundary: no T inputs, target labels, SNR or filesystem paths."""
    ss, su = scores_from_logits(source_logits), scores_from_logits(u_logits)
    ys = np.asarray(source_labels, np.int64)
    actual = ss[np.arange(len(ss)), ys]
    ref = SourceReference(source_ids, ss, ys, source_weights)
    ps = softmax(np.asarray(source_logits, float), axis=1)
    pu = softmax(np.asarray(u_logits, float), axis=1)
    raw = estimate_cdf(su, pu, ref, ps, False)
    dr = estimate_cdf(su, pu, ref, ps, True)
    pseudo_scores = {'hard_pseudo':su.min(1)}
    for method in ('sfcp_shared_features', 'sfcp_independent', 'independent_argmax'):
        y = np.asarray(pseudo_labels[method], np.int64)
        if y.shape != (len(su),) or (y < 0).any() or (y >= su.shape[1]).any():
            raise ValueError('One candidate pseudo-label per U input required')
        pseudo_scores[method] = su[np.arange(len(su)), y]
    records = []
    for nominal in coverages:
        qtc, qdiag = qtc_threshold(source_logits, ys, u_logits, nominal)
        thresholds = dict(source_lac=conformal_quantile(actual, 1-nominal),
                          raw_soft=threshold_from_cdf(raw, nominal, len(su)),
                          dr_raw=threshold_from_cdf(dr, nominal, len(su)), qtc=qtc)
        thresholds.update({m:conformal_quantile(s, 1-nominal) for m,s in pseudo_scores.items()})
        for method in METHODS:
            records.append(dict(method=method, nominal=nominal, budget=0, **threshold_record(thresholds[method]),
                                diagnostics=qdiag if method == 'qtc' else {}))
    grid = raw['grid']
    cdfs = dict(source_lac=cdf_mass(actual, np.ones(len(actual)), grid, len(actual)),
                raw_soft=raw['projected'], dr_raw=dr['projected'])
    cdfs.update({m:cdf_mass(s, np.ones(len(s)), grid, len(s)) for m,s in pseudo_scores.items()})
    return records, dict(grid=grid, methods=np.array(CDF_METHODS),
                         cdfs=np.stack([cdfs[m] for m in CDF_METHODS]),
                         dr_diagnostics=dr['diagnostics'])
