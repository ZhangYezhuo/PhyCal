"""Label-free threshold algorithms. Target inputs have no label/SNR field.

Source labels fit auxiliary posteriors only. No target metadata is accepted by
this module. All target processing uses stable ID order, including graph ties.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import softmax, logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from .scores import conformal_quantile


@dataclass(frozen=True)
class TargetUnlabeled:
    ids: np.ndarray
    logits: np.ndarray
    features: np.ndarray
    physical: np.ndarray

    def __post_init__(self):
        n = len(self.ids)
        if n < 1 or self.ids.shape != (n,) or len(np.unique(self.ids)) != n:
            raise ValueError('Unique nonempty target IDs required')
        if self.logits.ndim != 2 or self.logits.shape[1] < 2:
            raise ValueError('Multiclass logits required')
        for value in (self.logits, self.features, self.physical):
            if value.ndim != 2 or len(value) != n or not np.isfinite(value).all():
                raise ValueError('Finite aligned target evidence required')

    def take(self, rows):
        return TargetUnlabeled(*(getattr(self, k)[rows] for k in ('ids', 'logits', 'features', 'physical')))


@dataclass(frozen=True)
class SourceLabeled:
    evidence: TargetUnlabeled
    labels: np.ndarray

    def __post_init__(self):
        if (self.labels.shape != self.evidence.ids.shape or not np.issubdtype(self.labels.dtype, np.integer)
            or np.any(self.labels < 0) or np.any(self.labels >= self.evidence.logits.shape[1])):
            raise ValueError('Aligned valid source labels required')


def probabilities(logits):
    return softmax(np.asarray(logits, dtype=np.float64), axis=1)


def weighted_quantile(scores, weights, level):
    """Left weighted inverse CDF, aggregated at ties; no interpolated quantile."""
    scores, weights = np.asarray(scores, float), np.asarray(weights, float)
    if (scores.shape != weights.shape or scores.size == 0 or not np.isfinite(scores).all()
        or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0 or level <= 0):
        raise ValueError('Finite scores, nonnegative positive mass and positive level required')
    if level > 1:
        return float('inf')
    x, w = scores.ravel(), weights.ravel()
    keep = w > 0
    x, w = x[keep], w[keep]
    order = np.argsort(x, kind='stable')
    x, w = x[order], w[order]
    cumulative = np.cumsum(w)
    i = min(int(np.searchsorted(cumulative, level*cumulative[-1], side='left')), len(x)-1)
    return float(x[i])


def posterior_threshold(scores, q, coverage):
    q = np.asarray(q, float)
    if q.shape != scores.shape or (q < 0).any() or not np.allclose(q.sum(1), 1.):
        raise ValueError('Per-frame probability simplex required')
    n = len(scores)
    if np.all((q == 0.) | (q == 1.)):
        return conformal_quantile(scores[np.arange(n), q.argmax(1)], 1-coverage)
    # Standard finite-n convention, not a distribution-free guarantee for q.
    return weighted_quantile(scores, q/n, coverage*(1+1/n))


def mass_sets(p, coverage):
    order = np.argsort(-p, axis=1, kind='stable')
    sorted_p = np.take_along_axis(p, order, axis=1)
    before = np.column_stack((np.zeros(len(p)), np.cumsum(sorted_p[:, :-1], axis=1)))
    selected = before < coverage
    out = np.empty_like(selected)
    np.put_along_axis(out, order, selected, axis=1)
    return out


def sfcp_posterior(reference, query):
    """Frozen AMC adaptation of SFCP's weighted-centroid pseudo-label step."""
    order = np.argsort(reference.ids)
    p, features = probabilities(reference.logits[order]), np.asarray(reference.features[order], float)
    centers = p.T@features/np.maximum(p.sum(0)[:, None], 1e-12)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    x = np.asarray(query.features, float)
    x = x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return np.eye(p.shape[1])[np.argmax(x@centers.T, axis=1)]


def nll(q, y):
    return float(-np.log(np.maximum(q[np.arange(len(y)), y], 1e-300)).mean())


class SourcePosterior:
    """Source-fitted projection/scaler and regularized multinomial logistic heads."""
    def fit(self, train: SourceLabeled, validation: SourceLabeled, cfg):
        if np.intersect1d(train.evidence.ids, validation.evidence.ids).size:
            raise ValueError('Source training and validation must be disjoint')
        self.classes = train.evidence.logits.shape[1]
        if set(train.labels) != set(range(self.classes)):
            raise ValueError('All source classes must be represented')
        order = np.argsort(train.evidence.ids)
        self.pca = PCA(n_components=min(cfg['projection_dim'], train.evidence.features.shape[1], len(order)-1),
                       svd_solver='full')
        self.pca.fit(train.evidence.features[order])
        self.models, self.selected, self.standardizers = {}, {}, {}
        self.physics_center = np.median(train.evidence.physical[order], axis=0)
        self.physics_scale = np.maximum(np.quantile(train.evidence.physical[order], .75, axis=0)-
                                        np.quantile(train.evidence.physical[order], .25, axis=0), 1e-6)
        for physics in (False, True):
            key = 'physical' if physics else 'source'
            x, v = self.design(train.evidence, physics), self.design(validation.evidence, physics)
            center, scale = x[order].mean(0), np.maximum(x[order].std(0), 1e-6)
            self.standardizers[key] = center, scale
            x, v = (x-center)/scale, (v-center)/scale
            candidates = []
            for regularization in cfg['regularization']:
                model = LogisticRegression(C=regularization, max_iter=cfg.get('head_max_iter', 10000),
                                           solver='lbfgs', tol=cfg.get('head_tolerance', 1e-6))
                model.fit(x[order], train.labels[order])
                values = model.decision_function(v)
                for temperature in cfg['temperatures']:
                    q = probabilities(values/temperature)
                    candidates.append((nll(q, validation.labels), regularization, temperature, model))
            loss, regularization, temperature, model = min(candidates, key=lambda r:r[:3])
            self.models[key] = model, temperature
            self.selected[key] = dict(C=regularization, temperature=temperature, validation_nll=loss,
                                     iterations=model.n_iter_.tolist(), converged=bool(model.n_iter_.max() < cfg.get('head_max_iter', 10000)))
        return self

    def design(self, data, physical):
        # Raw logits, as specified; projected features and physical features are
        # standardized only with source training statistics.
        blocks = [np.asarray(data.logits, float), self.pca.transform(data.features)]
        if physical:
            blocks.append(np.asarray(data.physical, float))
        return np.column_stack(blocks)

    def predict(self, data, key='source'):
        center, scale = self.standardizers[key]
        model, temperature = self.models[key]
        return probabilities(model.decision_function((self.design(data, key == 'physical')-center)/scale)/temperature)

    def geometry(self, data, physical=False):
        x = self.pca.transform(data.features).astype(float)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        if physical:
            v = np.clip((data.physical-self.physics_center)/self.physics_scale, -10., 10.)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            x = np.column_stack((x, v))/np.sqrt(2.)
        return x


def neighbor_posterior(query_x, query_ids, reference_x, reference_ids, reference_q, k=16,
                       random=False, seed=0, chunk=256):
    """One-step soft kNN; self excluded, ties resolved by ascending stable ID."""
    order = np.argsort(reference_ids)
    rx, ri, rq = reference_x[order], reference_ids[order], reference_q[order]
    k = min(k, len(ri)-1)
    if k < 1:
        raise ValueError('At least two reference observations required')
    result = np.empty((len(query_ids), rq.shape[1]), float)
    # Per-ID independent random controls; invariant to input/chunk order.
    for start in range(0, len(query_ids), chunk):
        end = min(len(query_ids), start+chunk)
        d = np.maximum(cdist(query_x[start:end], rx, metric='sqeuclidean'), 0.)
        for j, identifier in enumerate(query_ids[start:end]):
            eligible = ri != identifier
            d[j, ~eligible] = np.inf
            if random:
                rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(identifier)]))
                nearest = rng.choice(np.flatnonzero(eligible), k, replace=False)
                weights = np.full(k, 1/k)
            else:
                nearest = np.argsort(d[j], kind='stable')[:k]
                values = d[j, nearest]
                weights = np.exp(-values/max(float(np.median(values)), 1e-12))
                weights /= weights.sum()
            result[start+j] = weights@rq[nearest]
    return result


def propagate(q, neighbors, strength):
    if not 0 <= strength <= 1:
        raise ValueError('Invalid propagation strength')
    return q.copy() if strength == 0 else (1-strength)*q+strength*neighbors


def simplex_projection(x):
    """Euclidean row-simplex projection, independently testable with NumPy."""
    u = np.sort(x, axis=1)[:, ::-1]
    cumulative = np.cumsum(u, axis=1)-1
    ranks = np.arange(1, x.shape[1]+1)
    valid = u > cumulative/ranks
    rho = valid.sum(1)-1
    theta = cumulative[np.arange(len(x)), rho]/(rho+1)
    return np.maximum(x-theta[:, None], 0.)


def ipm_simplex_qp(kernel, linear, initial, iterations=2000, tolerance=1e-6, device='cpu'):
    """Separable-kernel Eq.(12)/Alg.3 QP via accelerated projected gradient.

    Objective (scaled by n): .5 tr(W'KW)-tr(linear'W). Simplex only;
    no source class-frequency constraints. Kernel diagonal jitter is numerical.
    Gap is the normalized Frank-Wolfe optimality certificate, not a coverage bound.
    """
    import torch
    k = torch.as_tensor(kernel, dtype=torch.float64, device=device)
    b = torch.as_tensor(linear, dtype=torch.float64, device=device)
    w = torch.as_tensor(initial, dtype=torch.float64, device=device).clone()
    z, acceleration = w.clone(), 1.
    step = 1/float(np.abs(kernel).sum(1).max())
    previous = float('inf')
    gap, used = float('inf'), 0
    def project(x):
        u = x.sort(dim=1, descending=True).values
        ranks = torch.arange(1, x.shape[1]+1, dtype=x.dtype, device=x.device)
        cumulative = u.cumsum(1)-1
        rho = (u > cumulative/ranks).sum(1)-1
        theta = cumulative.gather(1, rho[:, None])/(rho[:, None]+1)
        return (x-theta).clamp_min(0)
    for iteration in range(iterations):
        nxt = project(z-step*(k@z-b))
        acc = (1+np.sqrt(1+4*acceleration**2))/2
        z = nxt+(acceleration-1)/acc*(nxt-w)
        w, acceleration = nxt, acc
        used = iteration+1
        if used % 25 == 0 or used == iterations:
            gradient = k@w-b
            gap = float(((gradient*w).sum(1)-gradient.min(1).values).mean())
            objective = float((.5*w*(gradient+b)-b*w).sum()/len(w))
            if gap <= tolerance:
                break
            if objective > previous+1e-12:
                z, acceleration = w.clone(), 1.
            previous = objective
    result = w.cpu().numpy()
    return result, dict(iterations=used, frank_wolfe_gap=gap, converged=bool(gap <= tolerance),
                        objective=objective, simplex_error=float(np.max(np.abs(result.sum(1)-1))))


def ipm_posteriors(source_x, source_y, target_x, target_p, coverages, cfg, device='cpu'):
    """NeurIPS kernel-selection criterion and simplex IPM, AMC representation.

    Uses the fixed source-projected embedding. Solves the actual separable-kernel
    quadratic objective, never replaces the IPM with an auxiliary classifier.
    """
    n, c = target_p.shape
    m = len(source_y)
    if m != n:
        raise ValueError('Matched source and unlabeled IPM sample counts required')
    distances = np.maximum(cdist(target_x, target_x, 'sqeuclidean'), 0.)
    cross = np.maximum(cdist(target_x, source_x, 'sqeuclidean'), 0.)
    pseudo_scores = 1-target_p.max(1)
    u = [((1-target_p) <= conformal_quantile(pseudo_scores, 1-cov)).astype(float) for cov in coverages]
    targets = np.concatenate(u, axis=1)
    kernels, energies = [], []
    for exponent in cfg['bandwidth_exponents']:
        sigma = np.sqrt(target_x.shape[1]/2)*10**exponent
        kernel = np.exp(-distances/(2*sigma*sigma))
        kernel.flat[::n+1] += cfg['jitter']
        factor = cho_factor(kernel, lower=True, check_finite=False)
        gamma = cho_solve(factor, targets, check_finite=False)
        energies.append([float((targets[:, i*c:(i+1)*c]*gamma[:, i*c:(i+1)*c]).sum()) for i in range(len(coverages))])
        kernels.append((sigma, kernel))
    selection = np.argmin(energies, axis=0)
    cache, result, records = {}, {}, {}
    onehot = np.eye(c)[source_y]
    for i, cov in enumerate(coverages):
        selected = int(selection[i])
        sigma, kernel = kernels[selected]
        if selected not in cache:
            linear = (n/m)*np.exp(-cross/(2*sigma*sigma))@onehot
            weights, record = ipm_simplex_qp(kernel, linear, target_p, device=device,
                iterations=cfg['iterations'], tolerance=cfg['tolerance'])
            cache[selected] = weights, record
        weights, record = cache[selected]
        result[str(cov)] = weights
        records[str(cov)] = dict(**record, bandwidth=sigma, kernel_index=selected,
            kernel_energies=np.asarray(energies)[:, i].tolist(), diagonal_jitter=cfg['jitter'],
            source_samples=m, target_samples=n, class_mass=weights.mean(0).tolist())
    return result, records


def weighted_cdf_distance(scores, q, true_labels):
    """Evaluator-only diagnostic; never called by fitting or prediction."""
    x = np.asarray(scores).ravel()
    weights = np.asarray(q).ravel()/len(q)
    truth = np.zeros_like(scores, dtype=float)
    truth[np.arange(len(truth)), true_labels] = 1/len(truth)
    order = np.argsort(x, kind='stable')
    x = x[order]
    differences = np.cumsum(weights[order]-truth.ravel()[order])
    ends = np.r_[np.flatnonzero(np.diff(x) != 0), len(x)-1]
    return float(np.max(np.abs(differences[ends])))
