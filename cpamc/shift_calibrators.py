"""Target-label-free QTC, entropy scaling, and score-space OT calibration.

All candidate sets use the unchanged -log p score. OT fits in the monotone
1-p coordinate used by Correia & Louizos (2025); thresholds use original scores.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csc_matrix, diags
from scipy.special import ndtr, softmax

from .unlabeled_cdf import scores_from_logits, posterior


def quantile_with_atom(scores, weights, coverage, test_weight=1.0):
    """Weighted inverse CDF including the test point's atom at +infinity."""
    s, w = np.asarray(scores, float), np.asarray(weights, float)
    if (s.ndim != 1 or not len(s) or s.shape != w.shape or
            not np.isfinite(s).all() or not np.isfinite(w).all() or
            (w < 0).any() or w.sum() <= 0 or not 0 <= coverage <= 1 or
            not np.isfinite(test_weight) or test_weight < 0):
        raise ValueError('Finite scores, nonnegative weights and coverage in [0,1] required')
    if coverage == 0:
        return float('-inf')
    order = np.argsort(s, kind='stable')
    cumulative = np.cumsum(w[order])
    level = coverage * (w.sum() + test_weight)
    i = int(np.searchsorted(cumulative, level, side='left'))
    return float(s[order[i]]) if i < len(s) else float('inf')


def qtc_threshold(source_logits, source_labels, target_logits, nominal):
    """QTC-T/QTC-S minimum, paper Eqs. 5--9; linear empirical quantiles.

    Strict confidence comparisons follow the official score predictor. Endpoint
    levels use exact empty/full limits instead of clipping an invalid quantile.
    """
    cs = posterior(source_logits).max(1)
    ct = posterior(target_logits).max(1)
    alpha = 1 - nominal
    target_cut = float(np.quantile(ct, alpha, method='linear'))
    source_cut = float(np.quantile(cs, nominal, method='linear'))
    beta_t = float(np.mean(cs < target_cut))
    beta_s = float(1 - np.mean(ct < source_cut))
    beta = min(beta_t, beta_s)
    s = scores_from_logits(source_logits)
    actual = s[np.arange(len(s)), np.asarray(source_labels, np.int64)]
    threshold = quantile_with_atom(actual, np.ones(len(s)), 1 - beta)
    return threshold, dict(beta=beta, beta_target=beta_t, beta_source=beta_s,
                           target_confidence_cut=target_cut, source_confidence_cut=source_cut)


def ecp_threshold(source_scores, target_logits, nominal):
    p = posterior(target_logits)
    entropy = -(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(1)
    u = float(np.quantile(entropy, nominal, method='linear'))
    scale = max(1.0, u)
    base = quantile_with_atom(source_scores, np.ones(len(source_scores)), nominal)
    # p_y * scale >= exp(-base), in the original -log p coordinate.
    return base + np.log(scale), dict(entropy_quantile=u, scale=scale, identity=(scale == 1.0))


def _normal_interval(left, right):
    """Stable Gaussian mass, including intervals deep in either tail."""
    return np.where(left >= 0, ndtr(-left) - ndtr(-right), ndtr(right) - ndtr(left))


@dataclass
class OTCDFObjective:
    """Eq. 7 integrated exactly against a fixed-bandwidth reflected KDE.

    Empirical CDFs are constant between score knots. Sparse Gaussian interval
    masses replace numerical quadrature, resolving concentrated score tails.
    The bandwidth is source-only Scott * 0.1 and remains fixed while fitting.
    """
    source: np.ndarray
    knots: np.ndarray
    counts: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    kernel: csc_matrix
    bandwidth: float

    @classmethod
    def build(cls, source_scores, target_scores, bandwidth_scale=0.1):
        source = np.asarray(source_scores, float)
        target = np.asarray(target_scores, float)
        if (source.ndim != 1 or len(source) < 2 or target.ndim != 2 or not len(target)
                or not np.isfinite(source).all() or not np.isfinite(target).all()
                or (source < 0).any() or (target < 0).any()):
            raise ValueError('Nonnegative finite source and target scores required')
        # Stable bounded coordinate, without modifying logits or predictions.
        a = -np.expm1(-np.sort(source, kind='stable'))
        target = -np.expm1(-target)
        low, high = np.sort(target.min(1)), np.sort(target.max(1))
        knots = np.unique(np.r_[0., a, low, high, 1.])
        left = knots[:-1]
        counts = np.searchsorted(a, left, side='right')
        upper = np.searchsorted(low, left, side='right') / len(low)
        lower = np.searchsorted(high, left, side='right') / len(high)
        h = max(float(np.std(a, ddof=1) * len(a)**(-0.2) * bandwidth_scale), 1e-8)
        rows, cols, values = [], [], []
        # Original and two reflected images. With h<=.05 omitted images are
        # exponentially negligible. Each column is normalized after truncation.
        for j, center in enumerate(a):
            for mu in (center, -center, 2-center):
                start = max(0, np.searchsorted(knots, mu - 8*h, side='right') - 1)
                stop = min(len(left), np.searchsorted(knots, mu + 8*h, side='left'))
                rr = np.arange(start, stop)
                if not len(rr):
                    continue
                mass = _normal_interval((knots[rr]-mu)/h, (knots[rr+1]-mu)/h)
                keep = mass > 0
                rows.extend(rr[keep]); cols.extend([j]*int(keep.sum())); values.extend(mass[keep])
        kernel = csc_matrix((values, (rows, cols)), shape=(len(left), len(a)))
        kernel = kernel @ diags(1 / np.asarray(kernel.sum(0)).ravel())
        return cls(a, knots, counts, lower, upper, kernel.tocsc(), h)

    def value_gradient(self, log_weights):
        w = softmax(log_weights)
        f = np.r_[0., np.cumsum(w)][self.counts]
        mass = self.kernel @ w
        g = .5*(np.abs(f-self.lower) + np.abs(f-self.upper) + self.upper-self.lower)
        gp = .5*(np.sign(f-self.lower) + np.sign(f-self.upper))
        # dF(left_i)/dw_j = 1{j < counts_i}; use suffix sums rather than
        # constructing a dense interval-by-source indicator matrix.
        grouped = np.bincount(self.counts, weights=mass*gp, minlength=len(w)+1)
        derivative = self.kernel.T @ g + np.cumsum(grouped[::-1])[::-1][1:]
        gradient = w*(derivative - np.dot(w, derivative))
        return float(np.dot(mass, g)), gradient


def fit_ot_cdf(source_scores, target_scores, cfg, seed):
    objective = OTCDFObjective.build(source_scores, target_scores, cfg['bandwidth_scale'])
    n = len(source_scores)
    initial = np.log(np.maximum(np.random.default_rng(seed).uniform(size=n), 1e-12))
    initial -= initial.mean()
    before, _ = objective.value_gradient(initial)
    result = minimize(objective.value_gradient, initial, jac=True, method='L-BFGS-B',
                      bounds=[(-20., 20.)]*n,
                      options=dict(maxiter=cfg['max_iterations'], maxls=50,
                                   ftol=cfg['function_tolerance'], gtol=cfg['gradient_tolerance']))
    after, gradient = objective.value_gradient(result.x)
    if not np.isfinite(after) or not np.isfinite(result.x).all() or after > before + 1e-10:
        raise RuntimeError('OT optimization produced nonfinite or increasing objective')
    # Source-normalized scale fixes a free multiplicative degree of freedom.
    # Uniform weights exactly reduce to ordinary split CP with test weight 1.
    weights = softmax(result.x)*n
    diag = dict(initial_objective=before, final_objective=after, converged=bool(result.success),
                status=int(result.status), message=str(result.message), iterations=int(result.nit),
                evaluations=int(result.nfev), gradient_max=float(np.abs(gradient).max()),
                bandwidth=objective.bandwidth, kernel_nonzeros=int(objective.kernel.nnz),
                interval_count=len(objective.counts),
                auxiliary_cdf_width_mean=float(np.mean(objective.upper-objective.lower)),
                auxiliary_score_width_mean=float(np.mean(np.sort(-np.expm1(-np.asarray(target_scores).max(1))
                                                         + np.expm1(-np.asarray(target_scores).min(1))))),
                source_effective_size=float(weights.sum()**2 / np.square(weights).sum()),
                source_weight_sum=float(weights.sum()), source_weight_max=float(weights.max()),
                weight_scale='source_sum_n_test_atom_one', objective_coordinate='1-p',
                integration='exact_reflected_gaussian_interval_mass',
                bandwidth_rule='fixed_source_scott_times_scale', source_max_score=float(np.max(source_scores)))
    # Return weights aligned to the caller, including stable ties.
    order = np.argsort(source_scores, kind='stable')
    aligned = np.empty(n); aligned[order] = weights
    return aligned, diag
