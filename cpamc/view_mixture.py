"""PhyCal-CP v11: Semigroup-Directed View-Simplex PB-DR, strictly nested OOF
pure-RPS mixture-of-views rank recalibration, and class-agnostic signal-physics
SNR-Adaptive LAC conformal calibration.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from torch import nn

from .phycal_conformal import (
    HEADS,
    PHYS_BLOCKS,
    head_spec,
    pivotal_scores,
)
from .training import seed_all
from .uda_shift_baselines import threshold_record
from .unlabeled_cdf import SourceReference, estimate_cdf, threshold_from_cdf

V11_VARIANTS: tuple[str, ...] = (
    'source_res',
    'simplex_raw',
    'simplex_pbdr_marginal',
    'snr_adaptive',
    'simplex_pivotal',
)

_OFF_SUB = PHYS_BLOCKS['v5_quality']
_OFF_PH = _OFF_SUB + PHYS_BLOCKS['subspace']
_OFF_NRT = _OFF_PH + PHYS_BLOCKS['phase_orbit']
_OFF_BS = _OFF_NRT + PHYS_BLOCKS['nrt']

# Pure monotonic signal-physics coordinates (strictly scorer-independent, immune to softmax collapse).
_V5_SIG_COLS: tuple[int, ...] = tuple(range(PHYS_BLOCKS['v5_quality']))
_SUB_SIG_COLS: tuple[int, ...] = tuple(range(_OFF_SUB, _OFF_PH))
_BS_SIG_COLS: tuple[int, ...] = tuple(range(_OFF_BS, _OFF_BS + PHYS_BLOCKS['blindspot']))


def v11_head_spec(head: str) -> dict:
    """Extend v10 ablation head spec with pure signal-physics & SNR-direction coordinates."""
    base = head_spec(head)
    if head in ('cf_v5feat', 'cf_tail_mono'):
        # v5_quality: correlation_1 (+1, col 9) and spectral_entropy (-1, col 13).
        return dict(
            **base,
            sig_cols=_V5_SIG_COLS,
            snr_cols=((9, 1.0), (13, -1.0)),
        )
    if head == 'phy_analytic':
        # Strictly U(1)-invariant Toeplitz subspace (9-d); toep_snr_proxy (+1, col _OFF_SUB+1).
        return dict(
            **base,
            sig_cols=_SUB_SIG_COLS,
            snr_cols=((_OFF_SUB + 1, 1.0),),
        )
    if head == 'phy_full':
        # 15-d pure signal physics: Toeplitz subspace (9-d) + J-invariant blind-spot (6-d).
        return dict(
            **base,
            sig_cols=_SUB_SIG_COLS + _BS_SIG_COLS,
            snr_cols=((_OFF_SUB + 1, 1.0), (_OFF_BS + 0, 1.0)),
        )
    raise ValueError(f'Unknown PhyCal v11 head: {head}')


def compute_snr_shift_delta(
    phys_src_clean: np.ndarray,
    phys_target_a: np.ndarray,
    snr_cols: tuple[tuple[int, float], ...],
) -> float:
    """Label-free standardized median SNR shift (A minus clean source Cp) in clean-source SD units."""
    p0 = np.asarray(phys_src_clean, dtype=np.float64)
    pa = np.asarray(phys_target_a, dtype=np.float64)
    if p0.ndim != 2 or pa.ndim != 2 or p0.shape[1] != pa.shape[1]:
        raise ValueError('Aligned 2D physical feature matrices required')
    deltas = []
    for col, sign in snr_cols:
        v0 = float(sign) * p0[:, int(col)]
        va = float(sign) * pa[:, int(col)]
        sd = max(float(np.std(v0)), 1e-4)
        deltas.append((float(np.median(va)) - float(np.median(v0))) / sd)
    val = float(np.mean(deltas))
    if not np.isfinite(val):
        raise FloatingPointError('Nonfinite unlabeled SNR shift delta')
    return val


class _ViewClassifierMLP(nn.Module):
    def __init__(self, in_dim: int, n_views: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_views),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_view_classifier(
    z_src_views: np.ndarray,
    seed: int = 42,
    hidden: int = 32,
    epochs: int = 120,
    lr: float = 1e-2,
    weight_decay: float = 0.05,
    device: str = 'cpu',
) -> dict:
    """Deterministic L2-regularized multiclass view posterior P(v | Z_sig) on source views ONLY."""
    z = np.asarray(z_src_views, dtype=np.float64)
    if z.ndim != 3 or not np.isfinite(z).all():
        raise ValueError('Finite (V, N, D) source view signal-physics array required')
    n_views, n_frames, dim = z.shape
    x_flat = z.reshape(-1, dim)
    mu = x_flat.mean(axis=0)
    sd = np.maximum(x_flat.std(axis=0), 0.01)
    xs = np.clip((x_flat - mu) / sd, -8.0, 8.0).astype(np.float32)
    yv = np.repeat(np.arange(n_views, dtype=np.int64), n_frames)

    seed_all(int(seed))
    model = _ViewClassifierMLP(dim, n_views, hidden=int(hidden)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs))
    tx = torch.as_tensor(xs, device=device)
    ty = torch.as_tensor(yv, device=device)

    model.train()
    for _ in range(int(epochs)):
        z_out = model(tx)
        loss = nn.functional.cross_entropy(z_out, ty)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite view classifier loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        acc = float((model(tx).argmax(dim=1) == ty).float().mean().item())
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return dict(
        state=state,
        in_dim=dim,
        n_views=n_views,
        hidden=int(hidden),
        mu=mu.astype(np.float64),
        sd=sd.astype(np.float64),
        train_acc=acc,
    )


def predict_view_posterior(bundle: dict, z_query: np.ndarray, device: str = 'cpu') -> np.ndarray:
    """Predict soft view membership P(v | Z_sig(x)) for arbitrary (..., D) signal-physics inputs."""
    zq = np.asarray(z_query, dtype=np.float64)
    lead_shape = zq.shape[:-1]
    x_flat = zq.reshape(-1, bundle['in_dim'])
    xs = np.clip((x_flat - bundle['mu']) / bundle['sd'], -8.0, 8.0).astype(np.float32)
    model = _ViewClassifierMLP(bundle['in_dim'], bundle['n_views'], hidden=bundle['hidden']).to(device)
    model.load_state_dict(bundle['state'])
    model.eval()
    out = []
    with torch.inference_mode():
        for off in range(0, len(xs), 4096):
            logits = model(torch.as_tensor(xs[off:off + 4096], device=device)).cpu().numpy()
            out.append(softmax(logits.astype(np.float64), axis=1))
    probs = np.concatenate(out, axis=0)
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs.reshape(*lead_shape, bundle['n_views'])


def solve_view_simplex_em(view_posteriors: np.ndarray, max_iter: int = 200, tol: float = 1e-8) -> np.ndarray:
    """Exact convex EM for target view-mixture proportions pi in Delta^{V-1}.

    Since source views have uniform prior 1/V, Bayes' rule gives
      p_{S,v}(z) / p_{S,bar}(z) = V * P(v | z),
    so maximizing sum_{i in A} log sum_v pi_v p_{S,v}(z_i) is equivalent to EM on P(v | z_i).
    """
    p = np.asarray(view_posteriors, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError('Positive finite (N_A, V) view posteriors required')
    p = p / p.sum(axis=1, keepdims=True)
    n_views = p.shape[1]
    pi = np.full(n_views, 1.0 / float(n_views), dtype=np.float64)
    for _ in range(int(max_iter)):
        num = p * pi[None, :]
        resp = num / np.maximum(num.sum(axis=1, keepdims=True), 1e-18)
        pi_new = resp.mean(axis=0)
        if float(np.max(np.abs(pi_new - pi))) < float(tol):
            pi = pi_new
            break
        pi = pi_new
    pi = np.maximum(pi, 0.0)
    return pi / max(float(pi.sum()), 1e-18)


def fit_semigroup_simplex_weights(
    phys_src_views: np.ndarray,
    phys_target_a: np.ndarray,
    head: str,
    snr_gate_threshold: float = -0.25,
    em_iters: int = 200,
    seed: int = 42,
    device: str = 'cpu',
) -> tuple[np.ndarray, dict, dict]:
    """Semigroup-Directed View-Simplex PB-DR in pure monotonic signal-physics space.

    Uses ONLY source Cp allowed views and unlabeled target A (zero U/T or target labels).
    Guarantees ESS_base == n_base identically (zero importance-weight variance explosion).
    """
    spec = v11_head_spec(head)
    allowed = spec['allowed_views']
    sig_cols = np.asarray(spec['sig_cols'], dtype=np.int64)
    n_allowed = len(allowed)
    n_base = phys_src_views.shape[1]

    z_src = phys_src_views[allowed][:, :, sig_cols].astype(np.float64)
    z_a = phys_target_a[:, sig_cols].astype(np.float64)
    delta_snr = compute_snr_shift_delta(phys_src_views[0], phys_target_a, spec['snr_cols'])

    vclf = fit_view_classifier(z_src, seed=seed, device=device)
    p_a = predict_view_posterior(vclf, z_a, device=device)
    p_clean = predict_view_posterior(vclf, z_src[0], device=device)
    pi_em_raw = solve_view_simplex_em(p_a, max_iter=em_iters)
    pi_clean_check = solve_view_simplex_em(p_clean, max_iter=em_iters)

    semigroup_projected = bool(delta_snr >= float(snr_gate_threshold))
    if semigroup_projected:
        pi_star = np.zeros(n_allowed, dtype=np.float64)
        pi_star[0] = 1.0
    else:
        pi_star = pi_em_raw.copy()

    # Exact uniform-per-base-frame weights: w_{v, i} = pi_v / n_base -> ESS_base == n_base identically!
    w_star = np.repeat(pi_star / float(n_base), n_base)
    w_star /= max(float(w_star.sum()), 1e-18)
    base_idx = np.tile(np.arange(n_base, dtype=np.int64), n_allowed)
    wb = np.bincount(base_idx, weights=w_star, minlength=n_base)
    ess_base = float(1.0 / max(float(np.sum(wb * wb)), 1e-18))
    ess_views = float(1.0 / max(float(np.sum(w_star * w_star)), 1e-18))

    diag = dict(
        delta_snr_sd=float(delta_snr),
        snr_gate_threshold=float(snr_gate_threshold),
        semigroup_projected_clean=semigroup_projected,
        view_clf_train_acc=float(vclf['train_acc']),
        clean_self_check_pi0=float(pi_clean_check[0]),
        ess_base=ess_base,
        ess_views=ess_views,
        n_base=int(n_base),
        n_views=int(n_allowed),
        view_weights=[float(x) for x in pi_star],
        raw_em_weights=[float(x) for x in pi_em_raw],
    )
    return w_star, diag, vclf


def _fit_pure_rps_view_params(
    log_rp_views: np.ndarray,
    scores_views: np.ndarray,
    ranks_views: np.ndarray,
    l2_reg: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit monotone per-view (log_temp a_v, rank_slope b_v) minimizing exact unweighted RPS."""
    n_views, n_frames, classes = log_rp_views.shape
    log_rp = log_rp_views.reshape(-1, classes).astype(np.float64)
    s_sorted = np.sort(scores_views.reshape(-1, classes).astype(np.float64), axis=1)
    y = ranks_views.reshape(-1).astype(np.int64)
    v_onehot = np.repeat(np.eye(n_views, dtype=np.float64), n_frames, axis=0)

    cuts = s_sorted[:, :-1]
    ind = (s_sorted[:, None, :] <= cuts[:, :, None]).astype(np.float64)
    actual = (s_sorted[np.arange(len(y)), y][:, None] <= cuts).astype(np.float64)
    r_grid = np.linspace(0.0, 1.0, classes, dtype=np.float64)[None, :]
    inv_cnt = 2.0 / float(actual.size)

    def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a_v = np.clip(theta[:n_views], -1.5, 1.5)
        b_v = np.clip(theta[n_views:], -10.0, 10.0)
        temp = np.exp(v_onehot @ a_v)[:, None]
        slope = (v_onehot @ b_v)[:, None]
        logits = temp * log_rp + slope * r_grid
        p = softmax(logits, axis=1)
        est = np.einsum('nr,nkr->nk', p, ind)
        diff = est - actual
        loss = float(np.mean(diff * diff)) + float(l2_reg) * float(np.sum(theta * theta))
        d_est = inv_cnt * diff
        d_p = np.einsum('nk,nkr->nr', d_est, ind)
        d_logits = p * (d_p - np.sum(p * d_p, axis=1, keepdims=True))
        g_a = v_onehot.T @ (np.sum(d_logits * log_rp, axis=1) * temp[:, 0]) + 2.0 * float(l2_reg) * theta[:n_views]
        g_b = v_onehot.T @ np.sum(d_logits * r_grid, axis=1) + 2.0 * float(l2_reg) * theta[n_views:]
        return loss, np.concatenate((g_a, g_b))

    bounds = [(-1.5, 1.5)] * n_views + [(-10.0, 10.0)] * n_views
    res = minimize(obj, np.zeros(2 * n_views, dtype=np.float64), jac=True, method='L-BFGS-B', bounds=bounds, options=dict(maxiter=200))
    if not np.isfinite(res.x).all():
        raise FloatingPointError('Nonfinite pure-RPS view recalibration parameters')
    return res.x[:n_views].copy(), res.x[n_views:].copy()


def _apply_mixture_rps_params(
    log_rp: np.ndarray,
    view_probs: np.ndarray,
    a_v: np.ndarray,
    b_v: np.ndarray,
) -> np.ndarray:
    """Apply soft mixture-of-views monotone rank recalibration (no true view oracle needed)."""
    classes = log_rp.shape[-1]
    r_grid = np.linspace(0.0, 1.0, classes, dtype=np.float64)
    a_x = np.clip(view_probs @ a_v, -1.5, 1.5)[..., None]
    b_x = np.clip(view_probs @ b_v, -10.0, 10.0)[..., None]
    logits = np.exp(a_x) * log_rp + b_x * r_grid
    probs = softmax(logits, axis=-1)
    probs = np.clip(probs, 1e-12, 1.0)
    return probs / probs.sum(axis=-1, keepdims=True)


def nested_oof_rps_recalibrate(
    oof_rank_probs: np.ndarray,
    tgt_rank_probs: np.ndarray,
    src_scores: np.ndarray,
    src_ranks: np.ndarray,
    phys_src_views: np.ndarray,
    phys_tgt: np.ndarray,
    cp_ids: np.ndarray,
    folds: list[dict],
    head: str,
    seed: int = 42,
    device: str = 'cpu',
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strictly nested 5-fold OOF pure-RPS mixture-of-views rank recalibration.

    For each fold k: both the signal-physics view classifier P(v | Z_sig) and the 2V pure-RPS
    recalibration parameters (a_v, b_v) are fit ONLY on the other K-1 folds, then applied
    out-of-fold to fold k (all 8 views) using ONLY predicted soft view posteriors.
    Target query predictions ensemble the K fold recalibrators.
    """
    spec = v11_head_spec(head)
    allowed = spec['allowed_views']
    sig_cols = np.asarray(spec['sig_cols'], dtype=np.int64)
    n_views_total, n_base, classes = oof_rank_probs.shape

    log_oof = np.log(np.clip(oof_rank_probs.astype(np.float64), 1e-7, 1.0))
    log_tgt = np.log(np.clip(tgt_rank_probs.astype(np.float64), 1e-7, 1.0))
    z_src_all = phys_src_views[:, :, sig_cols].astype(np.float64)
    z_tgt = phys_tgt[:, sig_cols].astype(np.float64)

    recal_oof = np.empty_like(oof_rank_probs, dtype=np.float64)
    tgt_fold_list = []
    fold_a, fold_b = [], []

    for fold in folds:
        k = int(fold['fold'])
        oo = np.searchsorted(cp_ids, fold['oof_ids'])
        tr = np.setdiff1d(np.arange(n_base), oo)

        # Fit view classifier strictly on training folds (allowed views only).
        vclf_k = fit_view_classifier(z_src_all[allowed][:, tr], seed=seed + 31 * k, device=device)
        a_v, b_v = _fit_pure_rps_view_params(
            log_oof[allowed][:, tr],
            src_scores[allowed][:, tr],
            src_ranks[allowed][:, tr],
        )
        fold_a.append(a_v)
        fold_b.append(b_v)

        # Predict strictly OOF across all 8 views of fold k using soft view posteriors ONLY.
        p_oo = predict_view_posterior(vclf_k, z_src_all[:, oo], device=device)  # (8, n_oo, n_allowed)
        recal_oof[:, oo] = _apply_mixture_rps_params(log_oof[:, oo], p_oo, a_v, b_v)

        # Predict target query pool for fold k.
        p_t = predict_view_posterior(vclf_k, z_tgt, device=device)
        tgt_fold_list.append(_apply_mixture_rps_params(log_tgt, p_t, a_v, b_v))

    recal_tgt = np.mean(tgt_fold_list, axis=0)
    recal_tgt /= recal_tgt.sum(axis=1, keepdims=True)
    diag = dict(
        mean_log_temp=[float(x) for x in np.mean(fold_a, axis=0)],
        mean_rank_slope=[float(x) for x in np.mean(fold_b, axis=0)],
    )
    return recal_oof, recal_tgt, diag


class _PinballQuantileMLP(nn.Module):
    def __init__(self, in_dim: int, n_quantiles: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_snr_quantile_oof(
    phys_src_views: np.ndarray,
    phys_tgt: np.ndarray,
    src_scores: np.ndarray,
    src_labels: np.ndarray,
    cp_ids: np.ndarray,
    folds: list[dict],
    head: str,
    coverages: list[float],
    epochs: int = 80,
    lr: float = 5e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 512,
    seed: int = 42,
    device: str = 'cpu',
) -> tuple[np.ndarray, np.ndarray]:
    """5-fold cross-fitted multi-quantile pinball MLP predicting log(1 + S(X, Y))
    from ONLY class-agnostic signal-physics features Z_sig(x) (zero softmax/class leakage!).

    Returns:
      oof_q: (n_coverages, n_views_total, n_base) nonnegative log1p-score quantile predictions
      tgt_q: (n_coverages, n_tgt) 5-fold ensemble predictions on target query pool
    """
    spec = v11_head_spec(head)
    allowed = spec['allowed_views']
    sig_cols = np.asarray(spec['sig_cols'], dtype=np.int64)
    n_views_total, n_base, _ = src_scores.shape
    taus = np.asarray([float(c) for c in coverages], dtype=np.float32)
    n_q = len(taus)

    z_src_all = phys_src_views[:, :, sig_cols].astype(np.float64)
    z_tgt = phys_tgt[:, sig_cols].astype(np.float64)
    # True nonconformity score transformed as log(1 + s) for smooth scale-invariant regression.
    true_s = src_scores[:, np.arange(n_base), src_labels].astype(np.float64)
    y_log = np.log1p(np.maximum(true_s, 0.0)).astype(np.float32)  # (V_total, n_base)

    oof_q = np.empty((n_q, n_views_total, n_base), dtype=np.float64)
    tgt_preds = []
    tau_t = torch.as_tensor(taus, device=device)[None, :]  # (1, n_q)

    for fold in folds:
        k = int(fold['fold'])
        oo = np.searchsorted(cp_ids, fold['oof_ids'])
        tr = np.setdiff1d(np.arange(n_base), oo)

        x_tr_raw = z_src_all[allowed][:, tr].reshape(-1, len(sig_cols))
        y_tr_raw = y_log[allowed][:, tr].reshape(-1)
        mu = x_tr_raw.mean(axis=0)
        sd = np.maximum(x_tr_raw.std(axis=0), 0.01)
        x_tr = torch.as_tensor(np.clip((x_tr_raw - mu) / sd, -6.0, 6.0), dtype=torch.float32, device=device)
        y_tr = torch.as_tensor(y_tr_raw, dtype=torch.float32, device=device)[:, None]

        seed_all(int(seed) + 101 * k)
        net = _PinballQuantileMLP(len(sig_cols), n_q, hidden=32).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs))
        gen = torch.Generator().manual_seed(int(seed) + 101 * k)

        net.train()
        n_tr = len(x_tr)
        for _ in range(int(epochs)):
            perm = torch.randperm(n_tr, generator=gen).to(device)
            for off in range(0, n_tr, int(batch_size)):
                ix = perm[off:off + int(batch_size)]
                pred = net(x_tr[ix])
                err = y_tr[ix] - pred
                pinball = torch.maximum(tau_t * err, (tau_t - 1.0) * err).mean()
                # Soft non-crossing penalty across ordered nominal levels (0.80 <= 0.90 <= 0.95).
                if n_q > 1:
                    cross = torch.relu(pred[:, :-1] - pred[:, 1:]).pow(2).mean()
                    loss = pinball + 0.5 * cross
                else:
                    loss = pinball
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite SNR quantile pinball loss')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

        net.eval()
        with torch.inference_mode():
            x_oo = np.clip((z_src_all[:, oo].reshape(-1, len(sig_cols)) - mu) / sd, -6.0, 6.0).astype(np.float32)
            p_oo = net(torch.as_tensor(x_oo, device=device)).cpu().numpy().reshape(n_views_total, len(oo), n_q)
            p_oo = np.maximum(np.maximum.accumulate(p_oo, axis=2), 0.0)
            oof_q[:, :, oo] = np.transpose(p_oo, (2, 0, 1))

            x_t = np.clip((z_tgt - mu) / sd, -6.0, 6.0).astype(np.float32)
            out_t = []
            for off in range(0, len(x_t), 4096):
                out_t.append(net(torch.as_tensor(x_t[off:off + 4096], device=device)).cpu().numpy())
            p_t = np.concatenate(out_t, axis=0)
            p_t = np.maximum(np.maximum.accumulate(p_t, axis=1), 0.0)
            tgt_preds.append(p_t.T)  # (n_q, n_tgt)

    tgt_q = np.mean(tgt_preds, axis=0)
    if not np.isfinite(oof_q).all() or not np.isfinite(tgt_q).all():
        raise FloatingPointError('Nonfinite SNR-adaptive quantile predictions')
    return oof_q, tgt_q


def snr_adaptive_scores(scores: np.ndarray, q_log_offset: np.ndarray) -> np.ndarray:
    """Signal-physics normalized LAC score strictly preserving within-frame class ranking.

      s_snr(x, y) = log(1 + s(x, y)) - q_hat_{1-alpha}(Z_sig(x))
    Zero randomization; subtracting a class-independent scalar preserves arg-sort of -log p.
    """
    s = np.asarray(scores, dtype=np.float64)
    q = np.asarray(q_log_offset, dtype=np.float64)
    if s.ndim != 2 or q.shape != (len(s),):
        raise ValueError('Aligned (N, C) scores and (N,) signal-physics quantile offsets required')
    if not np.isfinite(s).all() or not np.isfinite(q).all():
        raise ValueError('Finite scores and offsets required')
    return np.log1p(np.maximum(s, 0.0)) - q[:, None]


def v11_calibration_records(
    scorer_name: str,
    u_scores: np.ndarray,
    u_ids: np.ndarray,
    u_v10_posteriors: dict[str, np.ndarray],
    u_cal_posteriors: dict[str, np.ndarray],
    u_snr_q: dict[str, np.ndarray],
    source_clean_scores: np.ndarray,
    source_clean_labels: np.ndarray,
    source_clean_ids: np.ndarray,
    source_oof_v10_clean_q: dict[str, np.ndarray],
    source_all_scores: dict[str, np.ndarray],
    source_all_labels: dict[str, np.ndarray],
    source_all_ids: dict[str, np.ndarray],
    source_oof_cal_all_q: dict[str, np.ndarray],
    source_all_snr_q: dict[str, np.ndarray],
    simplex_weights: dict[str, np.ndarray],
    simplex_diagnostics: dict[str, dict],
    coverages: list[float],
    pivotal_seed: int,
    heads: tuple[str, ...] = HEADS,
) -> tuple[list[dict], dict[str, dict]]:
    """Pure v11 calibration boundary: no T inputs, target labels, or target SNR.

    Outputs 5 variants per head:
      - {head}_source_res: v10 1024-frame clean OOF residual reference on -log p
      - {head}_simplex_raw: nested OOF pure-RPS recalibrated soft CDF on -log p (no residual)
      - {head}_simplex_pbdr_marginal: Semigroup View-Simplex PB-DR on -log p (PRIMARY MARGINAL)
      - {head}_snr_adaptive: Signal-physics SNR-Adaptive LAC + Semigroup View-Simplex PB-DR (PRIMARY SNR CONDITIONAL)
      - {head}_simplex_pivotal: Debiased conditional-CDF pivotal score + Semigroup View-Simplex PB-DR
    """
    n_u = len(u_scores)
    records = []
    estimates = {}
    clean_ref = SourceReference(source_clean_ids, source_clean_scores, source_clean_labels, np.ones(len(source_clean_ids)))

    for head in heads:
        qu_v10 = u_v10_posteriors[head]
        qu_cal = u_cal_posteriors[head]
        s_all = source_all_scores[head]
        y_all = source_all_labels[head]
        id_all = source_all_ids[head]
        q_all = source_oof_cal_all_q[head]
        w_sx = np.asarray(simplex_weights[head], dtype=np.float64)
        w_scaled = w_sx * float(len(s_all))
        sx_diag = simplex_diagnostics[head]

        # 1) Clean OOF source residual reference (v10 baseline).
        est_sres = estimate_cdf(u_scores, qu_v10, clean_ref, source_oof_v10_clean_q[head], True)

        # 2) Nested-OOF pure-RPS recalibrated raw & Semigroup View-Simplex PB-DR on -log p.
        pb_ref = SourceReference(id_all, s_all, y_all, w_scaled)
        est_pbdr = estimate_cdf(u_scores, qu_cal, pb_ref, q_all, True)
        raw_cdf = np.clip(est_pbdr['base'], 0.0, 1.0)
        raw_cdf[-1] = 1.0
        est_raw = dict(grid=est_pbdr['grid'], projected=raw_cdf, diagnostics={})
        pb_diag = {**est_pbdr['diagnostics'], **sx_diag}

        # 3) Debiased Semigroup View-Simplex Pivotal CP in [0, 1].
        piv_u = pivotal_scores(u_scores, qu_cal, u_ids, pivotal_seed)
        n_views = int(sx_diag['n_views'])
        n_base = len(s_all) // n_views
        piv_src = np.concatenate(
            [
                pivotal_scores(
                    s_all[v * n_base:(v + 1) * n_base],
                    q_all[v * n_base:(v + 1) * n_base],
                    id_all[v * n_base:(v + 1) * n_base],
                    pivotal_seed + 1000 * v,
                )
                for v in range(n_views)
            ],
            axis=0,
        )
        piv_ref = SourceReference(id_all, piv_src, y_all, w_scaled)
        est_piv = estimate_cdf(piv_u, qu_cal, piv_ref, q_all, True)
        piv_diag = {**est_piv['diagnostics'], **sx_diag}

        for method, space, est, diag in (
            (head + '_source_res', 'marginal', est_sres, est_sres['diagnostics']),
            (head + '_simplex_raw', 'marginal', est_raw, {}),
            (head + '_simplex_pbdr_marginal', 'marginal', est_pbdr, pb_diag),
            (head + '_simplex_pivotal', 'pivotal', est_piv, piv_diag),
        ):
            estimates[method] = est
            for nominal in coverages:
                thr = threshold_from_cdf(est, nominal, n_u)
                records.append(dict(
                    scorer=scorer_name,
                    head=head,
                    method=method,
                    score_space=space,
                    nominal=float(nominal),
                    budget=0,
                    **threshold_record(thr),
                    diagnostics=diag,
                ))

        # 4) Signal-Physics SNR-Adaptive LAC (one quantile offset per nominal level).
        for c_idx, nominal in enumerate(coverages):
            u_snrs = snr_adaptive_scores(u_scores, u_snr_q[head][c_idx])
            s_snrs = snr_adaptive_scores(s_all, source_all_snr_q[head][c_idx])
            snr_ref = SourceReference(id_all, s_snrs, y_all, w_scaled)
            est_snr = estimate_cdf(u_snrs, qu_cal, snr_ref, q_all, True)
            estimates[f'{head}_snr_adaptive_{int(round(nominal * 100))}'] = est_snr
            thr = threshold_from_cdf(est_snr, nominal, n_u)
            records.append(dict(
                scorer=scorer_name,
                head=head,
                method=head + '_snr_adaptive',
                score_space='snr_adaptive',
                nominal=float(nominal),
                budget=0,
                **threshold_record(thr),
                diagnostics={**est_snr['diagnostics'], **sx_diag},
            ))

    return records, estimates
