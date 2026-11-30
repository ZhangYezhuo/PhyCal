"""PhyCal-CP: 5-fold cross-fitted physics rank heads, Blackwell noise monotonicity,
ESS-tempered low-dimensional PB-DR transport, and dual marginal + pivotal CP.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from torch import nn

from .noise_calibration import QUALITY_NAMES
from .rank_calibration import rank_to_class
from .scores import sample_uniforms
from .training import seed_all, save_checkpoint, rng_state, restore_rng
from .uda_shift_baselines import threshold_record
from .unlabeled_cdf import SourceReference, estimate_cdf, threshold_from_cdf
from .utils import atomic_json, read_json, file_hash, log
from .wireless_probes import SUBSPACE_NAMES, PHASE_PROBE_NAMES, NRT_PROBE_NAMES
from .blindspot_denoiser import BLINDSPOT_NAMES

HEADS: tuple[str, ...] = ('cf_v5feat', 'cf_tail_mono', 'phy_analytic', 'phy_full')
CALIBRATION_VARIANTS: tuple[str, ...] = ('raw', 'source_res', 'pbdr_marginal', 'pbdr_pivotal')

# Physical block layout appended after content features:
# [v5_quality (15), subspace (9), phase_orbit (4), nrt (19), blindspot (6)] -> 53 total.
PHYS_BLOCKS: dict[str, int] = dict(
    v5_quality=len(QUALITY_NAMES),
    subspace=len(SUBSPACE_NAMES),
    phase_orbit=len(PHASE_PROBE_NAMES),
    nrt=len(NRT_PROBE_NAMES),
    blindspot=len(BLINDSPOT_NAMES),
)
TOTAL_PHYS_DIM: int = sum(PHYS_BLOCKS.values())

# Compact class-agnostic physical quality state coordinates used for PB-DR density ratios
# (relative offsets within the 53-d physical vector).
_OFF_SUB = len(QUALITY_NAMES)
_OFF_PH = _OFF_SUB + len(SUBSPACE_NAMES)
_OFF_NRT = _OFF_PH + len(PHASE_PROBE_NAMES)
_OFF_BS = _OFF_NRT + len(NRT_PROBE_NAMES)

# Selected indices within the 53-d physical block:
# - subspace: toep_noise_floor(0), toep_snr_proxy(1), toep_eff_rank(3), psd_floor_q10(4), inst_freq_coherence(7)
# - phase: phase_orbit_js(0), phase_orbit_mi(3)
# - nrt: nrt_ent_0(0), nrt_js_0(1), nrt_ent_2(8), nrt_js_2(9), nrt_slope_ent(16), nrt_auc_js(17), nrt_crit_eta(18)
# - blindspot: blind_snr_log(0), blind_resid_power(1), blind_resid_whiteness_lag1(2), blind_resid_spec_flatness(4)
_ANALYTIC_PBDR_IDX = (
    _OFF_SUB + 0, _OFF_SUB + 1, _OFF_SUB + 3, _OFF_SUB + 4, _OFF_SUB + 7,
    _OFF_PH + 0, _OFF_PH + 3,
    _OFF_NRT + 0, _OFF_NRT + 1, _OFF_NRT + 8, _OFF_NRT + 9,
    _OFF_NRT + 16, _OFF_NRT + 17, _OFF_NRT + 18,
)
_FULL_PBDR_IDX = _ANALYTIC_PBDR_IDX + (_OFF_BS + 0, _OFF_BS + 1, _OFF_BS + 2, _OFF_BS + 4)


def head_spec(head: str) -> dict:
    """Return predeclared ablation configuration for each head."""
    if head == 'cf_v5feat':
        return dict(
            allowed_views=list(range(6)),
            phys_cols=tuple(range(PHYS_BLOCKS['v5_quality'])),
            pbdr_cols=tuple(range(PHYS_BLOCKS['v5_quality'])),
            tail_weight=0.0,
            use_mono=False,
        )
    if head == 'cf_tail_mono':
        return dict(
            allowed_views=list(range(8)),
            phys_cols=tuple(range(PHYS_BLOCKS['v5_quality'])),
            pbdr_cols=tuple(range(PHYS_BLOCKS['v5_quality'])),
            tail_weight=3.0,
            use_mono=True,
        )
    if head == 'phy_analytic':
        return dict(
            allowed_views=list(range(8)),
            phys_cols=tuple(range(_OFF_BS)),
            pbdr_cols=_ANALYTIC_PBDR_IDX,
            tail_weight=3.0,
            use_mono=True,
        )
    if head == 'phy_full':
        return dict(
            allowed_views=list(range(8)),
            phys_cols=tuple(range(TOTAL_PHYS_DIM)),
            pbdr_cols=_FULL_PBDR_IDX,
            tail_weight=3.0,
            use_mono=True,
        )
    raise ValueError(f'Unknown PhyCal head: {head}')


def select_head_inputs(content_x: np.ndarray, phys_x: np.ndarray, head: str) -> tuple[np.ndarray, np.ndarray]:
    spec = head_spec(head)
    idx = np.asarray(spec['phys_cols'], dtype=np.int64)
    return np.asarray(content_x, dtype=np.float32), np.asarray(phys_x[..., idx], dtype=np.float32)


def kfold_base_splits(cp_ids: np.ndarray, n_folds: int, seed: int) -> list[dict]:
    """Deterministic, order-invariant base-frame K-fold split.

    For each fold k:
      - oof_ids: fold k (strictly held-out out-of-fold calibration & audit)
      - selection_ids: fold (k + 1) % K (early stopping / checkpoint selection)
      - fit_ids: remaining K - 2 folds (gradient updates)
    When n_folds == 2 (smoke mode): fold k is OOF and the other fold is split 75/25 into fit/selection.
    """
    cp = np.asarray(cp_ids, dtype=np.int64)
    if cp.ndim != 1 or len(np.unique(cp)) != len(cp) or n_folds < 2 or len(cp) < n_folds * 4:
        raise ValueError('Unique cp_ids and valid n_folds >= 2 required')
    perm = np.random.default_rng(seed).permutation(np.sort(cp))
    folds = [np.sort(chunk) for chunk in np.array_split(perm, n_folds)]
    splits = []
    for k in range(n_folds):
        oof = folds[k]
        if n_folds == 2:
            other = np.random.default_rng(seed + 100 + k).permutation(folds[1 - k])
            n_sel = max(2, len(other) // 4)
            sel = np.sort(other[:n_sel])
            fit = np.sort(other[n_sel:])
        else:
            sel = folds[(k + 1) % n_folds]
            fit = np.sort(np.concatenate([folds[j] for j in range(n_folds) if j not in (k, (k + 1) % n_folds)]))
        splits.append(dict(fold=k, fit_ids=fit, selection_ids=sel, oof_ids=oof))
    return splits


class PhyCalRankHead(nn.Module):
    """Two-stream quality-modulated rank-event CDF head."""

    def __init__(self, content_dim: int, phys_dim: int, classes: int, content_hidden: int = 64, phys_hidden: int = 32):
        super().__init__()
        self.content_dim = int(content_dim)
        self.phys_dim = int(phys_dim)
        self.classes = int(classes)
        self.content_hidden = int(content_hidden)
        self.phys_hidden = int(phys_hidden)
        self.content_net = nn.Sequential(
            nn.Linear(content_dim, content_hidden),
            nn.LayerNorm(content_hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(content_hidden, content_hidden),
            nn.SiLU(),
        )
        self.phys_net = nn.Sequential(
            nn.Linear(phys_dim, phys_hidden),
            nn.LayerNorm(phys_hidden),
            nn.SiLU(),
            nn.Linear(phys_hidden, phys_hidden),
            nn.SiLU(),
        )
        # FiLM modulation: physical quality scales & shifts content uncertainty representation.
        self.film = nn.Linear(phys_hidden, 2 * content_hidden)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.head = nn.Linear(content_hidden + phys_hidden, classes)

    def forward(self, content: torch.Tensor, phys: torch.Tensor) -> torch.Tensor:
        hc = self.content_net(content)
        hp = self.phys_net(phys)
        gamma, beta = self.film(hp).chunk(2, dim=-1)
        modulated = hc * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        return self.head(torch.cat((modulated, hp), dim=-1))


def tail_weighted_rps(
    logits: torch.Tensor,
    sorted_scores: torch.Tensor,
    ranks: torch.Tensor,
    tail_weight: float = 3.0,
    center: float = 0.90,
    width: float = 0.12,
) -> torch.Tensor:
    """Strictly proper per-frame weighted RPS emphasizing the conformal tail.

    Cut weights depend ONLY on fixed sorted candidate scores s_(1)..s_(C) (never on Y),
    strictly preserving propriety for every input x.
    """
    p = logits.softmax(dim=1)
    cuts = sorted_scores[:, :-1]
    indicators = (sorted_scores[:, None, :] <= cuts[:, :, None]).to(p.dtype)
    estimated = (p[:, None, :] * indicators).sum(dim=2)
    actual = (sorted_scores.gather(1, ranks[:, None]) <= cuts).to(p.dtype)
    sq_err = (estimated - actual) ** 2
    if tail_weight <= 0.0:
        return sq_err.mean()
    # Scorer's own cumulative probability mass at each candidate cut (strictly a function of x).
    scorer_p = torch.exp(-sorted_scores.detach().clamp(min=0.0, max=40.0))
    scorer_p = scorer_p / scorer_p.sum(dim=1, keepdim=True).clamp(min=1e-12)
    cum_p = torch.cumsum(scorer_p, dim=1)[:, :-1]
    w = 1.0 + float(tail_weight) * torch.exp(-0.5 * ((cum_p - float(center)) / float(width)) ** 2)
    w = w / w.mean(dim=1, keepdim=True).clamp(min=1e-12)
    return (w * sq_err).mean()


def blackwell_monotonicity_loss(
    clean_logits: torch.Tensor,
    noisy_logits: torch.Tensor,
    margin: float = 0.02,
) -> torch.Tensor:
    """Unlabeled Blackwell AWGN degradation stochastic-dominance loss on target A.

    Adding independent AWGN stochastically degrades the true rank:
      E[C_pi(x, k)] >= E[C_pi(T_eta(x), k)] for every rank cut k = 1..C-1.
    """
    c_clean = torch.cumsum(clean_logits.softmax(dim=1), dim=1)[:, :-1]
    c_noisy = torch.cumsum(noisy_logits.softmax(dim=1), dim=1)[:, :-1]
    batch_viol = torch.relu(c_noisy.mean(dim=0) - c_clean.mean(dim=0))
    frame_viol = torch.relu(c_noisy - c_clean - float(margin))
    return (batch_viol ** 2).mean() + 0.25 * (frame_viol ** 2).mean()


def _standardize(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip(((np.asarray(x, dtype=np.float32) - mean) / scale), -12.0, 12.0).astype(np.float32)


def _validation_objective(
    model: PhyCalRankHead,
    val_c: np.ndarray,
    val_p: np.ndarray,
    val_scores: np.ndarray,
    val_ranks: np.ndarray,
    allowed_views: list[int],
    tail_weight: float,
    rank_nll_weight: float,
    device: str,
) -> dict:
    rps_list, nll_list = [], []
    with torch.inference_mode():
        for v in allowed_views:
            z = model(torch.as_tensor(val_c[v], device=device), torch.as_tensor(val_p[v], device=device))
            s = torch.as_tensor(np.sort(val_scores[v], axis=1), device=device)
            y = torch.as_tensor(val_ranks[v], dtype=torch.long, device=device)
            rps_list.append(float(tail_weighted_rps(z, s, y, tail_weight=tail_weight)))
            nll_list.append(float(nn.functional.cross_entropy(z, y)))
    rps = float(np.mean(rps_list))
    nll = float(np.mean(nll_list))
    return dict(
        rps=rps,
        rank_nll=nll,
        clean_rps=rps_list[0],
        clean_rank_nll=nll_list[0],
        objective=rps + float(rank_nll_weight) * nll,
    )


def train_fold_head(
    fit_c: np.ndarray,
    fit_p: np.ndarray,
    fit_scores: np.ndarray,
    fit_ranks: np.ndarray,
    val_c: np.ndarray,
    val_p: np.ndarray,
    val_scores: np.ndarray,
    val_ranks: np.ndarray,
    a_clean_c: np.ndarray,
    a_clean_p: np.ndarray,
    a_noisy_c: np.ndarray,
    a_noisy_p: np.ndarray,
    cfg: dict,
    out: Path,
    identity: str,
    seed: int,
    head: str,
) -> Path:
    """Train one cross-fitting fold of PhyCalRankHead (no target labels or U/T)."""
    spec = head_spec(head)
    allowed = spec['allowed_views']
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / 'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        rec = read_json(meta)
        assert rec['identity'] == identity and file_hash(out / 'best.pt') == rec['best_sha256']
        return out / 'best.pt'

    if fit_c.ndim != 3 or fit_p.ndim != 3 or fit_scores.shape[:2] != fit_c.shape[:2]:
        raise ValueError('Aligned (V, N, D) source fold arrays required')
    if a_noisy_c.ndim != 3 or a_noisy_c.shape[1] != len(a_clean_c):
        raise ValueError('Aligned target A clean and Blackwell noisy pair arrays required')

    seed_all(seed)
    c_ref = fit_c[allowed].reshape(-1, fit_c.shape[-1])
    p_ref = fit_p[allowed].reshape(-1, fit_p.shape[-1])
    c_mean, c_scale = c_ref.mean(0), np.maximum(c_ref.std(0), 0.01)
    p_mean, p_scale = p_ref.mean(0), np.maximum(p_ref.std(0), 0.01)

    fc = _standardize(fit_c, c_mean, c_scale)
    fp = _standardize(fit_p, p_mean, p_scale)
    vc = _standardize(val_c, c_mean, c_scale)
    vp = _standardize(val_p, p_mean, p_scale)
    acc = _standardize(a_clean_c, c_mean, c_scale)
    acp = _standardize(a_clean_p, p_mean, p_scale)
    anc = _standardize(a_noisy_c, c_mean, c_scale)
    anp = _standardize(a_noisy_p, p_mean, p_scale)

    device = cfg['device']
    classes = fit_scores.shape[-1]
    model = PhyCalRankHead(
        fc.shape[-1],
        fp.shape[-1],
        classes,
        content_hidden=int(cfg['content_hidden']),
        phys_hidden=int(cfg['phys_hidden']),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg['head_learning_rate']),
        weight_decay=float(cfg['head_weight_decay']),
    )

    tfc = torch.as_tensor(fc, device=device)
    tfp = torch.as_tensor(fp, device=device)
    tfs = torch.as_tensor(np.sort(fit_scores, axis=2), device=device)
    tfy = torch.as_tensor(fit_ranks, dtype=torch.long, device=device)
    tacc = torch.as_tensor(acc, device=device)
    tacp = torch.as_tensor(acp, device=device)
    tanc = torch.as_tensor(anc, device=device)
    tanp = torch.as_tensor(anp, device=device)

    history = []
    start = 0
    best = float('inf')
    patience_best = float('inf')
    bad = 0
    selected = None
    if (out / 'last.pt').exists():
        saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        assert saved['identity'] == identity
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'])
        history = saved['history']
        start = saved['epoch']
        best = saved['best']
        patience_best = saved['patience_best']
        bad = saved['bad']
        selected = saved['selected_epoch']

    atomic_json(meta, dict(
        status='running',
        identity=identity,
        head=head,
        seed=seed,
        allowed_views=allowed,
        tail_weight=spec['tail_weight'],
        blackwell_mono_used=spec['use_mono'],
        target_A_inputs_used=spec['use_mono'],
        target_U_T_inputs_used=False,
        target_labels_used=False,
        fit_base_frames=int(fit_c.shape[1]),
        selection_base_frames=int(val_c.shape[1]),
    ))

    max_epochs = int(cfg['head_epochs'])
    min_epochs = int(cfg['minimum_epochs'])
    warmup = int(cfg['warmup_epochs'])
    patience = int(cfg['source_patience'])
    min_delta = float(cfg['source_min_delta'])
    batch_size = int(cfg['head_batch'])
    rank_nll_w = float(cfg['rank_nll_weight'])
    mono_w = float(cfg['mono_weight'])
    n_noisy_views = len(a_noisy_c)

    for ep in range(start, max_epochs):
        if ep >= min_epochs and bad >= patience:
            break
        active = ep >= warmup
        model.train()
        rng = np.random.default_rng(seed + ep)
        arng = np.random.default_rng(seed + 1000000 + ep)
        totals = dict(ce=0.0, rps=0.0, mono=0.0)
        count = 0
        # Match 8 view slots per epoch across 6-view and 8-view arms.
        if len(allowed) == 8:
            slots = rng.permutation(allowed)
        else:
            extra = rng.choice(allowed, 8 - len(allowed), replace=False)
            slots = rng.permutation(np.r_[allowed, extra])
        for v in slots:
            order = rng.permutation(fit_c.shape[1])
            for offset in range(0, len(order), batch_size):
                ix = torch.as_tensor(order[offset:offset + batch_size], device=device)
                n = len(ix)
                z = model(tfc[v, ix], tfp[v, ix])
                ce = nn.functional.cross_entropy(z, tfy[v, ix])
                rps = tail_weighted_rps(z, tfs[v, ix], tfy[v, ix], tail_weight=spec['tail_weight'])
                if active and spec['use_mono']:
                    an = min(n, len(a_clean_c))
                    ai = torch.as_tensor(arng.choice(len(a_clean_c), an, replace=False), device=device)
                    nv = int(arng.integers(0, n_noisy_views))
                    za_clean = model(tacc[ai], tacp[ai])
                    za_noisy = model(tanc[nv, ai], tanp[nv, ai])
                    mono = blackwell_monotonicity_loss(za_clean, za_noisy, margin=float(cfg.get('mono_margin', 0.02)))
                else:
                    mono = z.new_zeros(())
                loss = (rps + rank_nll_w * ce + mono_w * mono) if active else ce
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite PhyCal fold objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError('Nonfinite PhyCal fold gradient')
                optimizer.step()
                totals['ce'] += float(ce.detach()) * n
                totals['rps'] += float(rps.detach()) * n
                totals['mono'] += float(mono.detach()) * n
                count += n

        model.eval()
        vm = _validation_objective(model, vc, vp, val_scores, val_ranks, allowed, spec['tail_weight'], rank_nll_w, device)
        obj = vm['objective']
        if not np.isfinite(obj):
            raise FloatingPointError('Nonfinite PhyCal source validation objective')
        if active:
            if obj < best:
                best = obj
                selected = ep + 1
                save_checkpoint(out / 'best.pt', dict(
                    model=model.state_dict(),
                    c_mean=c_mean,
                    c_scale=c_scale,
                    p_mean=p_mean,
                    p_scale=p_scale,
                    content_dim=fc.shape[-1],
                    phys_dim=fp.shape[-1],
                    classes=classes,
                    content_hidden=int(cfg['content_hidden']),
                    phys_hidden=int(cfg['phys_hidden']),
                    head=head,
                    identity=identity,
                    epoch=ep + 1,
                ))
            if obj < patience_best - min_delta:
                patience_best = obj
                bad = 0
            else:
                bad += 1
        history.append(dict(
            epoch=ep + 1,
            phase='risk_fitting' if active else 'warmup',
            **{'train_' + k: val / count for k, val in totals.items()},
            **vm,
            patience_counter=bad,
        ))
        save_checkpoint(out / 'last.pt', dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            rng=rng_state(),
            history=history,
            epoch=ep + 1,
            best=best,
            patience_best=patience_best,
            bad=bad,
            selected_epoch=selected,
            identity=identity,
        ))
        atomic_json(out / 'history.json', history)

    if selected is None:
        raise RuntimeError('No post-warmup checkpoint was selected')
    rec = read_json(meta)
    rec.update(
        status='complete',
        epochs=len(history),
        selected_epoch=selected,
        best_source_objective=best,
        stop_reason='epoch_cap' if len(history) >= max_epochs else 'source_validation_plateau',
        best_sha256=file_hash(out / 'best.pt'),
        history=history,
    )
    atomic_json(meta, rec)
    del model, optimizer, tfc, tfp, tfs, tfy, tacc, tacp, tanc, tanp
    return out / 'best.pt'


def predict_fold_rank_probs(checkpoint: Path, content_x: np.ndarray, phys_x: np.ndarray, device: str = 'cpu') -> np.ndarray:
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = PhyCalRankHead(
        saved['content_dim'],
        saved['phys_dim'],
        saved['classes'],
        saved['content_hidden'],
        saved['phys_hidden'],
    ).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    xc = _standardize(content_x, saved['c_mean'], saved['c_scale'])
    xp = _standardize(phys_x, saved['p_mean'], saved['p_scale'])
    out = []
    with torch.inference_mode():
        for offset in range(0, len(xc), 4096):
            z = model(
                torch.as_tensor(xc[offset:offset + 4096], device=device),
                torch.as_tensor(xp[offset:offset + 4096], device=device),
            )
            out.append(z.cpu().numpy())
    logits = np.concatenate(out, axis=0).astype(np.float64)
    probs = softmax(logits, axis=1)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1.0, atol=1e-6):
        raise FloatingPointError('Invalid predicted rank probabilities')
    return probs / probs.sum(axis=1, keepdims=True)


def fit_physical_weights(
    z_source_views: np.ndarray,
    base_indices: np.ndarray,
    z_target_a: np.ndarray,
    n_views: int,
    min_ess_base: float = 256.0,
    regularization_c: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Low-dimensional physical-space ESS-tempered self-normalized PB-DR weights.

    z_source_views: (M, d_z) across allowed views of source Cp.
    base_indices: (M,) integer index in 0..n_base-1 mapping each view-frame to its base frame.
    z_target_a: (N_A, d_z) unlabeled target A physical state vectors.
    """
    zs = np.asarray(z_source_views, dtype=np.float64)
    za = np.asarray(z_target_a, dtype=np.float64)
    bidx = np.asarray(base_indices, dtype=np.int64)
    if zs.ndim != 2 or za.ndim != 2 or zs.shape[1] != za.shape[1] or len(bidx) != len(zs):
        raise ValueError('Aligned 2D physical vectors and base indices required')
    if not np.isfinite(zs).all() or not np.isfinite(za).all():
        raise ValueError('Finite physical vectors required for PB-DR weight fitting')

    n_base = int(bidx.max()) + 1
    target_ess = min(float(min_ess_base), float(n_base))

    mean = zs.mean(axis=0)
    scale = np.maximum(zs.std(axis=0), 0.01)
    zs_s = np.clip((zs - mean) / scale, -8.0, 8.0)
    za_s = np.clip((za - mean) / scale, -8.0, 8.0)

    x_all = np.concatenate((zs_s, za_s), axis=0)
    y_all = np.concatenate((np.zeros(len(zs_s), dtype=np.int64), np.ones(len(za_s), dtype=np.int64)))
    clf = LogisticRegression(
        C=float(regularization_c),
        solver='lbfgs',
        max_iter=1000,
        class_weight='balanced',
        random_state=int(seed),
    )
    clf.fit(x_all, y_all)
    if clf.n_iter_.max() >= 1000:
        raise RuntimeError('Physical density-ratio logistic regression did not converge')
    # Log-odds relative to balanced prior equals log(p_A(z) / p_S(z)).
    logits = np.clip(clf.decision_function(zs_s), -12.0, 12.0)

    def _weights_and_ess(tau: float) -> tuple[np.ndarray, float]:
        scaled = tau * logits
        scaled = scaled - np.max(scaled)
        w = np.exp(scaled)
        w /= np.sum(w)
        wb = np.bincount(bidx, weights=w, minlength=n_base)
        ess = float(1.0 / max(float(np.sum(wb * wb)), 1e-18))
        return w, ess

    w_full, ess_full = _weights_and_ess(1.0)
    if ess_full >= target_ess:
        tau_star, w_star, ess_star = 1.0, w_full, ess_full
    else:
        # Coarse scan + local bisection finds largest tau in [0, 1] with ESS_base >= target_ess.
        grid = np.linspace(0.0, 1.0, 41)
        lo = 0.0
        hi = 1.0
        for g in grid:
            _, eg = _weights_and_ess(float(g))
            if eg >= target_ess:
                lo = float(g)
            else:
                hi = float(g)
                break
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            _, em = _weights_and_ess(mid)
            if em >= target_ess:
                lo = mid
            else:
                hi = mid
        tau_star = lo
        w_star, ess_star = _weights_and_ess(tau_star)

    view_len = len(zs) // n_views
    view_weights = [float(w_star[v * view_len:(v + 1) * view_len].sum()) for v in range(n_views)]
    raw_ess = float(1.0 / max(float(np.sum(w_star * w_star)), 1e-18))
    diag = dict(
        tau=float(tau_star),
        ess_base=float(ess_star),
        ess_base_untempered=float(ess_full),
        ess_views=raw_ess,
        n_base=n_base,
        n_views=n_views,
        view_weights=view_weights,
        domain_auc_proxy=float(clf.score(x_all, y_all)),
        max_weight_ratio=float(w_star.max() * len(w_star)),
    )
    return w_star, diag


def pivotal_scores(scores: np.ndarray, class_posteriors: np.ndarray, ids: np.ndarray, seed: int) -> np.ndarray:
    """Randomized conditional-CDF pivotal nonconformity score in [0, 1].

    For each frame i and candidate class y:
      tilde_s(x_i, y) = G^-(x_i, s(x_i, y)) + u_i * DeltaG(x_i, s(x_i, y))
    where u_i = sample_uniforms(id_i, seed) is strictly batch- and label-independent.
    """
    s = np.asarray(scores, dtype=np.float64)
    q = np.asarray(class_posteriors, dtype=np.float64)
    if s.ndim != 2 or q.shape != s.shape or len(ids) != len(s):
        raise ValueError('Aligned (N,C) scores, posteriors, and sample IDs required')
    if not np.isfinite(s).all() or not np.isfinite(q).all() or (q < 0).any() or not np.allclose(q.sum(1), 1.0, atol=1e-5):
        raise ValueError('Finite scores and valid probability simplex required')
    q = q / q.sum(axis=1, keepdims=True)
    u = sample_uniforms(np.asarray(ids, dtype=np.int64), int(seed))
    less = (q[:, None, :] * (s[:, None, :] < s[:, :, None])).sum(axis=2)
    eq = (q[:, None, :] * (s[:, None, :] == s[:, :, None])).sum(axis=2)
    return np.clip(less + u[:, None] * eq, 0.0, 1.0)


def phycal_calibration_records(
    scorer_name: str,
    u_scores: np.ndarray,
    u_ids: np.ndarray,
    u_class_posteriors: dict[str, np.ndarray],
    source_clean_scores: np.ndarray,
    source_clean_labels: np.ndarray,
    source_clean_ids: np.ndarray,
    source_oof_clean_posteriors: dict[str, np.ndarray],
    source_all_scores: dict[str, np.ndarray],
    source_all_labels: dict[str, np.ndarray],
    source_all_ids: dict[str, np.ndarray],
    source_oof_all_posteriors: dict[str, np.ndarray],
    pbdr_weights: dict[str, np.ndarray],
    pbdr_diagnostics: dict[str, dict],
    coverages: list[float],
    pivotal_seed: int,
) -> tuple[list[dict], dict[str, dict]]:
    """Pure calibration boundary: no T inputs, target labels, or target SNR.

    Outputs 4 variants per head:
      - {head}_raw: uncorrected target U soft CDF on -log p
      - {head}_source_res: 1024-frame clean OOF constant residual on -log p
      - {head}_pbdr_marginal: low-dim physical-space PB-DR on -log p
      - {head}_pbdr_pivotal: low-dim physical-space PB-DR on pivotal score tilde_s in [0, 1]
    """
    n_u = len(u_scores)
    records = []
    estimates = {}
    clean_ref = SourceReference(source_clean_ids, source_clean_scores, source_clean_labels, np.ones(len(source_clean_ids)))

    for head in HEADS:
        qu = u_class_posteriors[head]
        # 1) Raw and 1024-frame clean-source OOF residual on fixed -log p.
        est_clean = estimate_cdf(u_scores, qu, clean_ref, source_oof_clean_posteriors[head], True)
        raw_cdf = np.clip(est_clean['base'], 0.0, 1.0)
        raw_cdf[-1] = 1.0
        est_raw = dict(grid=est_clean['grid'], projected=raw_cdf, diagnostics={})
        est_sres = dict(grid=est_clean['grid'], projected=est_clean['projected'], diagnostics=est_clean['diagnostics'])

        # 2) Low-dim physical-space PB-DR on fixed -log p (self-normalized via w * len(ss)).
        s_all = source_all_scores[head]
        y_all = source_all_labels[head]
        id_all = source_all_ids[head]
        q_all = source_oof_all_posteriors[head]
        w_pb = np.asarray(pbdr_weights[head], dtype=np.float64)
        w_scaled = w_pb * float(len(s_all))
        pb_ref = SourceReference(id_all, s_all, y_all, w_scaled)
        est_pbdr = estimate_cdf(u_scores, qu, pb_ref, q_all, True)
        pb_diag = dict(**est_pbdr['diagnostics'], **pbdr_diagnostics[head])

        # 3) SNR-Pivotal Conditional-CDF CP with PB-DR in pivotal score space [0, 1].
        piv_u = pivotal_scores(u_scores, qu, u_ids, pivotal_seed)
        # Each view of source Cp uses a deterministic view-offset pivotal seed.
        piv_src_list = []
        n_views = int(pbdr_diagnostics[head]['n_views'])
        n_base = len(s_all) // n_views
        for v in range(n_views):
            sl = slice(v * n_base, (v + 1) * n_base)
            piv_src_list.append(pivotal_scores(s_all[sl], q_all[sl], id_all[sl], pivotal_seed + 1000 * v))
        piv_src = np.concatenate(piv_src_list, axis=0)
        piv_ref = SourceReference(id_all, piv_src, y_all, w_scaled)
        est_piv = estimate_cdf(piv_u, qu, piv_ref, q_all, True)
        piv_diag = dict(**est_piv['diagnostics'], **pbdr_diagnostics[head])

        variants = [
            (head + '_raw', 'marginal', est_raw, {}),
            (head + '_source_res', 'marginal', est_sres, est_sres['diagnostics']),
            (head + '_pbdr_marginal', 'marginal', est_pbdr, pb_diag),
            (head + '_pbdr_pivotal', 'pivotal', est_piv, piv_diag),
        ]
        for method, space, est, diag in variants:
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
    return records, estimates
