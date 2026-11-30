"""Shared PhyCal head training and prediction routines for the closed-set OTA stages."""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .phycal_baselines import compute_batch_baselines
from .phycal_conformal import (
    PHYS_BLOCKS,
    PhyCalRankHead,
    blackwell_monotonicity_loss,
    kfold_base_splits,
    pivotal_scores,
    predict_fold_rank_probs,
    tail_weighted_rps,
)
from .view_mixture import (
    _PinballQuantileMLP,
    _apply_mixture_rps_params,
    _fit_pure_rps_view_params,
    compute_snr_shift_delta,
    fit_view_classifier,
    predict_view_posterior,
    snr_adaptive_scores,
    solve_view_simplex_em,
)
from .scores import conformal_quantile
from .shift_calibrators import fit_ot_cdf
from .view_mixture_calibration import _load_folds
from .training import save_checkpoint, seed_all
from .uda_shift_baselines import decode_threshold, threshold_record
from .uda_cdan_sfcp import load_npz
from .unlabeled_cdf import SourceReference, estimate_cdf, scores_from_logits, threshold_from_cdf
from .utils import atomic_json, atomic_npz, file_hash, read_json
from .wireless_probes import CHANNEL_VIEWS

SIM2REAL_TRACKS: tuple[str, ...] = ('split_cdan', 'original', 'cspmnet_phy_cdan', 'cspmnet_source')

_OFF_SUB = PHYS_BLOCKS['v5_quality']
_OFF_PH = _OFF_SUB + PHYS_BLOCKS['subspace']
_OFF_NRT = _OFF_PH + PHYS_BLOCKS['phase_orbit']
_OFF_BS = _OFF_NRT + PHYS_BLOCKS['nrt']
_TOTAL_PHYS = _OFF_BS + PHYS_BLOCKS['blindspot']

_V5_COLS: tuple[int, ...] = tuple(range(_OFF_SUB))
_SUB_COLS: tuple[int, ...] = tuple(range(_OFF_SUB, _OFF_PH))
_BS_COLS: tuple[int, ...] = tuple(range(_OFF_BS, _TOTAL_PHYS))


def unified_head_spec(head: str) -> dict:
    """Unified feature & view specification for PhyCal-Lite, PhyCal-Full, and cf_v5feat."""
    if head == 'phy_analytic_lite':
        return dict(
            allowed_views=list(range(8)),
            phys_cols=_SUB_COLS,
            sig_cols=_SUB_COLS,
            snr_cols=((_OFF_SUB + 1, 1.0),),
            tail_weight=3.0,
            use_mono=True,
        )
    if head == 'phy_zero_probe':
        zsig = _SUB_COLS + _BS_COLS
        return dict(
            allowed_views=list(range(8)),
            phys_cols=zsig,
            sig_cols=zsig,
            snr_cols=((_OFF_SUB + 1, 1.0), (_OFF_BS + 0, 1.0)),
            tail_weight=3.0,
            use_mono=True,
        )
    if head == 'phy_full':
        return dict(
            allowed_views=list(range(8)),
            phys_cols=tuple(range(_TOTAL_PHYS)),
            sig_cols=_SUB_COLS + _BS_COLS,
            snr_cols=((_OFF_SUB + 1, 1.0), (_OFF_BS + 0, 1.0)),
            tail_weight=3.0,
            use_mono=True,
        )
    if head == 'cf_v5feat':
        return dict(
            allowed_views=list(range(6)),
            phys_cols=_V5_COLS,
            sig_cols=_V5_COLS,
            snr_cols=((9, 1.0), (13, -1.0)),
            tail_weight=0.0,
            use_mono=False,
        )
    raise ValueError(f'Unknown unified PhyCal head: {head}')


def _std(x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip(((np.asarray(x, dtype=np.float32) - mu) / sd), -12.0, 12.0).astype(np.float32)


def _val_obj(
    model: PhyCalRankHead,
    vc: np.ndarray,
    vp: np.ndarray,
    vscores: np.ndarray,
    vranks: np.ndarray,
    allowed: list[int],
    tail_weight: float,
    rank_nll_w: float,
    device: str,
) -> dict:
    rps_l, nll_l = [], []
    with torch.inference_mode():
        for v in allowed:
            z = model(torch.as_tensor(vc[v], device=device), torch.as_tensor(vp[v], device=device))
            s = torch.as_tensor(np.sort(vscores[v], axis=1), device=device)
            y = torch.as_tensor(vranks[v], dtype=torch.long, device=device)
            rps_l.append(float(tail_weighted_rps(z, s, y, tail_weight=tail_weight)))
            nll_l.append(float(torch.nn.functional.cross_entropy(z, y)))
    rps = float(np.mean(rps_l))
    nll = float(np.mean(nll_l))
    return dict(rps=rps, rank_nll=nll, objective=rps + float(rank_nll_w) * nll)


def train_unified_fold_head(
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
    device: str = 'cpu',
) -> Path:
    """5-fold cross-fitted PhyCalRankHead training for any unified head spec."""
    spec = unified_head_spec(head)
    allowed = spec['allowed_views']
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / 'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        rec = read_json(meta)
        assert rec['identity'] == identity and file_hash(out / 'best.pt') == rec['best_sha256']
        return out / 'best.pt'

    seed_all(seed)
    c_ref = fit_c[allowed].reshape(-1, fit_c.shape[-1])
    p_ref = fit_p[allowed].reshape(-1, fit_p.shape[-1])
    c_mean, c_scale = c_ref.mean(0), np.maximum(c_ref.std(0), 0.01)
    p_mean, p_scale = p_ref.mean(0), np.maximum(p_ref.std(0), 0.01)

    fc, fp = _std(fit_c, c_mean, c_scale), _std(fit_p, p_mean, p_scale)
    vc, vp = _std(val_c, c_mean, c_scale), _std(val_p, p_mean, p_scale)
    acc, acp = _std(a_clean_c, c_mean, c_scale), _std(a_clean_p, p_mean, p_scale)
    anc, anp = _std(a_noisy_c, c_mean, c_scale), _std(a_noisy_p, p_mean, p_scale)

    classes = fit_scores.shape[-1]
    model = PhyCalRankHead(
        fc.shape[-1], fp.shape[-1], classes,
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

    max_epochs = int(cfg['head_epochs'])
    min_epochs = int(cfg['minimum_epochs'])
    warmup = int(cfg['warmup_epochs'])
    patience = int(cfg['source_patience'])
    min_delta = float(cfg['source_min_delta'])
    batch_size = int(cfg['head_batch'])
    rank_nll_w = float(cfg['rank_nll_weight'])
    mono_w = float(cfg['mono_weight'])
    mono_margin = float(cfg['mono_margin'])
    n_noisy_views = len(a_noisy_c)

    best = float('inf')
    patience_best = float('inf')
    bad = 0
    selected = None
    epochs_run = 0

    for ep in range(max_epochs):
        if ep >= min_epochs and bad >= patience:
            break
        epochs_run = ep + 1
        active = ep >= warmup
        model.train()
        rng = np.random.default_rng(seed + ep)
        arng = np.random.default_rng(seed + 1000000 + ep)
        for v in rng.permutation(allowed):
            order = rng.permutation(fit_c.shape[1])
            for offset in range(0, len(order), batch_size):
                ix = torch.as_tensor(order[offset:offset + batch_size], device=device)
                n = len(ix)
                z = model(tfc[v, ix], tfp[v, ix])
                ce = torch.nn.functional.cross_entropy(z, tfy[v, ix])
                rps = tail_weighted_rps(z, tfs[v, ix], tfy[v, ix], tail_weight=spec['tail_weight'])
                if active and spec['use_mono']:
                    an = min(n, len(a_clean_c))
                    ai = torch.as_tensor(arng.choice(len(a_clean_c), an, replace=False), device=device)
                    nv = int(arng.integers(0, n_noisy_views))
                    mono = blackwell_monotonicity_loss(
                        model(tacc[ai], tacp[ai]),
                        model(tanc[nv, ai], tanp[nv, ai]),
                        margin=mono_margin,
                    )
                else:
                    mono = z.new_zeros(())
                loss = (rps + rank_nll_w * ce + mono_w * mono) if active else ce
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite unified PhyCal fold objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        model.eval()
        vm = _val_obj(model, vc, vp, val_scores, val_ranks, allowed, spec['tail_weight'], rank_nll_w, device)
        obj = vm['objective']
        if active:
            if obj < best:
                best = obj
                selected = ep + 1
                save_checkpoint(out / 'best.pt', dict(
                    model=model.state_dict(),
                    c_mean=c_mean, c_scale=c_scale, p_mean=p_mean, p_scale=p_scale,
                    content_dim=fc.shape[-1], phys_dim=fp.shape[-1], classes=classes,
                    content_hidden=int(cfg['content_hidden']), phys_hidden=int(cfg['phys_hidden']),
                    head=head, identity=identity, epoch=ep + 1,
                ))
            if obj < patience_best - min_delta:
                patience_best = obj
                bad = 0
            else:
                bad += 1

    if selected is None:
        raise RuntimeError(f'No post-warmup checkpoint selected for {head}')
    atomic_json(meta, dict(
        status='complete',
        identity=identity,
        head=head,
        seed=seed,
        epochs=epochs_run,
        selected_epoch=selected,
        best_source_objective=best,
        stop_reason='epoch_cap' if epochs_run >= max_epochs else 'source_validation_plateau',
        best_sha256=file_hash(out / 'best.pt'),
        target_labels_used=False,
    ))
    return out / 'best.pt'


def fit_unified_simplex_weights(
    phys_src_views: np.ndarray,
    phys_target_a: np.ndarray,
    head: str,
    snr_gate_threshold: float = -0.25,
    em_iters: int = 200,
    seed: int = 42,
    device: str = 'cpu',
) -> tuple[np.ndarray, dict]:
    spec = unified_head_spec(head)
    allowed = spec['allowed_views']
    sig_cols = np.asarray(spec['sig_cols'], dtype=np.int64)
    n_allowed = len(allowed)
    n_base = phys_src_views.shape[1]

    z_src = phys_src_views[allowed][:, :, sig_cols].astype(np.float64)
    z_a = phys_target_a[:, sig_cols].astype(np.float64)
    delta_snr = compute_snr_shift_delta(phys_src_views[0], phys_target_a, spec['snr_cols'])

    vclf = fit_view_classifier(z_src, seed=seed, device=device)
    p_a = predict_view_posterior(vclf, z_a, device=device)
    pi_em = solve_view_simplex_em(p_a, max_iter=em_iters)

    projected = bool(delta_snr >= float(snr_gate_threshold))
    if projected:
        pi_star = np.zeros(n_allowed, dtype=np.float64)
        pi_star[0] = 1.0
    else:
        pi_star = pi_em.copy()

    w_star = np.repeat(pi_star / float(n_base), n_base)
    w_star /= max(float(w_star.sum()), 1e-18)
    diag = dict(
        delta_snr_sd=float(delta_snr),
        semigroup_projected_clean=projected,
        view_clf_train_acc=float(vclf['train_acc']),
        n_views=int(n_allowed),
        n_base=int(n_base),
        ess_base=float(n_base),
        view_weights=[float(x) for x in pi_star],
        raw_em_weights=[float(x) for x in pi_em],
    )
    return w_star, diag


def nested_unified_rps_recalibrate(
    oof_rp: np.ndarray,
    tgt_rp: np.ndarray,
    src_scores: np.ndarray,
    src_ranks: np.ndarray,
    phys_src_views: np.ndarray,
    phys_tgt: np.ndarray,
    cp_ids: np.ndarray,
    folds: list[dict],
    head: str,
    seed: int = 42,
    device: str = 'cpu',
) -> tuple[np.ndarray, np.ndarray]:
    spec = unified_head_spec(head)
    allowed = spec['allowed_views']
    sig_cols = np.asarray(spec['sig_cols'], dtype=np.int64)
    n_base = oof_rp.shape[1]

    log_oof = np.log(np.clip(oof_rp.astype(np.float64), 1e-7, 1.0))
    log_tgt = np.log(np.clip(tgt_rp.astype(np.float64), 1e-7, 1.0))
    z_src_all = phys_src_views[:, :, sig_cols].astype(np.float64)
    z_tgt = phys_tgt[:, sig_cols].astype(np.float64)

    recal_oof = np.empty_like(oof_rp, dtype=np.float64)
    tgt_folds = []
    for fold in folds:
        k = int(fold['fold'])
        oo = np.searchsorted(cp_ids, fold['oof_ids'])
        tr = np.setdiff1d(np.arange(n_base), oo)
        vclf_k = fit_view_classifier(z_src_all[allowed][:, tr], seed=seed + 31 * k, device=device)
        a_v, b_v = _fit_pure_rps_view_params(log_oof[allowed][:, tr], src_scores[allowed][:, tr], src_ranks[allowed][:, tr])
        p_oo = predict_view_posterior(vclf_k, z_src_all[:, oo], device=device)
        recal_oof[:, oo] = _apply_mixture_rps_params(log_oof[:, oo], p_oo, a_v, b_v)
        p_t = predict_view_posterior(vclf_k, z_tgt, device=device)
        tgt_folds.append(_apply_mixture_rps_params(log_tgt, p_t, a_v, b_v))

    recal_tgt = np.mean(tgt_folds, axis=0)
    recal_tgt /= recal_tgt.sum(axis=1, keepdims=True)
    return recal_oof, recal_tgt


def fit_unified_snr_quantile_oof(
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
    spec = unified_head_spec(head)
    allowed = spec['allowed_views']
    sig_cols = np.asarray(spec['sig_cols'], dtype=np.int64)
    n_views_total, n_base, _ = src_scores.shape
    taus = np.asarray([float(c) for c in coverages], dtype=np.float32)
    n_q = len(taus)

    z_src_all = phys_src_views[:, :, sig_cols].astype(np.float64)
    z_tgt = phys_tgt[:, sig_cols].astype(np.float64)
    true_s = src_scores[:, np.arange(n_base), src_labels].astype(np.float64)
    y_log = np.log1p(np.maximum(true_s, 0.0)).astype(np.float32)

    oof_q = np.empty((n_q, n_views_total, n_base), dtype=np.float64)
    tgt_preds = []
    tau_t = torch.as_tensor(taus, device=device)[None, :]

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
                cross = torch.relu(pred[:, :-1] - pred[:, 1:]).pow(2).mean() if n_q > 1 else pred.new_zeros(())
                loss = pinball + 0.5 * cross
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
            out_t = [net(torch.as_tensor(x_t[off:off + 4096], device=device)).cpu().numpy() for off in range(0, len(x_t), 4096)]
            p_t = np.concatenate(out_t, axis=0)
            p_t = np.maximum(np.maximum.accumulate(p_t, axis=1), 0.0)
            tgt_preds.append(p_t.T)

    return oof_q, np.mean(tgt_preds, axis=0)


def compute_track_batch_predictions(
    track: str,
    heads: tuple[str, ...],
    src_clean_logits: np.ndarray,
    src_labels: np.ndarray,
    src_ids: np.ndarray,
    w_cp: np.ndarray,
    u_logits: np.ndarray,
    t_logits: np.ndarray,
    u_ids: np.ndarray,
    t_ids: np.ndarray,
    w_t: np.ndarray,
    sfcp_ind_u: np.ndarray,
    ot_weights: np.ndarray,
    ot_diag: dict,
    pseudocal_info: dict,
    wcp_diag: dict,
    u_cal_cls: dict[str, np.ndarray],
    t_cal_cls: dict[str, np.ndarray],
    u_snr_q: dict[str, np.ndarray],
    t_snr_q: dict[str, np.ndarray],
    src_all_s: dict[str, np.ndarray],
    src_all_y: dict[str, np.ndarray],
    src_all_id: dict[str, np.ndarray],
    src_all_q: dict[str, np.ndarray],
    src_all_sq: dict[str, np.ndarray],
    sx_weights: dict[str, np.ndarray],
    sx_diags: dict[str, dict],
    coverages: list[float],
    pivotal_seed: int,
    aps_seed: int,
    raps_k: int,
    raps_reg: float,
) -> tuple[list[dict], np.ndarray]:
    """Pure, deterministic calibration & prediction mask boundary (ZERO target labels!).

    Outputs all 12 unified unlabeled baselines + (len(heads) * 3) PhyCal methods
    across all nominal coverage levels.
    """
    src_clean_scores = scores_from_logits(src_clean_logits)
    u_scores = scores_from_logits(u_logits)
    t_scores = scores_from_logits(t_logits)
    src_y = np.asarray(src_labels, dtype=np.int64)
    src_actual = src_clean_scores[np.arange(len(src_y)), src_y]
    n_u = len(u_scores)

    # 1) Core baselines: source_lac, raw_soft, sfcp_independent.
    ref = SourceReference(src_ids, src_clean_scores, src_y, np.ones(len(src_ids)))
    p_u = softmax(np.asarray(u_logits, dtype=np.float64), axis=1)
    dummy_ps = np.full_like(src_clean_scores, 1.0 / float(src_clean_scores.shape[1]), dtype=np.float64)
    raw = estimate_cdf(u_scores, p_u, ref, dummy_ps, False)
    sfcp_s = u_scores[np.arange(n_u), np.asarray(sfcp_ind_u, dtype=np.int64)]

    records: list[dict] = []
    masks: list[np.ndarray] = []

    for nom in [float(c) for c in coverages]:
        for m_name, thr in (
            ('source_lac', conformal_quantile(src_actual, 1.0 - nom)),
            ('raw_soft', threshold_from_cdf(raw, nom, n_u)),
            ('sfcp_independent', conformal_quantile(sfcp_s, 1.0 - nom)),
        ):
            rec = dict(
                scorer=track, head='baseline', method=m_name, score_space='marginal',
                nominal=nom, budget=0, **threshold_record(thr), diagnostics={},
            )
            records.append(rec)
            masks.append(t_scores <= decode_threshold(rec))

    # 2) Extended unified baselines: wcp, dr_raw, ot_cp, ecp, qtc, pseudocal_soft/topp, source_aps/raps.
    ext_recs, ext_masks = compute_batch_baselines(
        track, src_clean_logits, src_y, src_ids, w_cp,
        u_logits, t_logits, t_ids, w_t,
        ot_weights, ot_diag, pseudocal_info, wcp_diag,
        coverages, aps_seed, raps_k, raps_reg,
    )
    records.extend(ext_recs)
    masks.extend(list(ext_masks))

    # 3) PhyCal-CP family (all heads x {simplex_pbdr_marginal, simplex_pivotal, snr_adaptive}).
    for head in heads:
        qu = u_cal_cls[head]
        qt = t_cal_cls[head]
        s_all, y_all, id_all, q_all = src_all_s[head], src_all_y[head], src_all_id[head], src_all_q[head]
        w_sx = np.asarray(sx_weights[head], dtype=np.float64)
        w_scaled = w_sx * float(len(s_all))
        diag = sx_diags[head]

        pb_ref = SourceReference(id_all, s_all, y_all, w_scaled)
        est_marg = estimate_cdf(u_scores, qu, pb_ref, q_all, True)

        piv_u = pivotal_scores(u_scores, qu, u_ids, pivotal_seed)
        piv_t = pivotal_scores(t_scores, qt, t_ids, pivotal_seed)
        n_views = int(diag['n_views'])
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
        est_piv = estimate_cdf(piv_u, qu, piv_ref, q_all, True)

        for method, space, est, t_sc in (
            (f'{head}_simplex_pbdr_marginal', 'marginal', est_marg, t_scores),
            (f'{head}_simplex_pivotal', 'pivotal', est_piv, piv_t),
        ):
            for nom in [float(c) for c in coverages]:
                thr = threshold_from_cdf(est, nom, n_u)
                rec = dict(
                    scorer=track, head=head, method=method, score_space=space,
                    nominal=nom, budget=0, **threshold_record(thr),
                    diagnostics={**est['diagnostics'], **diag},
                )
                records.append(rec)
                masks.append(t_sc <= decode_threshold(rec))

        for c_idx, nom in enumerate([float(c) for c in coverages]):
            u_snrs = snr_adaptive_scores(u_scores, u_snr_q[head][c_idx])
            t_snrs = snr_adaptive_scores(t_scores, t_snr_q[head][c_idx])
            s_snrs = snr_adaptive_scores(s_all, src_all_sq[head][c_idx])
            est_snr = estimate_cdf(u_snrs, qu, SourceReference(id_all, s_snrs, y_all, w_scaled), q_all, True)
            thr = threshold_from_cdf(est_snr, nom, n_u)
            rec = dict(
                scorer=track, head=head, method=f'{head}_snr_adaptive', score_space='snr_adaptive',
                nominal=nom, budget=0, **threshold_record(thr),
                diagnostics={**est_snr['diagnostics'], **diag},
            )
            records.append(rec)
            masks.append(t_snrs <= decode_threshold(rec))

    return records, np.stack(masks, axis=0)


def _cpu_worker_init() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    threadpool_limits(limits=1)


def _train_track_phycal_task(
    directory_str: str,
    seed: int,
    target: str,
    track: str,
    folds_path_str: str | None,
    cfg: dict,
    identity: str,
) -> tuple[int, str, str, dict]:
    """CPU worker: 5-fold PhyCalRankHead (all 4 heads) + View-Simplex EM + nested RPS + 6-level Pinball MLP."""
    directory = Path(directory_str)
    tr_dir = directory / track
    tr_dir.mkdir(parents=True, exist_ok=True)
    cal_npz = tr_dir / 'phycal_calibration.npz'
    cal_json = tr_dir / 'phycal_calibration.json'
    if cal_npz.exists() and cal_json.exists():
        meta = read_json(cal_json)
        if meta['identity'] == identity and file_hash(cal_npz) == meta['sha256']:
            return seed, target, track, meta

    src_bundle = load_npz(directory / 'source_bundles.npz')
    tgt_bundle = load_npz(directory / 'target_bundles.npz')
    cp_ids = src_bundle['ids']
    cp_y = src_bundle['labels'].astype(np.int64)
    n_base = len(cp_ids)
    n_views = len(CHANNEL_VIEWS)
    ai = tgt_bundle['a_indices']

    if folds_path_str is not None:
        folds = _load_folds(Path(folds_path_str), int(cfg['n_folds']))
    else:
        folds = kfold_base_splits(cp_ids, int(cfg['n_folds']), 20261120 + int(seed))

    full_src_c = src_bundle[f'{track}_content']
    full_src_p = src_bundle[f'{track}_phys']
    full_src_s = src_bundle[f'{track}_scores']
    full_src_r = src_bundle[f'{track}_ranks']
    classes = full_src_s.shape[-1]

    full_tgt_c = tgt_bundle[f'{track}_content']
    full_tgt_p = tgt_bundle[f'{track}_phys']
    full_a_nc = tgt_bundle[f'{track}_a_noisy_content']
    full_a_np = tgt_bundle[f'{track}_a_noisy_phys']

    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    t_idx = 0 if target in ('low', 'los') else 1
    tr_idx = SIM2REAL_TRACKS.index(track)
    base_seed = int(cfg['head_seed_offset']) + int(seed) * 10000 + t_idx * 1000 + tr_idx * 200

    out_arrays = dict(cp_ids=cp_ids, cp_labels=cp_y, query_ids=tgt_bundle['ids'])
    sx_diags = {}
    head_ckpts = {}

    for h_idx, head in enumerate(heads):
        spec = unified_head_spec(head)
        cols = np.asarray(spec['phys_cols'], dtype=np.int64)
        src_p = full_src_p[..., cols]
        tgt_p = full_tgt_p[..., cols]
        a_np = full_a_np[..., cols]

        oof_rp = np.empty((n_views, n_base, classes), dtype=np.float64)
        tgt_fold_preds = []
        ckpts_meta = {}
        for fold in folds:
            k = int(fold['fold'])
            fit_pos = np.searchsorted(cp_ids, fold['fit_ids'])
            sel_pos = np.searchsorted(cp_ids, fold['selection_ids'])
            oof_pos = np.searchsorted(cp_ids, fold['oof_ids'])
            fold_seed = base_seed + h_idx * 50 + k * 7
            ckpt = train_unified_fold_head(
                full_src_c[:, fit_pos], src_p[:, fit_pos], full_src_s[:, fit_pos], full_src_r[:, fit_pos],
                full_src_c[:, sel_pos], src_p[:, sel_pos], full_src_s[:, sel_pos], full_src_r[:, sel_pos],
                full_tgt_c[ai], tgt_p[ai], full_a_nc, a_np,
                cfg, tr_dir / 'heads' / head / f'fold_{k}', identity, fold_seed, head, device='cpu',
            )
            ckpts_meta[f'fold_{k}'] = dict(path=str(ckpt), sha256=file_hash(ckpt))
            oof_c_flat = full_src_c[:, oof_pos].reshape(-1, full_src_c.shape[-1])
            oof_p_flat = src_p[:, oof_pos].reshape(-1, src_p.shape[-1])
            oof_pred = predict_fold_rank_probs(ckpt, oof_c_flat, oof_p_flat, 'cpu')
            oof_rp[:, oof_pos] = oof_pred.reshape(n_views, len(oof_pos), classes)
            tgt_fold_preds.append(predict_fold_rank_probs(ckpt, full_tgt_c, tgt_p, 'cpu'))

        tgt_rp = np.mean(tgt_fold_preds, axis=0)
        head_ckpts[head] = ckpts_meta

        h_seed = base_seed + h_idx * 100 + 77
        w_sx, s_diag = fit_unified_simplex_weights(
            full_src_p, full_tgt_p[ai], head,
            snr_gate_threshold=float(cfg['snr_gate_threshold']),
            em_iters=int(cfg['em_iters']),
            seed=h_seed,
            device='cpu',
        )
        recal_oof, recal_tgt = nested_unified_rps_recalibrate(
            oof_rp, tgt_rp, full_src_s, full_src_r,
            full_src_p, full_tgt_p, cp_ids, folds, head,
            seed=h_seed + 13, device='cpu',
        )
        oof_sq, tgt_sq = fit_unified_snr_quantile_oof(
            full_src_p, full_tgt_p, full_src_s, cp_y,
            cp_ids, folds, head, cov_list,
            epochs=int(cfg['quantile_epochs']),
            lr=float(cfg['quantile_lr']),
            weight_decay=float(cfg['quantile_weight_decay']),
            batch_size=int(cfg['quantile_batch']),
            seed=h_seed + 29, device='cpu',
        )
        out_arrays[f'{head}_recal_oof_rp'] = recal_oof.astype(np.float64)
        out_arrays[f'{head}_recal_tgt_rp'] = recal_tgt.astype(np.float64)
        out_arrays[f'{head}_oof_snr_q'] = oof_sq.astype(np.float64)
        out_arrays[f'{head}_tgt_snr_q'] = tgt_sq.astype(np.float64)
        out_arrays[f'{head}_simplex_weights'] = w_sx.astype(np.float64)
        sx_diags[head] = s_diag

    atomic_npz(cal_npz, **out_arrays)
    meta = dict(
        identity=identity,
        seed=seed,
        target=target,
        track=track,
        sha256=file_hash(cal_npz),
        simplex_diagnostics=sx_diags,
        head_checkpoints=head_ckpts,
        target_labels_used=False,
    )
    atomic_json(cal_json, meta)
    return seed, target, track, meta


def _ot_worker(src_actual: np.ndarray, u_scores: np.ndarray, ot_cfg: dict, seed: int) -> tuple[np.ndarray, dict]:
    return fit_ot_cdf(src_actual, u_scores, ot_cfg, seed)
