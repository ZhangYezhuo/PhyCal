"""PhyCal-Lite Ablation (phycal_lite_v1):
Strictly read-only complexity-accuracy Pareto study comparing 1x-backbone-forward
lightweight variants (phy_analytic_lite: 9-d Z_sub only; phy_zero_probe: 15-d Z_sig only)
and legacy-free pure physics (phy_no_stat: 38-d) against sealed PhyCal-Full (53-d).

Zero sealed parent files, backbone checkpoints, or original A/U/T waveforms are modified.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .phycal_conformal import (
    PHYS_BLOCKS,
    PhyCalRankHead,
    blackwell_monotonicity_loss,
    pivotal_scores,
    predict_fold_rank_probs,
    tail_weighted_rps,
)
from .phycal_multi_coverage import CSPM_TRACKS, RESNET_TRACKS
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
from .rank_calibration import rank_to_class
from .confidence_teachers import contexts
from .view_mixture_calibration import _load_folds
from .training import restore_rng, rng_state, save_checkpoint, seed_all
from .uda_shift_baselines import decode_threshold, threshold_record
from .uda_cdan_sfcp import load_npz
from .unlabeled_cdf import SourceReference, estimate_cdf, scores_from_logits, threshold_from_cdf
from .utils import atomic_json, atomic_npz, digest, environment, file_hash, load_config, log, read_json

LITE_HEADS: tuple[str, ...] = ('phy_analytic_lite', 'phy_zero_probe', 'phy_no_stat')

_OFF_SUB = PHYS_BLOCKS['v5_quality']
_OFF_PH = _OFF_SUB + PHYS_BLOCKS['subspace']
_OFF_NRT = _OFF_PH + PHYS_BLOCKS['phase_orbit']
_OFF_BS = _OFF_NRT + PHYS_BLOCKS['nrt']
_TOTAL_PHYS = _OFF_BS + PHYS_BLOCKS['blindspot']

_SUB_COLS: tuple[int, ...] = tuple(range(_OFF_SUB, _OFF_PH))
_BS_COLS: tuple[int, ...] = tuple(range(_OFF_BS, _TOTAL_PHYS))


def lite_head_spec(head: str) -> dict:
    """Predeclared lightweight ablation feature specifications."""
    if head == 'phy_analytic_lite':
        return dict(
            allowed_views=list(range(8)),
            phys_cols=_SUB_COLS,
            sig_cols=_SUB_COLS,
            snr_cols=((_OFF_SUB + 1, 1.0),),
            tail_weight=3.0,
            use_mono=True,
            extra_backbone_forwards=0,
            uses_blindspot=False,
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
            extra_backbone_forwards=0,
            uses_blindspot=True,
        )
    if head == 'phy_no_stat':
        return dict(
            allowed_views=list(range(8)),
            phys_cols=tuple(range(_OFF_SUB, _TOTAL_PHYS)),
            sig_cols=_SUB_COLS + _BS_COLS,
            snr_cols=((_OFF_SUB + 1, 1.0), (_OFF_BS + 0, 1.0)),
            tail_weight=3.0,
            use_mono=True,
            extra_backbone_forwards=12,
            uses_blindspot=True,
        )
    raise ValueError(f'Unknown PhyCal-Lite head: {head}')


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


def train_lite_fold_head(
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
    """Identical 5-fold cross-fitted PhyCalRankHead training on sliced lite physical features."""
    spec = lite_head_spec(head)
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

    device = cfg['device']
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
        slots = rng.permutation(allowed)
        for v in slots:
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
                    raise FloatingPointError('Nonfinite PhyCal-Lite fold objective')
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
        raise RuntimeError('No post-warmup checkpoint selected for PhyCal-Lite')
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
    del model, optimizer, tfc, tfp, tfs, tfy, tacc, tacp, tanc, tanp
    return out / 'best.pt'


def fit_lite_simplex_weights(
    phys_src_views: np.ndarray,
    phys_target_a: np.ndarray,
    head: str,
    snr_gate_threshold: float = -0.25,
    em_iters: int = 200,
    seed: int = 42,
    device: str = 'cpu',
) -> tuple[np.ndarray, dict]:
    spec = lite_head_spec(head)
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
        n_views=int(n_allowed),
        n_base=int(n_base),
        ess_base=float(n_base),
        view_weights=[float(x) for x in pi_star],
    )
    return w_star, diag


def nested_lite_rps_recalibrate(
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
    spec = lite_head_spec(head)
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


def fit_lite_snr_quantile_oof(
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
    spec = lite_head_spec(head)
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


def lite_calibration_records(
    scorer_name: str,
    u_scores: np.ndarray,
    u_ids: np.ndarray,
    u_cal_cls: dict[str, np.ndarray],
    u_snr_q: dict[str, np.ndarray],
    src_all_s: dict[str, np.ndarray],
    src_all_y: dict[str, np.ndarray],
    src_all_id: dict[str, np.ndarray],
    src_all_q: dict[str, np.ndarray],
    src_all_sq: dict[str, np.ndarray],
    sx_weights: dict[str, np.ndarray],
    sx_diags: dict[str, dict],
    coverages: list[float],
    pivotal_seed: int,
    heads: tuple[str, ...] = LITE_HEADS,
) -> list[dict]:
    """Pure calibration boundary for PhyCal-Lite variants (Marg, SNR, Piv)."""
    n_u = len(u_scores)
    records = []
    for head in heads:
        qu = u_cal_cls[head]
        s_all, y_all, id_all, q_all = src_all_s[head], src_all_y[head], src_all_id[head], src_all_q[head]
        w_sx = np.asarray(sx_weights[head], dtype=np.float64)
        w_scaled = w_sx * float(len(s_all))
        diag = sx_diags[head]

        pb_ref = SourceReference(id_all, s_all, y_all, w_scaled)
        est_marg = estimate_cdf(u_scores, qu, pb_ref, q_all, True)

        piv_u = pivotal_scores(u_scores, qu, u_ids, pivotal_seed)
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

        for method, space, est in (
            (f'{head}_simplex_pbdr_marginal', 'marginal', est_marg),
            (f'{head}_simplex_pivotal', 'pivotal', est_piv),
        ):
            for nom in coverages:
                thr = threshold_from_cdf(est, float(nom), n_u)
                records.append(dict(
                    scorer=scorer_name, head=head, method=method, score_space=space,
                    nominal=float(nom), budget=0, **threshold_record(thr),
                    diagnostics={**est['diagnostics'], **diag},
                ))

        for c_idx, nom in enumerate(coverages):
            u_snrs = snr_adaptive_scores(u_scores, u_snr_q[head][c_idx])
            s_snrs = snr_adaptive_scores(s_all, src_all_sq[head][c_idx])
            est_snr = estimate_cdf(u_snrs, qu, SourceReference(id_all, s_snrs, y_all, w_scaled), q_all, True)
            thr = threshold_from_cdf(est_snr, float(nom), n_u)
            records.append(dict(
                scorer=scorer_name, head=head, method=f'{head}_snr_adaptive', score_space='snr_adaptive',
                nominal=float(nom), budget=0, **threshold_record(thr),
                diagnostics={**est_snr['diagnostics'], **diag},
            ))
    return records


def configuration(path: str = 'configs/phycal_lite.yaml') -> dict:
    return load_config(path)


def snapshot(root: Path, cfg: dict) -> str:
    for p_key, name in (('multialpha_root', 'multialpha'), ('v11_root', 'v11'), ('v10_root', 'v10'), ('cspm_root', 'cspmnet')):
        assert read_json(Path(cfg[p_key]) / 'state.json')['status'] == 'complete', f'Parent {name} incomplete'
    tracked = [
        'cpamc/phycal_conformal.py',
        'cpamc/view_mixture.py',
        'cpamc/unlabeled_cdf.py',
        'cpamc/phycal_lite.py',
        'scripts/evaluate_phycal_lite.py',
        'tests/test_phycal_lite_v1.py',
        'configs/phycal_lite.yaml',
    ]
    implementation = {p: file_hash(Path(p)) for p in tracked}
    identity = digest(dict(config=cfg, implementation=implementation))
    if (root / 'protocol.json').exists():
        assert read_json(root / 'protocol.json')['identity'] == identity, 'Changed protocol: use a new root'
    else:
        atomic_json(root / 'protocol.json', dict(
            identity=identity,
            config=cfg,
            implementation=implementation,
            v10_protocol_sha256=file_hash(Path(cfg['v10_root']) / 'protocol.json'),
            cspm_protocol_sha256=file_hash(Path(cfg['cspm_root']) / 'protocol.json'),
            multialpha_protocol_sha256=file_hash(Path(cfg['multialpha_root']) / 'protocol.json'),
            environment=environment(),
            target_labels_used=False,
            heads=list(cfg['heads']),
            tracks=list(cfg['tracks']),
            coverages=[float(c) for c in cfg['coverages']],
        ))
    return identity


def seal_context(
    directory: Path,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    cfg: dict,
    identity: str,
    v10_seals: dict,
    cspm_seals: dict,
    ma_seals: dict,
) -> None:
    if (directory / 'sealed.json').exists():
        seal = read_json(directory / 'sealed.json')
        assert seal['identity'] == identity
        for name, sha in seal['hashes'].items():
            assert file_hash(directory / name) == sha
        return

    rel = Path(f'seed_{seed}') / dataset / source / target
    v10_root = Path(cfg['v10_root'])
    cspm_root = Path(cfg['cspm_root'])
    ma_root = Path(cfg['multialpha_root'])
    tracks = tuple(cfg['tracks'])
    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    piv_seed = int(cfg['pivotal_seed'])
    di = ('rml22', 'migou_mod').index(dataset)
    device = cfg['device']

    fold_path = v10_root / f'seed_{seed}' / dataset / source / 'kfold_ids.npz'
    folds = _load_folds(fold_path, int(cfg['n_folds']))
    dependencies = {str(fold_path): file_hash(fold_path)}

    # Verify & load sealed source/target bundles.
    v10_seal = read_json(v10_root / rel / 'sealed.json')
    assert file_hash(v10_root / rel / 'sealed.json') == v10_seals[str(rel / 'sealed.json')]
    dependencies[str(v10_root / rel / 'sealed.json')] = v10_seals[str(rel / 'sealed.json')]
    for fn in ('source_bundles.npz', 'target_bundles.npz'):
        assert file_hash(v10_root / rel / fn) == v10_seal['hashes'][fn]
    v10_src = load_npz(v10_root / rel / 'source_bundles.npz')
    v10_tgt = load_npz(v10_root / rel / 'target_bundles.npz')

    cspm_seal = read_json(cspm_root / rel / 'sealed.json')
    assert file_hash(cspm_root / rel / 'sealed.json') == cspm_seals[str(rel / 'sealed.json')]
    dependencies[str(cspm_root / rel / 'sealed.json')] = cspm_seals[str(rel / 'sealed.json')]
    for fn in ('source_bundles.npz', 'target_bundles.npz'):
        assert file_hash(cspm_root / rel / fn) == cspm_seal['hashes'][fn]
    cspm_src = load_npz(cspm_root / rel / 'source_bundles.npz')
    cspm_tgt = load_npz(cspm_root / rel / 'target_bundles.npz')

    ma_seal = read_json(ma_root / rel / 'sealed.json')
    assert file_hash(ma_root / rel / 'sealed.json') == ma_seals[str(rel / 'sealed.json')]
    dependencies[str(ma_root / rel / 'sealed.json')] = ma_seals[str(rel / 'sealed.json')]

    files_to_hash: list[Path] = []

    for tr_idx, track in enumerate(tracks):
        is_cspm = track in CSPM_TRACKS
        src_b = cspm_src if is_cspm else v10_src
        tgt_b = cspm_tgt if is_cspm else v10_tgt

        cp_ids = src_b['ids']
        cp_y = src_b['labels'].astype(np.int64)
        n_base = len(cp_ids)
        ai = tgt_b['a_indices']

        src_scores = src_b[f'{track}_scores'].astype(np.float64)
        src_ranks = src_b[f'{track}_ranks'].astype(np.int64)
        src_content = src_b[f'{track}_content'].astype(np.float32)
        src_phys = src_b[f'{track}_phys'].astype(np.float32)

        tgt_ids = tgt_b['ids']
        tgt_content = tgt_b[f'{track}_content'].astype(np.float32)
        tgt_phys = tgt_b[f'{track}_phys'].astype(np.float32)
        a_noisy_c = tgt_b[f'{track}_a_noisy_content'].astype(np.float32)
        a_noisy_p = tgt_b[f'{track}_a_noisy_phys'].astype(np.float32)
        classes = src_scores.shape[-1]

        tr_dir = directory / track
        tr_dir.mkdir(parents=True, exist_ok=True)
        base_seed = int(cfg['lite_seed']) + tr_idx * 50000 + di * 1000 + 100 * (source == 'high') + 10 * (target == 'high') + seed

        raw_oof_rp, raw_tgt_rp = {}, {}
        cal_oof_rp, cal_tgt_rp = {}, {}
        oof_snr_q, tgt_snr_q = {}, {}
        sx_w, sx_diag = {}, {}

        for h_idx, h in enumerate(heads):
            spec = lite_head_spec(h)
            p_cols = np.asarray(spec['phys_cols'], dtype=np.int64)
            sp_h = src_phys[..., p_cols]
            tp_h = tgt_phys[..., p_cols]
            anp_h = a_noisy_p[..., p_cols]
            h_seed = base_seed + h_idx * 1000

            oof_rp = np.empty((src_scores.shape[0], n_base, classes), dtype=np.float64)
            tgt_fold_rp = []
            for fold in folds:
                k = int(fold['fold'])
                fit_ix = np.searchsorted(cp_ids, fold['fit_ids'])
                val_ix = np.searchsorted(cp_ids, fold['selection_ids'])
                oo_ix = np.searchsorted(cp_ids, fold['oof_ids'])
                ckpt = train_lite_fold_head(
                    src_content[:, fit_ix], sp_h[:, fit_ix], src_scores[:, fit_ix], src_ranks[:, fit_ix],
                    src_content[:, val_ix], sp_h[:, val_ix], src_scores[:, val_ix], src_ranks[:, val_ix],
                    tgt_content[ai], tp_h[ai], a_noisy_c, anp_h,
                    cfg, tr_dir / 'heads' / h / f'fold_{k}', identity, h_seed + 17 * k, h,
                )
                files_to_hash.append(ckpt.parent / 'training.json')
                for v in range(src_scores.shape[0]):
                    oof_rp[v, oo_ix] = predict_fold_rank_probs(ckpt, src_content[v, oo_ix], sp_h[v, oo_ix], device=device)
                tgt_fold_rp.append(predict_fold_rank_probs(ckpt, tgt_content, tp_h, device=device))
            t_rp = np.mean(tgt_fold_rp, axis=0)
            t_rp /= t_rp.sum(axis=1, keepdims=True)
            raw_oof_rp[h], raw_tgt_rp[h] = oof_rp, t_rp

            w_h, d_h = fit_lite_simplex_weights(
                src_phys, tgt_phys[ai], h,
                snr_gate_threshold=float(cfg['snr_gate_threshold']),
                em_iters=int(cfg['em_iters']),
                seed=h_seed + 11,
                device=device,
            )
            sx_w[h], sx_diag[h] = w_h, d_h

            c_oof, c_tgt = nested_lite_rps_recalibrate(
                oof_rp, t_rp, src_scores, src_ranks, src_phys, tgt_phys, cp_ids, folds, h,
                seed=h_seed + 23, device=device,
            )
            cal_oof_rp[h], cal_tgt_rp[h] = c_oof, c_tgt

            oq, tq = fit_lite_snr_quantile_oof(
                src_phys, tgt_phys, src_scores, cp_y, cp_ids, folds, h, cov_list,
                epochs=int(cfg['quantile_epochs']), lr=float(cfg['quantile_lr']),
                weight_decay=float(cfg['quantile_weight_decay']), batch_size=int(cfg['quantile_batch']),
                seed=h_seed + 37, device=device,
            )
            oof_snr_q[h], tgt_snr_q[h] = oq, tq

        # Assemble flattened allowed source views (all 8 views).
        src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq = {}, {}, {}, {}, {}
        for h in heads:
            allowed = lite_head_spec(h)['allowed_views']
            src_all_s[h] = np.concatenate([src_scores[v] for v in allowed], axis=0)
            src_all_y[h] = np.tile(cp_y, len(allowed))
            src_all_id[h] = np.tile(cp_ids, len(allowed))
            src_all_q[h] = np.concatenate([rank_to_class(cal_oof_rp[h][v], src_scores[v]) for v in allowed], axis=0)
            src_all_sq[h] = np.stack(
                [np.concatenate([oof_snr_q[h][ci, v] for v in allowed], axis=0) for ci in range(len(cov_list))],
                axis=0,
            )

        cal_path = tr_dir / 'source_calibration.npz'
        atomic_npz(
            cal_path,
            ids=cp_ids,
            labels=cp_y,
            scores=src_scores,
            cal_oof_rank_posteriors=np.stack([cal_oof_rp[h] for h in heads], axis=0),
            oof_snr_quantiles=np.stack([oof_snr_q[h] for h in heads], axis=0),
            **{f'simplex_weights_{h}': sx_w[h] for h in heads},
        )
        diag_path = tr_dir / 'simplex_diagnostics.json'
        atomic_json(diag_path, dict(scorer=track, diagnostics=sx_diag))
        files_to_hash.extend((cal_path, diag_path))

        for batch in cfg['seeds']:
            mp = ma_root / rel / track / 'predictions' / f'{batch}.npz'
            assert file_hash(mp) == ma_seal['hashes'][f'{track}/predictions/{batch}.npz']
            pf = load_npz(mp, ('ids', 'u', 't', 'logits'))
            ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
            pos = np.searchsorted(tgt_ids, ids)
            np.testing.assert_array_equal(tgt_ids[pos], ids)
            s = scores_from_logits(z)

            q_cal_rank = np.stack([cal_tgt_rp[h][pos] for h in heads], axis=0)
            q_snr_batch = np.stack([tgt_snr_q[h][:, pos] for h in heads], axis=0)
            q_cal_cls = {h: rank_to_class(q_cal_rank[j], s) for j, h in enumerate(heads)}
            q_snr_u = {h: q_snr_batch[j][:, u] for j, h in enumerate(heads)}
            q_snr_t = {h: q_snr_batch[j][:, t] for j, h in enumerate(heads)}

            recs = lite_calibration_records(
                track, s[u], ids[u],
                {h: q_cal_cls[h][u] for h in heads},
                q_snr_u,
                src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                sx_w, sx_diag, cov_list, piv_seed, heads=heads,
            )
            masks = []
            for rec in recs:
                sp = rec['score_space']
                if sp == 'pivotal':
                    masks.append(pivotal_scores(s[t], q_cal_cls[rec['head']][t], ids[t], piv_seed) <= decode_threshold(rec))
                elif sp == 'snr_adaptive':
                    ci = cov_list.index(float(rec['nominal']))
                    masks.append(snr_adaptive_scores(s[t], q_snr_t[rec['head']][ci]) <= decode_threshold(rec))
                else:
                    masks.append(s[t] <= decode_threshold(rec))

            dest = tr_dir / 'predictions' / f'{batch}.npz'
            atomic_npz(
                dest,
                ids=ids, u=u, t=t, logits=z,
                cal_rank_posteriors=q_cal_rank,
                snr_quantiles=q_snr_batch,
                packed_sets=np.packbits(np.stack(masks, axis=0), axis=2),
            )
            atomic_json(dest.with_suffix('.json'), dict(records=recs, target_labels_used=False))
            files_to_hash.extend((dest, dest.with_suffix('.json')))

    atomic_json(directory / 'sealed.json', dict(
        identity=identity,
        hashes={str(p.relative_to(directory)): file_hash(p) for p in files_to_hash},
        dependencies=dependencies,
        target_labels_used=False,
    ))


def _lite_context_worker(args: tuple) -> tuple[str, str]:
    directory, ds, seed, source, target, cfg, identity, v10_seals, cspm_seals, ma_seals, root = args
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        directory.mkdir(parents=True, exist_ok=True)
        seal_context(directory, ds, seed, source, target, cfg, identity, v10_seals, cspm_seals, ma_seals)
        s_path = directory / 'sealed.json'
        return str(s_path.relative_to(root)), file_hash(s_path)


def run(cfg: dict, predict_only: bool = False, smoke: bool = False) -> Path:
    root = Path(cfg['artifact_root'])
    if smoke:
        root = root.parent / (root.name + '_smoke')
        cfg = dict(cfg, artifact_root=str(root), datasets=['rml22'], training_seeds=[42], seeds=[100])
    root.mkdir(parents=True, exist_ok=True)

    with (root / 'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = snapshot(root, cfg)
        torch.set_num_threads(int(cfg['threads']))
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        if not (root / 'predictions_sealed.json').exists():
            v10_seals = read_json(Path(cfg['v10_root']) / 'predictions_sealed.json')['hashes']
            cspm_seals = read_json(Path(cfg['cspm_root']) / 'predictions_sealed.json')['hashes']
            ma_seals = read_json(Path(cfg['multialpha_root']) / 'predictions_sealed.json')['hashes']

            ctx_list = list(contexts(root, cfg))
            if smoke:
                ctx_list = [c for c in ctx_list if c[2] == 'high' and c[3] == 'low']

            seals = {}
            workers = int(cfg.get('workers', 1))
            if workers > 1 and str(cfg['device']) == 'cpu' and len(ctx_list) > 1:
                atomic_json(root / 'state.json', dict(status='sealing_lite_parallel', workers=workers, total=len(ctx_list)))
                tasks = [
                    (directory, ds, seed, source, target, cfg, identity, v10_seals, cspm_seals, ma_seals, root)
                    for ds, seed, source, target, directory in ctx_list
                ]
                with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                    futs = {pool.submit(_lite_context_worker, t): t for t in tasks}
                    done = 0
                    for fut in as_completed(futs):
                        rel_key, sha = fut.result()
                        seals[rel_key] = sha
                        done += 1
                        atomic_json(root / 'state.json', dict(status='sealing_lite_parallel', completed=done, total=len(tasks)))
                        log(f'PhyCal-Lite sealed ({done}/{len(tasks)}): {rel_key}')
                seals = dict(sorted(seals.items()))
            else:
                for ds, seed, source, target, directory in ctx_list:
                    directory.mkdir(parents=True, exist_ok=True)
                    atomic_json(root / 'state.json', dict(
                        status='sealing_lite', dataset=ds, training_seed=seed, source=source, target=target,
                    ))
                    seal_context(directory, ds, seed, source, target, cfg, identity, v10_seals, cspm_seals, ma_seals)
                    s_path = directory / 'sealed.json'
                    seals[str(s_path.relative_to(root))] = file_hash(s_path)
                    log(f'PhyCal-Lite sealed: {ds} seed={seed} {source}->{target}')

            atomic_json(root / 'predictions_sealed.json', dict(
                identity=identity,
                hashes=seals,
                contexts=len(seals),
                tracks=list(cfg['tracks']),
                heads=list(cfg['heads']),
                coverages=[float(c) for c in cfg['coverages']],
                target_labels_used=False,
            ))
            atomic_json(root / 'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))

        if not predict_only:
            from scripts.evaluate_phycal_lite import evaluate
            evaluate(root, cfg, smoke=smoke)
    return root


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/phycal_lite.yaml')
    p.add_argument('--predict-only', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    cfg = configuration(args.config)
    with threadpool_limits(limits=int(cfg['threads'])):
        run(cfg, predict_only=args.predict_only, smoke=args.smoke)


if __name__ == '__main__':
    main()
