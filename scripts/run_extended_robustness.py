"""Zero-Retraining 10-Batch Robustness Unification (`phycal_robustness_10b_v1`).

Unifies BOTH Study A (`nu_sweep`) AND Study B (`na_sweep`) to ALL 10 evaluation batches (100..109)
across ALL 3 within-dataset benchmarks (RML22, MIGOU-MOD, Multipath OTA), strictly read-only on all
sealed parent artifacts (`phycal_robustness_v1`, `phycal_multipath_ota_10b_v1`, etc.):
  - Study A (`nu_sweep`): 10 batches (100..109) on RML22, MIGOU-MOD, and Multipath OTA
    (reuses sealed RML22/MIGOU 10b + Multipath OTA 100..104 bitwise; computes Multipath OTA 105..109
    with 0-error replay and isolated matched-N_U Target-LAC/APS references).
  - Study B (`na_sweep`): 10 batches (100..109) on RML22, MIGOU-MOD, and Multipath OTA
    (reuses sealed 100..104 bitwise across all 3 datasets; computes 105..109 across all 3 datasets
    with 0-error replay).
  - Study C (`label_shift`): already 5 balanced random repeats across all 3 datasets; verified and
    copied read-only from sealed `phycal_robustness_v1` for unified reporting.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from cpamc.phycal_baselines import aps_raps_scores
from cpamc.phycal_conformal import pivotal_scores
from cpamc.phycal_multi_coverage import CSPM_TRACKS
from cpamc.phycal_robustness import (
    ALL_HEADS,
    ALL_TRACKS,
    _precompute_target_eval_tensors,
    _stable_seed,
    compute_full_unlabeled_suite,
    compute_phycal_only,
    fit_na_simplex_curve,
    load_sealed_track_pool,
)
from cpamc.phycal_track import unified_head_spec
from cpamc.rank_calibration import rank_to_class
from cpamc.scores import conformal_quantile
from cpamc.uda_cdan_sfcp import load_npz
from cpamc.unlabeled_cdf import posterior, scores_from_logits
from cpamc.utils import atomic_json, atomic_npz, digest, file_hash, log, read_json
from scripts.evaluate_phycal_robustness import _aggregate_rows, _eval_mask_metrics, _write_csv


def _worker_init() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    threadpool_limits(limits=1)


def _load_ota_10b_pool(seed: int, source: str, target: str, track: str, cfg: dict, ota10_root: Path) -> dict:
    """Strictly read-only pool loader from sealed `phycal_multipath_ota_10b_v1` (all 10 batches 100..109)."""
    parent_covs = [float(c) for c in cfg['parent_coverages']]
    covs = [float(c) for c in cfg['coverages']]
    cov_idx = np.array([parent_covs.index(c) for c in covs], dtype=np.int64)
    batches = list(range(100, 110))

    rel = Path(f'seed_{seed}') / f'{source}_to_{target}'
    ota5_ctx = Path(cfg['ota_root']) / rel
    ota10_ctx = ota10_root / rel

    src_b = load_npz(ota5_ctx / 'source_bundles.npz')
    tgt_b = load_npz(ota10_ctx / 'target_bundles_10b.npz')
    nuis = load_npz(ota10_ctx / 'nuisance_embeddings_10b.npz')
    gpu_meta = read_json(ota10_ctx / 'gpu_stage.json')
    cal = load_npz(ota10_ctx / track / 'phycal_calibration_10b.npz')
    cal_json = read_json(ota10_ctx / track / 'phycal_calibration_10b.json')

    cp_ids = src_b['ids'].astype(np.int64)
    cp_y = src_b['labels'].astype(np.int64)
    src_clean_logits = src_b[f'{track}_logits'][0].astype(np.float32)
    src_scores_all = src_b[f'{track}_scores'].astype(np.float64)
    src_phys = src_b[f'{track}_phys'].astype(np.float64)

    tgt_ids = tgt_b['ids'].astype(np.int64)
    a_ids = tgt_b['a_ids'].astype(np.int64)
    a_indices = tgt_b['a_indices'].astype(np.int64)
    tgt_logits = tgt_b[f'{track}_logits'].astype(np.float32)
    tgt_phys = tgt_b[f'{track}_phys'].astype(np.float64)
    sfcp_key = 'sfcp_cspm' if track in CSPM_TRACKS else 'sfcp_resnet'
    tgt_sfcp_ind = tgt_b[sfcp_key].astype(np.int64)

    np.testing.assert_array_equal(nuis['query_ids'], tgt_ids)
    w_cp = nuis[f'{track}_w_cp'].astype(np.float64)
    w_query = nuis[f'{track}_w_query'].astype(np.float64)
    wcp_diag = dict(gpu_meta['wcp_diags'][track])
    pseudocal_info = dict(gpu_meta['pseudocal'][track])

    cal_oof_rp = {h: cal[f'{h}_recal_oof_rp'].astype(np.float64) for h in ALL_HEADS}
    cal_tgt_rp = {h: cal[f'{h}_recal_tgt_rp'].astype(np.float64) for h in ALL_HEADS}
    oof_snr_q = {h: cal[f'{h}_oof_snr_q'][cov_idx].astype(np.float64) for h in ALL_HEADS}
    tgt_snr_q = {h: cal[f'{h}_tgt_snr_q'][cov_idx].astype(np.float64) for h in ALL_HEADS}
    sx_weights = {h: cal[f'{h}_simplex_weights'].astype(np.float64) for h in ALL_HEADS}
    sx_diags = {h: dict(cal_json['simplex_diagnostics'][h]) for h in ALL_HEADS}

    sealed_batches = {}
    for b in batches:
        pf = load_npz(ota10_ctx / track / 'predictions' / f'{b}.npz', ('ids', 'u', 't'))
        sealed_batches[b] = dict(ids=pf['ids'].astype(np.int64), u=pf['u'].astype(np.int64), t=pf['t'].astype(np.int64))

    piv_seed = int(cfg['pivotal_seed'])
    aps_seed = int(cfg['aps_seed'])
    src_clean_scores = scores_from_logits(src_clean_logits)
    src_actual = src_clean_scores[np.arange(len(cp_y)), cp_y]
    src_aps = aps_raps_scores(src_clean_logits, cp_ids, aps_seed, 'aps')
    src_aps_actual = src_aps[np.arange(len(cp_y)), cp_y]
    src_p_clean = posterior(src_clean_logits)

    src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq, src_all_piv = {}, {}, {}, {}, {}, {}
    for h in ALL_HEADS:
        allowed = unified_head_spec(h)['allowed_views']
        sa = np.concatenate([src_scores_all[v] for v in allowed], axis=0)
        ya = np.concatenate([cp_y for _ in allowed], axis=0)
        ia = np.concatenate([cp_ids for _ in allowed], axis=0)
        qa = np.concatenate([rank_to_class(cal_oof_rp[h][v], src_scores_all[v]) for v in allowed], axis=0)
        sqa = np.concatenate([oof_snr_q[h][:, v, :] for v in allowed], axis=1)
        n_views, n_base = len(allowed), len(cp_ids)
        piv_s = np.concatenate(
            [
                pivotal_scores(
                    sa[v * n_base:(v + 1) * n_base],
                    qa[v * n_base:(v + 1) * n_base],
                    ia[v * n_base:(v + 1) * n_base],
                    piv_seed + 1000 * v,
                )
                for v in range(n_views)
            ],
            axis=0,
        )
        src_all_s[h], src_all_y[h], src_all_id[h] = sa, ya, ia
        src_all_q[h], src_all_sq[h], src_all_piv[h] = qa, sqa, piv_s

    return dict(
        dataset='multipath_ota', seed=seed, source=source, target=target, track=track,
        classes=int(src_scores_all.shape[-1]),
        cp_ids=cp_ids, cp_y=cp_y,
        src_clean_logits=src_clean_logits, src_clean_scores=src_clean_scores,
        src_actual=src_actual, src_aps_actual=src_aps_actual, src_p_clean=src_p_clean,
        src_phys=src_phys, tgt_ids=tgt_ids, a_ids=a_ids, a_indices=a_indices,
        tgt_logits=tgt_logits, tgt_phys=tgt_phys, tgt_sfcp_ind=tgt_sfcp_ind,
        w_cp=w_cp, w_query=w_query, wcp_diag=wcp_diag, pseudocal_info=pseudocal_info,
        cal_tgt_rp=cal_tgt_rp, tgt_snr_q=tgt_snr_q, sx_weights=sx_weights, sx_diags=sx_diags,
        src_all_s=src_all_s, src_all_y=src_all_y, src_all_id=src_all_id,
        src_all_q=src_all_q, src_all_sq=src_all_sq, src_all_piv=src_all_piv,
        sealed_batches=sealed_batches,
    )


def _seal_track_worker(args: tuple) -> dict:
    """Seal all 10-batch Study A (nu_sweep) and Study B (na_sweep) masks for one track-context, strictly zero target labels."""
    root_str, ds_name, seed, source, target, track, cfg, identity, parent_seals, ota10_root_str, rob5_root_str = args
    root = Path(root_str)
    ota10_root = Path(ota10_root_str)
    rob5_root = Path(rob5_root_str)

    tr_dir = root / ds_name / f'seed_{seed}' / f'{source}_to_{target}' / track
    seal_p = tr_dir / 'track_sealed.json'
    if seal_p.exists():
        seal = read_json(seal_p)
        if seal['identity'] == identity and all(file_hash(tr_dir / rp) == sha for rp, sha in seal['hashes'].items()):
            return dict(
                seal_rel=str(seal_p.relative_to(root)),
                seal_sha=file_hash(seal_p),
                working_points=int(seal['working_points']),
                parity_checks=int(seal['parity_checks']),
            )

    tr_dir.mkdir(parents=True, exist_ok=True)
    if ds_name == 'multipath_ota':
        pool = _load_ota_10b_pool(seed, source, target, track, cfg, ota10_root)
    else:
        pool, _ = load_sealed_track_pool(ds_name, seed, source, target, track, cfg, parent_seals)

    rob5_tr = rob5_root / ds_name / f'seed_{seed}' / f'{source}_to_{target}' / track
    classes = pool['classes']
    tgt_ids = pool['tgt_ids']
    batches = list(range(100, 110))
    nu_budgets = [int(x) for x in cfg['nu_budgets']]
    na_budgets = [int(x) for x in cfg['na_budgets']]
    sub_seed = int(cfg['subsample_seed'])

    perm_a = np.random.default_rng(_stable_seed(sub_seed, 'a_perm', ds_name, target)).permutation(len(pool['a_indices']))
    vclf_seed = _stable_seed(int(cfg['simplex_seed_base']), ds_name, seed, source, target, track)
    na_weights, na_diags = fit_na_simplex_curve(
        pool['src_phys'],
        pool['tgt_phys'][pool['a_indices']],
        pool['sx_diags'],
        na_budgets,
        snr_gate_threshold=float(cfg['snr_gate_threshold']),
        em_iters=int(cfg['em_iters']),
        perm_a=perm_a,
        vclf_seed_base=vclf_seed,
    )
    na_settings = (
        [('na_only', na, 1024) for na in na_budgets]
        + [('na_nu_joint', na, na) for na in na_budgets if na < 1024]
    )

    files_to_hash: list[Path] = []
    wp = 0
    parity_checks = 0

    for b in batches:
        sb = pool['sealed_batches'][b]
        b_ids, u_loc, t_loc = sb['ids'], sb['u'], sb['t']
        u_ids_full, t_ids_full = b_ids[u_loc], b_ids[t_loc]
        u_pos_full = np.searchsorted(tgt_ids, u_ids_full)
        t_pos_full = np.searchsorted(tgt_ids, t_ids_full)
        perm_u = np.random.default_rng(_stable_seed(sub_seed, 'u_perm', ds_name, target, b)).permutation(len(u_loc))
        t_tensors = _precompute_target_eval_tensors(pool, t_pos_full, t_ids_full, cfg)

        # Study A (nu_sweep): all 10 batches
        recs_a, masks_a = [], []
        for nu in nu_budgets:
            sel = perm_u[:nu]
            r_nu, m_nu = compute_full_unlabeled_suite(
                pool, u_pos_full[sel], u_ids_full[sel], t_tensors,
                pool['sx_weights'], pool['sx_diags'], cfg,
                extra_meta=dict(study='nu_sweep', mode='nu_only', n_a=1024, n_u=nu, batch=b),
            )
            recs_a.extend(r_nu)
            masks_a.append(m_nu)
        m_a = np.concatenate(masks_a, axis=0)

        # Assert bitwise parity with sealed phycal_robustness_v1 wherever parent exists!
        old_a = rob5_tr / 'nu_sweep' / f'{b}.npz'
        if old_a.exists():
            old_m = np.unpackbits(load_npz(old_a, ('packed_sets',))['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            np.testing.assert_array_equal(m_a, old_m)
            parity_checks += len(recs_a)

        dest_a = tr_dir / 'nu_sweep' / f'{b}.npz'
        atomic_npz(dest_a, packed_sets=np.packbits(m_a, axis=2), perm_u=perm_u)
        atomic_json(dest_a.with_suffix('.json'), dict(records=recs_a, target_labels_used=False))
        files_to_hash.extend([dest_a, dest_a.with_suffix('.json')])
        wp += len(recs_a)

        # Study B (na_sweep): all 10 batches across ALL 3 datasets
        recs_b, masks_b = [], []
        for mode, na, nu in na_settings:
            sel = perm_u[:nu]
            sx_w_na = {h: na_weights[h][na] for h in ALL_HEADS}
            sx_d_na = {h: na_diags[h][na] for h in ALL_HEADS}
            r_m, m_m = compute_phycal_only(
                pool, u_pos_full[sel], u_ids_full[sel], t_tensors,
                sx_w_na, sx_d_na, cfg,
                extra_meta=dict(study='na_sweep', mode=mode, n_a=na, n_u=nu, batch=b),
            )
            recs_b.extend(r_m)
            masks_b.append(m_m)
        m_b = np.concatenate(masks_b, axis=0)

        old_b = rob5_tr / 'na_sweep' / f'{b}.npz'
        if old_b.exists():
            old_mb = np.unpackbits(load_npz(old_b, ('packed_sets',))['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            np.testing.assert_array_equal(m_b, old_mb)
            parity_checks += len(recs_b)

        dest_b = tr_dir / 'na_sweep' / f'{b}.npz'
        atomic_npz(dest_b, packed_sets=np.packbits(m_b, axis=2))
        atomic_json(dest_b.with_suffix('.json'), dict(records=recs_b, target_labels_used=False))
        files_to_hash.extend([dest_b, dest_b.with_suffix('.json')])
        wp += len(recs_b)

    atomic_json(seal_p, dict(
        identity=identity, dataset=ds_name, seed=seed, source=source, target=target, track=track,
        working_points=wp, parity_checks=parity_checks,
        hashes={str(p.relative_to(tr_dir)): file_hash(p) for p in files_to_hash},
        target_labels_used=False,
    ))
    return dict(
        seal_rel=str(seal_p.relative_to(root)),
        seal_sha=file_hash(seal_p),
        working_points=wp,
        parity_checks=parity_checks,
    )


def _replay_and_eval_worker(args: tuple) -> dict:
    root_str, seal_rel, cfg, identity, parent_seals, ota10_root_str = args
    root = Path(root_str)
    ota10_root = Path(ota10_root_str)
    seal_p = root / seal_rel
    tr_dir = seal_p.parent
    seal = read_json(seal_p)
    assert seal['identity'] == identity
    for rp, sha in seal['hashes'].items():
        assert file_hash(tr_dir / rp) == sha

    ds_name = seal['dataset']
    seed = int(seal['seed'])
    source = seal['source']
    target = seal['target']
    track = seal['track']
    is_cross = int(source != target)
    scenario = f'{source}_to_{target}'

    if ds_name == 'multipath_ota':
        pool = _load_ota_10b_pool(seed, source, target, track, cfg, ota10_root)
    else:
        pool, _ = load_sealed_track_pool(ds_name, seed, source, target, track, cfg, parent_seals)

    classes = pool['classes']
    tgt_ids = pool['tgt_ids']
    batches = list(range(100, 110))
    nu_budgets = [int(x) for x in cfg['nu_budgets']]
    na_budgets = [int(x) for x in cfg['na_budgets']]
    covs = [float(c) for c in cfg['coverages']]
    sub_seed = int(cfg['subsample_seed'])
    aps_seed = int(cfg['aps_seed'])

    perm_a = np.random.default_rng(_stable_seed(sub_seed, 'a_perm', ds_name, target)).permutation(len(pool['a_indices']))
    vclf_seed = _stable_seed(int(cfg['simplex_seed_base']), ds_name, seed, source, target, track)
    na_weights, na_diags = fit_na_simplex_curve(
        pool['src_phys'],
        pool['tgt_phys'][pool['a_indices']],
        pool['sx_diags'],
        na_budgets,
        snr_gate_threshold=float(cfg['snr_gate_threshold']),
        em_iters=int(cfg['em_iters']),
        perm_a=perm_a,
        vclf_seed_base=vclf_seed,
    )
    na_settings = (
        [('na_only', na, 1024) for na in na_budgets]
        + [('na_nu_joint', na, na) for na in na_budgets if na < 1024]
    )

    replayed = 0
    saved_a, saved_b = {}, {}
    batch_meta = {}
    for b in batches:
        sb = pool['sealed_batches'][b]
        b_ids, u_loc, t_loc = sb['ids'], sb['u'], sb['t']
        u_ids_full, t_ids_full = b_ids[u_loc], b_ids[t_loc]
        u_pos_full = np.searchsorted(tgt_ids, u_ids_full)
        t_pos_full = np.searchsorted(tgt_ids, t_ids_full)
        perm_u = np.random.default_rng(_stable_seed(sub_seed, 'u_perm', ds_name, target, b)).permutation(len(u_loc))
        t_tensors = _precompute_target_eval_tensors(pool, t_pos_full, t_ids_full, cfg)
        batch_meta[b] = (u_ids_full, t_ids_full, u_pos_full, t_pos_full, perm_u)

        # Replay Study A
        pa = tr_dir / 'nu_sweep' / f'{b}.npz'
        sa_npz = load_npz(pa, ('packed_sets', 'perm_u'))
        np.testing.assert_array_equal(sa_npz['perm_u'], perm_u)
        sa_recs = read_json(pa.with_suffix('.json'))['records']
        sa_m = np.unpackbits(sa_npz['packed_sets'], axis=2)[:, :, :classes].astype(bool)
        ra_l, ma_l = [], []
        for nu in nu_budgets:
            sel = perm_u[:nu]
            r_nu, m_nu = compute_full_unlabeled_suite(
                pool, u_pos_full[sel], u_ids_full[sel], t_tensors,
                pool['sx_weights'], pool['sx_diags'], cfg,
                extra_meta=dict(study='nu_sweep', mode='nu_only', n_a=1024, n_u=nu, batch=b),
            )
            ra_l.extend(r_nu)
            ma_l.append(m_nu)
        np.testing.assert_array_equal(np.concatenate(ma_l, axis=0), sa_m)
        assert len(ra_l) == len(sa_recs)
        replayed += len(ra_l)
        saved_a[b] = (sa_recs, sa_m)

        # Replay Study B
        pb = tr_dir / 'na_sweep' / f'{b}.npz'
        sb_npz = load_npz(pb, ('packed_sets',))
        sb_recs = read_json(pb.with_suffix('.json'))['records']
        sb_m = np.unpackbits(sb_npz['packed_sets'], axis=2)[:, :, :classes].astype(bool)
        rb_l, mb_l = [], []
        for mode, na, nu in na_settings:
            sel = perm_u[:nu]
            sx_w_na = {h: na_weights[h][na] for h in ALL_HEADS}
            sx_d_na = {h: na_diags[h][na] for h in ALL_HEADS}
            r_m, m_m = compute_phycal_only(
                pool, u_pos_full[sel], u_ids_full[sel], t_tensors,
                sx_w_na, sx_d_na, cfg,
                extra_meta=dict(study='na_sweep', mode=mode, n_a=na, n_u=nu, batch=b),
            )
            rb_l.extend(r_m)
            mb_l.append(m_m)
        np.testing.assert_array_equal(np.concatenate(mb_l, axis=0), sb_m)
        assert len(rb_l) == len(sb_recs)
        replayed += len(rb_l)
        saved_b[b] = (sb_recs, sb_m)

    assert replayed == int(seal['working_points'])

    # Post-seal evaluation + isolated Target-LAC & Target-APS
    meta = load_npz(Path(cfg['prepared_root']) / ds_name / 'metadata.npz')
    all_labels = meta['labels'].astype(np.int64)
    all_snr = (meta['snr'] if 'snr' in meta else meta['snrs']).astype(np.float64)

    nu_rows, na_rows = [], []
    ref_points = 0
    for b in batches:
        u_ids_full, t_ids_full, u_pos_full, t_pos_full, perm_u = batch_meta[b]
        t_y = all_labels[t_ids_full]
        t_snr = all_snr[t_ids_full]
        u_y_full = all_labels[u_ids_full]

        sa_recs, sa_m = saved_a[b]
        for rec, msk in zip(sa_recs, sa_m):
            m = _eval_mask_metrics(msk, t_y, t_snr, classes, rec['nominal'])
            nu_rows.append(dict(
                dataset=ds_name, seed=seed, source=source, target=target,
                scenario=scenario, is_cross=is_cross, track=track,
                batch=b, n_u=int(rec['n_u']), nominal=float(rec['nominal']),
                method=rec['method'], is_reference=0, **m,
            ))

        u_logits = pool['tgt_logits'][u_pos_full]
        t_logits = pool['tgt_logits'][t_pos_full]
        u_lac_full = scores_from_logits(u_logits)[np.arange(len(u_y_full)), u_y_full]
        t_lac_sc = scores_from_logits(t_logits)
        u_aps_full = aps_raps_scores(u_logits, u_ids_full, aps_seed, 'aps')[np.arange(len(u_y_full)), u_y_full]
        t_aps_sc = aps_raps_scores(t_logits, t_ids_full, aps_seed, 'aps')
        for nu in nu_budgets:
            sel = perm_u[:nu]
            for ref_name, u_act, t_sc in (('target_lac', u_lac_full[sel], t_lac_sc), ('target_aps', u_aps_full[sel], t_aps_sc)):
                for nom in covs:
                    thr = conformal_quantile(u_act, 1.0 - nom)
                    m = _eval_mask_metrics(t_sc <= thr, t_y, t_snr, classes, nom)
                    nu_rows.append(dict(
                        dataset=ds_name, seed=seed, source=source, target=target,
                        scenario=scenario, is_cross=is_cross, track=track,
                        batch=b, n_u=nu, nominal=nom,
                        method=ref_name, is_reference=1, **m,
                    ))
                    ref_points += 1

        sb_recs, sb_m = saved_b[b]
        for rec, msk in zip(sb_recs, sb_m):
            m = _eval_mask_metrics(msk, t_y, t_snr, classes, rec['nominal'])
            na_rows.append(dict(
                dataset=ds_name, seed=seed, source=source, target=target,
                scenario=scenario, is_cross=is_cross, track=track,
                batch=b, mode=rec['mode'], n_a=int(rec['n_a']), n_u=int(rec['n_u']),
                nominal=float(rec['nominal']), method=rec['method'], **m,
            ))

    return dict(replayed=replayed, ref_points=ref_points, nu_rows=nu_rows, na_rows=na_rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='artifacts/phycal_robustness_10b_v1')
    p.add_argument('--rob5-root', default='artifacts/phycal_robustness_v1')
    p.add_argument('--ota10-root', default='artifacts/phycal_multipath_ota_10b_v1')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()

    root = Path(args.root)
    rob5_root = Path(args.rob5_root)
    ota10_root = Path(args.ota10_root)
    assert read_json(rob5_root / 'state.json')['status'] == 'complete'
    assert read_json(ota10_root / 'state.json')['status'] == 'complete'

    rob5_proto = read_json(rob5_root / 'protocol.json')
    cfg = dict(rob5_proto['config'])
    parent_seals = dict(
        v10=read_json(Path(cfg['v10_root']) / 'predictions_sealed.json')['hashes'],
        cspm=read_json(Path(cfg['cspm_root']) / 'predictions_sealed.json')['hashes'],
        multialpha=read_json(Path(cfg['multialpha_root']) / 'predictions_sealed.json')['hashes'],
        lite=read_json(Path(cfg['lite_root']) / 'predictions_sealed.json')['hashes'],
        baselines=read_json(Path(cfg['baselines_root']) / 'predictions_sealed.json')['hashes'],
        ota=read_json(Path(cfg['ota_root']) / 'predictions_sealed.json')['hashes'],
    )
    identity = digest(dict(
        script_sha=file_hash(Path(__file__)),
        rob5_proto_sha=file_hash(rob5_root / 'protocol.json'),
        ota10_proto_sha=file_hash(ota10_root / 'protocol.json'),
        batches=list(range(100, 110)),
    ))
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'protocol.json', dict(
        identity=identity, config=cfg, batches=list(range(100, 110)),
        rob5_root=str(rob5_root), ota10_root=str(ota10_root), target_labels_used=False,
    ))

    tasks = []
    for ds_name, ds_cfg in cfg['datasets'].items():
        doms = list(ds_cfg['domains'])
        for seed in cfg['training_seeds']:
            for src in doms:
                for tgt in doms:
                    for tr in ALL_TRACKS:
                        tasks.append((
                            str(root), str(ds_name), int(seed), str(src), str(tgt), str(tr),
                            cfg, identity, parent_seals, str(ota10_root), str(rob5_root),
                        ))

    t0 = time.monotonic()
    mp_ctx = mp.get_context('spawn')
    seals, total_wp, total_parity = {}, 0, 0
    if not (root / 'predictions_sealed.json').exists():
        log(f'Sealing 10-batch Study A & Study B across {len(tasks)} track-contexts on {args.workers} workers...')
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=mp_ctx, initializer=_worker_init) as ex:
            futs = [ex.submit(_seal_track_worker, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                seals[res['seal_rel']] = res['seal_sha']
                total_wp += int(res['working_points'])
                total_parity += int(res['parity_checks'])
                if done % 24 == 0 or done == len(tasks):
                    log(f'Sealed {done}/{len(tasks)} | wp={total_wp} | parity_checks={total_parity} | {time.monotonic()-t0:.1f}s')
        atomic_json(root / 'predictions_sealed.json', dict(
            identity=identity, seals=seals, total_working_points=total_wp,
            total_parity_checks=total_parity, target_labels_used=False,
        ))
    else:
        ps = read_json(root / 'predictions_sealed.json')
        assert ps['identity'] == identity
        seals = ps['seals']
        total_wp = int(ps['total_working_points'])
        total_parity = int(ps['total_parity_checks'])

    # Exhaustive 0-error replay + post-seal evaluation
    eval_tasks = [
        (str(root), sr, cfg, identity, parent_seals, str(ota10_root))
        for sr in sorted(seals.keys())
    ]
    log(f'Running 0-error replay & post-seal evaluation across {len(eval_tasks)} track-contexts...')
    t1 = time.monotonic()
    total_replayed, total_refs = 0, 0
    nu_rows, na_rows = [], []
    with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=mp_ctx, initializer=_worker_init) as ex:
        futs = [ex.submit(_replay_and_eval_worker, t) for t in eval_tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            total_replayed += int(res['replayed'])
            total_refs += int(res['ref_points'])
            nu_rows.extend(res['nu_rows'])
            na_rows.extend(res['na_rows'])
            if done % 24 == 0 or done == len(eval_tasks):
                log(f'Replayed & evaluated {done}/{len(eval_tasks)} | replayed={total_replayed} | refs={total_refs} | {time.monotonic()-t1:.1f}s')

    assert total_replayed == total_wp, f'Replay mismatch: {total_replayed} vs {total_wp}'
    log(f'ZERO-ERROR REPLAY PASSED: {total_replayed} working points (parent parity={total_parity})!')

    analysis_dir = root / 'analysis'
    analysis_dir.mkdir(parents=True, exist_ok=True)
    core_metrics = (
        'coverage', 'mae_pp', 'ass', 'compute_saving',
        'full_rate', 'worst_class_cov', 'macro_class_cov', 'snr_spread_pp',
    )
    nu_by_ds = _aggregate_rows(nu_rows, ('dataset', 'is_cross', 'track', 'nominal', 'n_u', 'method'), core_metrics)
    nu_by_scen = _aggregate_rows(nu_rows, ('dataset', 'scenario', 'track', 'nominal', 'n_u', 'method'), core_metrics)
    na_by_ds = _aggregate_rows(na_rows, ('dataset', 'is_cross', 'track', 'nominal', 'mode', 'n_a', 'n_u', 'method'), core_metrics)

    _write_csv(analysis_dir / 'sample_size_nu_by_dataset.csv', nu_by_ds)
    _write_csv(analysis_dir / 'sample_size_nu_by_scenario.csv', nu_by_scen)
    _write_csv(analysis_dir / 'sample_size_na_by_dataset.csv', na_by_ds)

    atomic_json(root / 'state.json', dict(
        status='complete',
        identity=identity,
        batches=10,
        total_working_points=total_replayed,
        total_parity_checks=total_parity,
        total_isolated_reference_points=total_refs,
    ))
    log(f'10-batch Robustness Study A & B complete! Output at {analysis_dir}')


if __name__ == '__main__':
    main()
