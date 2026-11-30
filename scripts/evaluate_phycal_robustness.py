"""Exhaustive Replay Verification, Post-Seal Isolated References & Analysis for phycal_robustness_v1.

Strict ordering:
  1. Verify protocol identity, global predictions_sealed.json, and every track_sealed.json hash.
  2. Exhaustively replay ALL sealed unlabeled prediction masks from scratch across 8 CPU workers
     (0 bit discrepancies allowed!).
  3. ONLY AFTER 0-error replay succeeds, load target metadata.npz (labels & SNR), compute
     isolated post-seal Target-LAC & Target-APS references (matched N_U for Study A; skewed U_skew
     for Study C), and evaluate all metrics across Studies A, B, and C.
  4. Emit crisp CSV/JSON tables and mark state.json complete.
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
from cpamc.phycal_robustness import (
    ALL_HEADS,
    _precompute_target_eval_tensors,
    _stable_seed,
    compute_full_unlabeled_suite,
    compute_phycal_only,
    fit_na_simplex_curve,
    load_sealed_track_pool,
)
from cpamc.scores import conformal_quantile
from cpamc.source_training import state_hash
from cpamc.uda_cdan_sfcp import load_npz
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.utils import atomic_json, file_hash, log, read_json


def _worker_init() -> None:
    torch.set_num_threads(1)
    threadpool_limits(limits=1)


def _eval_mask_metrics(
    mask: np.ndarray,
    t_y: np.ndarray,
    t_snr: np.ndarray,
    classes: int,
    nominal: float,
    prior_probs: np.ndarray | None = None,
) -> dict:
    """Compute exact coverage, ASS, compute saving, SNR spread, and class-stratified metrics."""
    hits = mask[np.arange(len(t_y)), t_y].astype(np.float64)
    cov = float(hits.mean())
    mae_pp = abs(cov - float(nominal)) * 100.0
    sizes = mask.sum(axis=1).astype(np.float64)
    ass = float(sizes.mean())
    compute_saving = float(1.0 - ass / float(classes))
    empty_rate = float((sizes == 0).mean())
    full_rate = float((sizes == classes).mean())

    # Class-stratified coverage
    cls_covs = []
    maj_covs = []
    min_covs = []
    for c in range(classes):
        idx = (t_y == c)
        if np.any(idx):
            cc = float(hits[idx].mean())
            cls_covs.append(cc)
            if prior_probs is not None:
                if float(prior_probs[c]) >= (1.0 / float(classes)) - 1e-12:
                    maj_covs.append(cc)
                else:
                    min_covs.append(cc)
    worst_cls = float(min(cls_covs)) if cls_covs else float('nan')
    macro_cls = float(np.mean(cls_covs)) if cls_covs else float('nan')
    maj_cls = float(np.mean(maj_covs)) if maj_covs else float('nan')
    min_cls = float(np.mean(min_covs)) if min_covs else float('nan')

    # SNR-stratified spread
    snr_vals = np.unique(t_snr)
    snr_covs = [float(hits[t_snr == sv].mean()) for sv in snr_vals if np.sum(t_snr == sv) >= 10]
    snr_spread_pp = (max(snr_covs) - min(snr_covs)) * 100.0 if len(snr_covs) >= 2 else 0.0

    return dict(
        coverage=cov,
        mae_pp=mae_pp,
        ass=ass,
        compute_saving=compute_saving,
        empty_rate=empty_rate,
        full_rate=full_rate,
        worst_class_cov=worst_cls,
        macro_class_cov=macro_cls,
        majority_class_cov=maj_cls,
        minority_class_cov=min_cls,
        snr_spread_pp=snr_spread_pp,
    )


def _replay_and_eval_worker(args: tuple) -> dict:
    """Exhaustively replay all sealed predictions for one track-context; optionally evaluate post-seal."""
    (
        root_str, tr_seal_rel, cfg, identity, parent_seals,
        replay_only,
    ) = args
    root = Path(root_str)
    tr_seal_path = root / tr_seal_rel
    tr_dir = tr_seal_path.parent
    seal = read_json(tr_seal_path)
    assert seal['identity'] == identity
    for rel_p, sha in seal['hashes'].items():
        assert file_hash(tr_dir / rel_p) == sha, f'Hash mismatch: {tr_dir / rel_p}'

    dataset = seal['dataset']
    seed = int(seal['seed'])
    source = seal['source']
    target = seal['target']
    track = seal['track']
    is_cross = (source != target)
    scenario = f'{source}_to_{target}'

    pool, _ = load_sealed_track_pool(dataset, seed, source, target, track, cfg, parent_seals)
    classes = pool['classes']
    tgt_ids = pool['tgt_ids']
    batches = [int(b) for b in cfg['datasets'][dataset]['batches']]
    na_batches = [int(b) for b in cfg['datasets'][dataset]['na_batches']]
    nu_budgets = [int(x) for x in cfg['nu_budgets']]
    na_budgets = [int(x) for x in cfg['na_budgets']]
    covs = [float(c) for c in cfg['coverages']]
    sub_seed = int(cfg['subsample_seed'])
    aps_seed = int(cfg['aps_seed'])

    replayed_points = 0
    saved_nu_masks: dict[int, tuple[list[dict], np.ndarray, np.ndarray]] = {}
    saved_na_masks: dict[int, tuple[list[dict], np.ndarray]] = {}
    saved_ls_masks: dict[str, tuple[list[dict], np.ndarray]] = {}

    # 1) Exhaustive replay of Study A (nu_sweep)
    perm_u_by_batch: dict[int, np.ndarray] = {}
    u_pos_full_by_batch: dict[int, np.ndarray] = {}
    u_ids_full_by_batch: dict[int, np.ndarray] = {}
    t_pos_full_by_batch: dict[int, np.ndarray] = {}
    t_ids_full_by_batch: dict[int, np.ndarray] = {}
    t_tensors_by_batch: dict[int, dict] = {}

    for b in batches:
        sb = pool['sealed_batches'][b]
        b_ids, u_loc, t_loc = sb['ids'], sb['u'], sb['t']
        u_ids_full, t_ids_full = b_ids[u_loc], b_ids[t_loc]
        u_pos_full = np.searchsorted(tgt_ids, u_ids_full)
        t_pos_full = np.searchsorted(tgt_ids, t_ids_full)
        perm_u = np.random.default_rng(_stable_seed(sub_seed, 'u_perm', dataset, target, b)).permutation(len(u_loc))

        perm_u_by_batch[b] = perm_u
        u_pos_full_by_batch[b] = u_pos_full
        u_ids_full_by_batch[b] = u_ids_full
        t_pos_full_by_batch[b] = t_pos_full
        t_ids_full_by_batch[b] = t_ids_full
        t_tensors = _precompute_target_eval_tensors(pool, t_pos_full, t_ids_full, cfg)
        if b in na_batches:
            t_tensors_by_batch[b] = t_tensors

        dest = tr_dir / 'nu_sweep' / f'{b}.npz'
        saved_npz = load_npz(dest, ('packed_sets', 'perm_u'))
        np.testing.assert_array_equal(saved_npz['perm_u'], perm_u)
        saved_recs = read_json(dest.with_suffix('.json'))['records']
        saved_m = np.unpackbits(saved_npz['packed_sets'], axis=2)[:, :, :classes].astype(bool)

        rep_recs, rep_masks = [], []
        for nu in nu_budgets:
            sel = perm_u[:nu]
            r_nu, m_nu = compute_full_unlabeled_suite(
                pool, u_pos_full[sel], u_ids_full[sel], t_tensors,
                pool['sx_weights'], pool['sx_diags'], cfg,
                extra_meta=dict(study='nu_sweep', mode='nu_only', n_a=1024, n_u=nu, batch=b),
            )
            rep_recs.extend(r_nu)
            rep_masks.append(m_nu)
        rep_m = np.concatenate(rep_masks, axis=0)
        assert len(rep_recs) == len(saved_recs)
        for rr, sr in zip(rep_recs, saved_recs):
            assert rr['method'] == sr['method'] and abs(rr['nominal'] - sr['nominal']) < 1e-12
            assert rr['n_u'] == sr['n_u'] and rr['threshold_kind'] == sr['threshold_kind']
            if rr['threshold'] is not None:
                assert abs(float(rr['threshold']) - float(sr['threshold'])) <= 1e-12
        np.testing.assert_array_equal(rep_m, saved_m)
        replayed_points += len(rep_recs)
        if not replay_only:
            saved_nu_masks[b] = (saved_recs, saved_m, perm_u)

    # 2) Exhaustive replay of Study B (na_sweep)
    perm_a = np.random.default_rng(_stable_seed(sub_seed, 'a_perm', dataset, target)).permutation(len(pool['a_indices']))
    vclf_seed = _stable_seed(int(cfg['simplex_seed_base']), dataset, seed, source, target, track)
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
    for b in na_batches:
        perm_u = perm_u_by_batch[b]
        u_pos_full = u_pos_full_by_batch[b]
        u_ids_full = u_ids_full_by_batch[b]
        t_tensors = t_tensors_by_batch[b]

        dest = tr_dir / 'na_sweep' / f'{b}.npz'
        saved_npz = load_npz(dest, ('packed_sets',))
        saved_recs = read_json(dest.with_suffix('.json'))['records']
        saved_m = np.unpackbits(saved_npz['packed_sets'], axis=2)[:, :, :classes].astype(bool)

        rep_recs, rep_masks = [], []
        for mode, na, nu in na_settings:
            sel = perm_u[:nu]
            sx_w_na = {h: na_weights[h][na] for h in ALL_HEADS}
            sx_d_na = {h: na_diags[h][na] for h in ALL_HEADS}
            r_m, m_m = compute_phycal_only(
                pool, u_pos_full[sel], u_ids_full[sel], t_tensors,
                sx_w_na, sx_d_na, cfg,
                extra_meta=dict(study='na_sweep', mode=mode, n_a=na, n_u=nu, batch=b),
            )
            rep_recs.extend(r_m)
            rep_masks.append(m_m)
        rep_m = np.concatenate(rep_masks, axis=0)
        assert len(rep_recs) == len(saved_recs)
        np.testing.assert_array_equal(rep_m, saved_m)
        replayed_points += len(rep_recs)
        if not replay_only:
            saved_na_masks[b] = (saved_recs, saved_m)

    # 3) Exhaustive replay of Study C (label_shift)
    sp_data = load_npz(root / 'label_shift_splits' / f'{dataset}_{target}.npz')
    regimes = list(cfg['label_shift_regimes'])
    n_rep = int(cfg['label_shift_repeats'])
    ls_t_tensors: dict[tuple[int, int], dict] = {}

    for r_idx, regime in enumerate(regimes):
        dest = tr_dir / 'label_shift' / f'{regime}.npz'
        saved_npz = load_npz(dest, ('packed_sets',))
        saved_recs = read_json(dest.with_suffix('.json'))['records']
        saved_m = np.unpackbits(saved_npz['packed_sets'], axis=2)[:, :, :classes].astype(bool)

        rep_recs, rep_masks = [], []
        for rep in range(n_rep):
            u_ids = sp_data['u_ids'][r_idx, rep].astype(np.int64)
            t_ids = sp_data['t_ids'][r_idx, rep].astype(np.int64)
            u_pos = np.searchsorted(tgt_ids, u_ids)
            t_pos = np.searchsorted(tgt_ids, t_ids)
            t_tensors = _precompute_target_eval_tensors(pool, t_pos, t_ids, cfg)
            if not replay_only:
                ls_t_tensors[(r_idx, rep)] = t_tensors
            r_r, m_r = compute_full_unlabeled_suite(
                pool, u_pos, u_ids, t_tensors,
                pool['sx_weights'], pool['sx_diags'], cfg,
                extra_meta=dict(
                    study='label_shift', mode=regime, regime=regime, repeat=rep,
                    n_a=1024, n_u=len(u_ids), n_t=len(t_ids),
                ),
            )
            rep_recs.extend(r_r)
            rep_masks.append(m_r)
        rep_m = np.concatenate(rep_masks, axis=0)
        assert len(rep_recs) == len(saved_recs)
        np.testing.assert_array_equal(rep_m, saved_m)
        replayed_points += len(rep_recs)
        if not replay_only:
            saved_ls_masks[regime] = (saved_recs, saved_m)

    assert replayed_points == int(seal['working_points']), 'Replayed count mismatch'
    if replay_only:
        return dict(replayed_points=replayed_points, ref_points=0, nu_rows=[], na_rows=[], ls_rows=[], na_diag_rows=[])

    # --- POST-SEAL EVALUATION & ISOLATED TARGET REFERENCES (strictly after 0-error replay) ---
    meta = load_npz(Path(cfg['prepared_root']) / dataset / 'metadata.npz')
    all_labels = meta['labels'].astype(np.int64)
    all_snr = (meta['snr'] if 'snr' in meta else meta['snrs']).astype(np.float64)

    nu_rows: list[dict] = []
    na_rows: list[dict] = []
    ls_rows: list[dict] = []
    na_diag_rows: list[dict] = []
    ref_points = 0

    for h in ALL_HEADS:
        for na in na_budgets:
            d = na_diags[h][na]
            na_diag_rows.append(dict(
                dataset=dataset, seed=seed, source=source, target=target,
                scenario=scenario, is_cross=int(is_cross), track=track,
                head=h, n_a=na,
                delta_snr_sd=d['delta_snr_sd'],
                semigroup_projected_clean=int(d['semigroup_projected_clean']),
                l1_vs_na1024=d['l1_vs_na1024'],
                tv_vs_na1024=d['tv_vs_na1024'],
                l1_vs_sealed=d['l1_vs_sealed'],
            ))

    # Study A metrics + matched-N_U isolated Target-LAC & Target-APS
    for b in batches:
        saved_recs, saved_m, perm_u = saved_nu_masks[b]
        t_ids_full = t_ids_full_by_batch[b]
        u_ids_full = u_ids_full_by_batch[b]
        u_pos_full = u_pos_full_by_batch[b]
        t_pos_full = t_pos_full_by_batch[b]
        t_y = all_labels[t_ids_full]
        t_snr = all_snr[t_ids_full]
        u_y_full = all_labels[u_ids_full]

        for rec, msk in zip(saved_recs, saved_m):
            m = _eval_mask_metrics(msk, t_y, t_snr, classes, rec['nominal'])
            nu_rows.append(dict(
                dataset=dataset, seed=seed, source=source, target=target,
                scenario=scenario, is_cross=int(is_cross), track=track,
                batch=b, n_u=int(rec['n_u']), nominal=float(rec['nominal']),
                method=rec['method'], is_reference=0, **m,
            ))

        # Isolated Target-LAC and Target-APS at each matched N_U
        u_logits_full = pool['tgt_logits'][u_pos_full]
        t_logits_full = pool['tgt_logits'][t_pos_full]
        u_lac_full = scores_from_logits(u_logits_full)[np.arange(len(u_y_full)), u_y_full]
        t_lac_scores = scores_from_logits(t_logits_full)
        u_aps_full = aps_raps_scores(u_logits_full, u_ids_full, aps_seed, 'aps')[np.arange(len(u_y_full)), u_y_full]
        t_aps_scores = aps_raps_scores(t_logits_full, t_ids_full, aps_seed, 'aps')

        for nu in nu_budgets:
            sel = perm_u[:nu]
            for ref_name, u_act, t_sc in (
                ('target_lac', u_lac_full[sel], t_lac_scores),
                ('target_aps', u_aps_full[sel], t_aps_scores),
            ):
                for nom in covs:
                    thr = conformal_quantile(u_act, 1.0 - nom)
                    msk = t_sc <= thr
                    m = _eval_mask_metrics(msk, t_y, t_snr, classes, nom)
                    nu_rows.append(dict(
                        dataset=dataset, seed=seed, source=source, target=target,
                        scenario=scenario, is_cross=int(is_cross), track=track,
                        batch=b, n_u=nu, nominal=nom,
                        method=ref_name, is_reference=1, **m,
                    ))
                    ref_points += 1

    # Study B metrics
    for b in na_batches:
        saved_recs, saved_m = saved_na_masks[b]
        t_ids_full = t_ids_full_by_batch[b]
        t_y = all_labels[t_ids_full]
        t_snr = all_snr[t_ids_full]
        for rec, msk in zip(saved_recs, saved_m):
            m = _eval_mask_metrics(msk, t_y, t_snr, classes, rec['nominal'])
            na_rows.append(dict(
                dataset=dataset, seed=seed, source=source, target=target,
                scenario=scenario, is_cross=int(is_cross), track=track,
                batch=b, mode=rec['mode'], n_a=int(rec['n_a']), n_u=int(rec['n_u']),
                nominal=float(rec['nominal']), method=rec['method'], **m,
            ))

    # Study C metrics + identically skewed isolated Target-LAC & Target-APS
    priors_all = sp_data['target_priors']
    for r_idx, regime in enumerate(regimes):
        saved_recs, saved_m = saved_ls_masks[regime]
        per_rep_n = len(saved_recs) // n_rep
        for rep in range(n_rep):
            u_ids = sp_data['u_ids'][r_idx, rep].astype(np.int64)
            t_ids = sp_data['t_ids'][r_idx, rep].astype(np.int64)
            u_pos = np.searchsorted(tgt_ids, u_ids)
            t_y = all_labels[t_ids]
            t_snr = all_snr[t_ids]
            u_y = all_labels[u_ids]
            pi_t = priors_all[r_idx, rep]

            s0 = rep * per_rep_n
            for rec, msk in zip(saved_recs[s0:s0 + per_rep_n], saved_m[s0:s0 + per_rep_n]):
                m = _eval_mask_metrics(msk, t_y, t_snr, classes, rec['nominal'], prior_probs=pi_t)
                ls_rows.append(dict(
                    dataset=dataset, seed=seed, source=source, target=target,
                    scenario=scenario, is_cross=int(is_cross), track=track,
                    regime=regime, repeat=rep, nominal=float(rec['nominal']),
                    method=rec['method'], is_reference=0, **m,
                ))

            # Skewed Target-LAC & Target-APS references on identically skewed U_skew
            u_logits = pool['tgt_logits'][u_pos]
            t_tensors = ls_t_tensors[(r_idx, rep)]
            u_lac_act = scores_from_logits(u_logits)[np.arange(len(u_y)), u_y]
            u_aps_act = aps_raps_scores(u_logits, u_ids, aps_seed, 'aps')[np.arange(len(u_y)), u_y]
            for ref_name, u_act, t_sc in (
                ('target_lac', u_lac_act, t_tensors['t_scores']),
                ('target_aps', u_aps_act, t_tensors['t_aps']),
            ):
                for nom in covs:
                    thr = conformal_quantile(u_act, 1.0 - nom)
                    msk = t_sc <= thr
                    m = _eval_mask_metrics(msk, t_y, t_snr, classes, nom, prior_probs=pi_t)
                    ls_rows.append(dict(
                        dataset=dataset, seed=seed, source=source, target=target,
                        scenario=scenario, is_cross=int(is_cross), track=track,
                        regime=regime, repeat=rep, nominal=nom,
                        method=ref_name, is_reference=1, **m,
                    ))
                    ref_points += 1

    return dict(
        replayed_points=replayed_points,
        ref_points=ref_points,
        nu_rows=nu_rows,
        na_rows=na_rows,
        ls_rows=ls_rows,
        na_diag_rows=na_diag_rows,
    )


def _aggregate_rows(rows: list[dict], group_keys: tuple[str, ...], metric_keys: tuple[str, ...]) -> list[dict]:
    buckets: dict[tuple, list[dict]] = {}
    for r in rows:
        k = tuple(r[gk] for gk in group_keys)
        buckets.setdefault(k, []).append(r)
    out = []
    for k in sorted(buckets.keys()):
        grp = buckets[k]
        rec = {gk: kv for gk, kv in zip(group_keys, k)}
        rec['n_rows'] = len(grp)
        for mk in metric_keys:
            vals = np.array([float(x[mk]) for x in grp], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            rec[mk] = float(finite.mean()) if len(finite) else float('nan')
            if mk == 'coverage':
                rec['coverage_sd_pp'] = float(finite.std(ddof=1) * 100.0) if len(finite) > 1 else 0.0
        out.append(rec)
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description='Verify replay & evaluate phycal_robustness_v1')
    p.add_argument('--root', default='artifacts/phycal_robustness_v1')
    p.add_argument('--replay-only', action='store_true')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()

    root = Path(args.root)
    proto = read_json(root / 'protocol.json')
    cfg = proto['config']
    identity = proto['identity']
    pred_seal = read_json(root / 'predictions_sealed.json')
    assert pred_seal['identity'] == identity

    # Verify all label-shift split hashes & track seal hashes
    for sp_name, sha in pred_seal['label_shift_split_hashes'].items():
        assert file_hash(root / 'label_shift_splits' / sp_name) == sha, f'Split hash mismatch: {sp_name}'
    for tr_rel, sha in pred_seal['seals'].items():
        assert file_hash(root / tr_rel) == sha, f'Track seal hash mismatch: {tr_rel}'

    parent_seals = dict(
        v10=read_json(Path(cfg['v10_root']) / 'predictions_sealed.json')['hashes'],
        cspm=read_json(Path(cfg['cspm_root']) / 'predictions_sealed.json')['hashes'],
        multialpha=read_json(Path(cfg['multialpha_root']) / 'predictions_sealed.json')['hashes'],
        lite=read_json(Path(cfg['lite_root']) / 'predictions_sealed.json')['hashes'],
        baselines=read_json(Path(cfg['baselines_root']) / 'predictions_sealed.json')['hashes'],
        ota=read_json(Path(cfg['ota_root']) / 'predictions_sealed.json')['hashes'],
    )

    tasks = [
        (str(root), tr_rel, cfg, identity, parent_seals, bool(args.replay_only))
        for tr_rel in sorted(pred_seal['seals'].keys())
    ]
    log(f'Running exhaustive replay (replay_only={args.replay_only}) for {len(tasks)} track-contexts on {args.workers} workers...')
    t0 = time.monotonic()

    total_replayed = 0
    total_refs = 0
    nu_rows, na_rows, ls_rows, na_diag_rows = [], [], [], []

    mp_ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=mp_ctx, initializer=_worker_init) as ex:
        futs = [ex.submit(_replay_and_eval_worker, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            total_replayed += int(res['replayed_points'])
            total_refs += int(res['ref_points'])
            nu_rows.extend(res['nu_rows'])
            na_rows.extend(res['na_rows'])
            ls_rows.extend(res['ls_rows'])
            na_diag_rows.extend(res['na_diag_rows'])
            if done % 12 == 0 or done == len(tasks):
                log(f'Evaluated {done}/{len(tasks)} | replayed={total_replayed} | refs={total_refs} | elapsed={time.monotonic()-t0:.1f}s')

    assert total_replayed == int(pred_seal['total_working_points']), 'Total replayed working points mismatch'
    log(f'ZERO-ERROR REPLAY PASSED: {total_replayed} unlabeled working points verified bit-for-bit!')

    if args.replay_only:
        return

    analysis_dir = root / 'analysis'
    analysis_dir.mkdir(parents=True, exist_ok=True)

    core_metrics = (
        'coverage', 'mae_pp', 'ass', 'compute_saving',
        'full_rate', 'worst_class_cov', 'macro_class_cov', 'snr_spread_pp',
    )
    ls_metrics = core_metrics + ('majority_class_cov', 'minority_class_cov')

    # Aggregate CSVs
    nu_by_ds = _aggregate_rows(nu_rows, ('dataset', 'is_cross', 'track', 'nominal', 'n_u', 'method'), core_metrics)
    nu_by_scen = _aggregate_rows(nu_rows, ('dataset', 'scenario', 'track', 'nominal', 'n_u', 'method'), core_metrics)
    na_by_ds = _aggregate_rows(na_rows, ('dataset', 'is_cross', 'track', 'nominal', 'mode', 'n_a', 'n_u', 'method'), core_metrics)
    na_diag_agg = _aggregate_rows(
        na_diag_rows,
        ('dataset', 'is_cross', 'scenario', 'track', 'head', 'n_a'),
        ('delta_snr_sd', 'semigroup_projected_clean', 'l1_vs_na1024', 'tv_vs_na1024', 'l1_vs_sealed'),
    )
    ls_by_ds = _aggregate_rows(ls_rows, ('dataset', 'is_cross', 'track', 'nominal', 'regime', 'method'), ls_metrics)
    ls_by_scen = _aggregate_rows(ls_rows, ('dataset', 'scenario', 'track', 'nominal', 'regime', 'method'), ls_metrics)

    _write_csv(analysis_dir / 'sample_size_nu_by_dataset.csv', nu_by_ds)
    _write_csv(analysis_dir / 'sample_size_nu_by_scenario.csv', nu_by_scen)
    _write_csv(analysis_dir / 'sample_size_na_by_dataset.csv', na_by_ds)
    _write_csv(analysis_dir / 'na_simplex_convergence.csv', na_diag_agg)
    _write_csv(analysis_dir / 'label_shift_by_dataset.csv', ls_by_ds)
    _write_csv(analysis_dir / 'label_shift_by_scenario.csv', ls_by_scen)

    summary = dict(
        identity=identity,
        total_replayed_working_points=int(total_replayed),
        total_bitwise_anchor_checks=int(pred_seal['total_bitwise_anchor_checks']),
        total_isolated_reference_points=int(total_refs),
        elapsed_seconds=round(time.monotonic() - t0, 2),
        tables=dict(
            sample_size_nu_by_dataset=len(nu_by_ds),
            sample_size_nu_by_scenario=len(nu_by_scen),
            sample_size_na_by_dataset=len(na_by_ds),
            na_simplex_convergence=len(na_diag_agg),
            label_shift_by_dataset=len(ls_by_ds),
            label_shift_by_scenario=len(ls_by_scen),
        ),
    )
    atomic_json(analysis_dir / 'robustness_summary.json', summary)
    atomic_json(root / 'state.json', dict(
        status='complete',
        identity=identity,
        predictions_sealed_sha256=file_hash(root / 'predictions_sealed.json'),
        total_working_points=int(total_replayed),
        total_bitwise_anchor_checks=int(pred_seal['total_bitwise_anchor_checks']),
        total_isolated_reference_points=int(total_refs),
    ))
    log(f'Complete! Summary written to {analysis_dir / "robustness_summary.json"}')


if __name__ == '__main__':
    main()
