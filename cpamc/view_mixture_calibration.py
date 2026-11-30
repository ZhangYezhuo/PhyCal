"""PhyCal-CP v11 (closed-set): Semigroup-Directed View-Simplex PB-DR, strictly
nested 5-fold OOF pure-RPS view recalibration, and Signal-Physics SNR-Adaptive LAC.

Strictly read-only reuse of sealed v10 physical probe bundles and 5-fold rank
predictions after full SHA-256 verification. Sealed v1-v10 & UDA v1-v4 artifacts
and original A/U/T inputs are never modified.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .phycal_conformal import HEADS, head_spec, pivotal_scores
from .view_mixture import (
    v11_head_spec,
    fit_semigroup_simplex_weights,
    nested_oof_rps_recalibrate,
    fit_snr_quantile_oof,
    snr_adaptive_scores,
    v11_calibration_records,
)
from .rank_calibration import rank_to_class
from .scores import conformal_quantile
from .confidence_teachers import contexts
from .physical_probe_calibration import SCORERS, verify_parent_context, _assemble_source_views
from .uda_shift_baselines import decode_threshold, threshold_record
from .uda_cdan_sfcp import load_npz
from .unlabeled_cdf import scores_from_logits
from .utils import load_config, read_json, atomic_json, atomic_npz, file_hash, digest, environment, log
from .wireless_probes import CHANNEL_VIEWS


def configuration(path: str = 'configs/view_mixture_calibration.yaml') -> dict:
    extra = load_config(path)
    parent_cfg = read_json(Path(extra['v10_root']) / 'protocol.json')['config']
    return dict(parent_cfg, **extra)


def snapshot(root: Path, cfg: dict) -> str:
    v10 = Path(cfg['v10_root'])
    assert read_json(v10 / 'state.json')['status'] == 'complete'
    assert tuple(cfg['scorers']) == SCORERS
    assert tuple(cfg['heads']) == HEADS
    assert cfg['primary_scorer'] == 'split_cdan'
    assert cfg['primary_marginal_method'] == 'phy_full_simplex_pbdr_marginal'
    assert cfg['primary_conditional_method'] == 'phy_full_snr_adaptive'

    prior = read_json(v10 / 'protocol.json')
    for path, sha in prior['implementation'].items():
        assert file_hash(Path(path)) == sha, f'Sealed parent implementation changed: {path}'

    new_paths = [
        'cpamc/view_mixture.py',
        'cpamc/view_mixture_calibration.py',
        'scripts/evaluate_view_mixture_calibration.py',
        'tests/test_phycal_v11.py',
        'configs/view_mixture_calibration.yaml',
    ]
    implementation = {p: file_hash(Path(p)) for p in list(prior['implementation']) + new_paths}
    identity = digest(dict(config=cfg, implementation=implementation))
    if (root / 'protocol.json').exists():
        assert read_json(root / 'protocol.json')['identity'] == identity, 'Changed protocol: use a new root'
    else:
        atomic_json(root / 'protocol.json', dict(
            identity=identity,
            config=cfg,
            implementation=implementation,
            v10_protocol_sha256=file_hash(v10 / 'protocol.json'),
            environment=environment(),
            target_labels_used=False,
            primary_scorer=cfg['primary_scorer'],
            primary_marginal_method=cfg['primary_marginal_method'],
            primary_conditional_method=cfg['primary_conditional_method'],
            secondary_pivotal_method=cfg['secondary_pivotal_method'],
            source_roles='Strict read-only reuse of sealed v10 5-fold OOF bundles + nested OOF v11 calibration',
        ))
    return identity


def _load_folds(fold_path: Path, n_folds: int) -> list[dict]:
    data = load_npz(fold_path)
    return [
        dict(
            fold=k,
            fit_ids=data[f'fold_{k}_fit_ids'],
            selection_ids=data[f'fold_{k}_selection_ids'],
            oof_ids=data[f'fold_{k}_oof_ids'],
        )
        for k in range(n_folds)
    ]


def _assemble_source_snr_q(oof_snr_q: np.ndarray, head: str) -> np.ndarray:
    """Flatten (n_q, n_views_total, n_base) -> (n_q, n_allowed * n_base)."""
    allowed = head_spec(head)['allowed_views']
    n_q = oof_snr_q.shape[0]
    return np.stack([np.concatenate([oof_snr_q[c, v] for v in allowed], axis=0) for c in range(n_q)], axis=0)


def seal_context(
    directory: Path,
    v10_dir: Path,
    v10_fold_path: Path,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    batches: dict,
    cfg: dict,
    identity: str,
    dependencies: dict,
) -> None:
    if (directory / 'sealed.json').exists():
        seal = read_json(directory / 'sealed.json')
        assert seal['identity'] == identity
        for name, sha in seal['hashes'].items():
            assert file_hash(directory / name) == sha
        return

    rel = Path(f'seed_{seed}') / dataset / source / target
    v9_dir = Path(cfg['previous_root']) / rel
    v4_orig_dir = Path(cfg['baseline_root']) / f'seed_{seed}' / dataset / source / 'original' / target
    folds = _load_folds(v10_fold_path, int(cfg['n_folds']))
    src_bundle = load_npz(v10_dir / 'source_bundles.npz')
    tgt_bundle = load_npz(v10_dir / 'target_bundles.npz')
    cp_ids = src_bundle['ids']
    cp_y = src_bundle['labels']
    n_base = len(cp_ids)
    ai = tgt_bundle['a_indices']
    piv_seed = int(cfg['pivotal_seed'])
    di = ('rml22', 'migou_mod').index(dataset)
    device = cfg['device']

    files_to_hash = []
    legacy_checked = 0

    for sc_idx, scorer in enumerate(SCORERS):
        sc_dir = directory / scorer
        sc_dir.mkdir(parents=True, exist_ok=True)
        v10_sc_dir = v10_dir / scorer
        v10_cal = load_npz(v10_sc_dir / 'source_calibration.npz')
        np.testing.assert_array_equal(v10_cal['ids'], cp_ids)
        np.testing.assert_array_equal(v10_cal['labels'], cp_y)

        src_scores_all = v10_cal['scores'].astype(np.float64)
        src_ranks_all = src_bundle[f'{scorer}_ranks'].astype(np.int64)
        phys_src_all = src_bundle[f'{scorer}_phys'].astype(np.float64)
        phys_tgt_all = tgt_bundle[f'{scorer}_phys'].astype(np.float64)
        tgt_logits_all = tgt_bundle[f'{scorer}_logits']
        classes = tgt_logits_all.shape[1]

        # Collect v10 target ensemble rank posteriors over the full query pool from sealed v10 predictions.
        # Note: each query frame present in any batch has identical deterministic v10 ensemble rank_posteriors.
        v10_tgt_rp = np.full((len(HEADS), len(tgt_bundle['ids']), classes), np.nan, dtype=np.float64)
        for batch in cfg['seeds']:
            pf10 = load_npz(v10_sc_dir / 'predictions' / f'{batch}.npz', ('ids', 'rank_posteriors'))
            pos = np.searchsorted(tgt_bundle['ids'], pf10['ids'])
            np.testing.assert_array_equal(tgt_bundle['ids'][pos], pf10['ids'])
            existing = np.isfinite(v10_tgt_rp[0, pos, 0])
            if np.any(existing):
                np.testing.assert_allclose(v10_tgt_rp[:, pos[existing]], pf10['rank_posteriors'][:, existing], atol=1e-7)
            v10_tgt_rp[:, pos] = pf10['rank_posteriors']
        # Fill A frames (not evaluated for T, only used if ever queried) with uniform safe placeholder;
        # we only evaluate recalibrated rank posteriors on batch query frames where v10_tgt_rp is exact.
        valid_q_mask = np.isfinite(v10_tgt_rp[0, :, 0])
        v10_tgt_rp[:, ~valid_q_mask] = 1.0 / float(classes)

        v10_oof_rp = {h: v10_cal['oof_rank_posteriors'][j].astype(np.float64) for j, h in enumerate(HEADS)}
        cal_oof_rp = {}
        cal_tgt_rp = {}
        oof_snr_q = {}
        tgt_snr_q = {}
        sx_weights = {}
        sx_diags = {}
        recal_diags = {}

        base_seed = int(cfg['v11_seed']) + sc_idx * 50000 + di * 1000 + 100 * (source == 'high') + 10 * (target == 'high') + seed
        for h_idx, h in enumerate(HEADS):
            h_seed = base_seed + h_idx * 1000
            # 1) Semigroup-Directed View-Simplex EM weights (source Cp allowed views vs unlabeled A).
            w_sx, s_diag, _ = fit_semigroup_simplex_weights(
                phys_src_all, phys_tgt_all[ai], h,
                snr_gate_threshold=float(cfg['snr_gate_threshold']),
                em_iters=int(cfg['em_iters']),
                seed=h_seed + 11,
                device=device,
            )
            sx_weights[h] = w_sx
            sx_diags[h] = s_diag

            # 2) Strictly nested 5-fold OOF pure-RPS mixture-of-views rank recalibration.
            c_oof, c_tgt, r_diag = nested_oof_rps_recalibrate(
                v10_oof_rp[h], v10_tgt_rp[h_idx],
                src_scores_all, src_ranks_all,
                phys_src_all, phys_tgt_all,
                cp_ids, folds, h,
                seed=h_seed + 23,
                device=device,
            )
            cal_oof_rp[h] = c_oof
            cal_tgt_rp[h] = c_tgt
            recal_diags[h] = r_diag

            # 3) 5-fold class-agnostic signal-physics pinball quantile regressor for SNR-Adaptive LAC.
            oq, tq = fit_snr_quantile_oof(
                phys_src_all, phys_tgt_all,
                src_scores_all, cp_y,
                cp_ids, folds, h, cfg['coverages'],
                epochs=int(cfg['quantile_epochs']),
                lr=float(cfg['quantile_lr']),
                weight_decay=float(cfg['quantile_weight_decay']),
                batch_size=int(cfg['quantile_batch']),
                seed=h_seed + 37,
                device=device,
            )
            oof_snr_q[h] = oq
            tgt_snr_q[h] = tq

        # Save out-of-fold source calibration cache for exact post-seal replay.
        oof_v10_clean_q = {h: rank_to_class(v10_oof_rp[h][0], src_scores_all[0]) for h in HEADS}
        src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq = {}, {}, {}, {}, {}
        for h in HEADS:
            src_all_s[h], src_all_y[h], src_all_id[h], src_all_q[h] = _assemble_source_views(
                src_scores_all, cp_y, cp_ids, cal_oof_rp, h,
            )
            src_all_sq[h] = _assemble_source_snr_q(oof_snr_q[h], h)

        cal_path = sc_dir / 'source_calibration.npz'
        atomic_npz(
            cal_path,
            ids=cp_ids,
            labels=cp_y,
            scores=src_scores_all,
            v10_oof_rank_posteriors=np.stack([v10_oof_rp[h] for h in HEADS], axis=0),
            cal_oof_rank_posteriors=np.stack([cal_oof_rp[h] for h in HEADS], axis=0),
            oof_snr_quantiles=np.stack([oof_snr_q[h] for h in HEADS], axis=0),
            **{f'simplex_weights_{h}': sx_weights[h] for h in HEADS},
        )
        diag_path = sc_dir / 'simplex_diagnostics.json'
        atomic_json(diag_path, dict(scorer=scorer, diagnostics=sx_diags, recalibration=recal_diags))
        files_to_hash.extend((cal_path, diag_path))

        # 1) Honest non-circular 1024-frame OOF Source Audit across 5 audit views.
        audit_records = []
        audit_masks = []
        for fold in folds:
            k = int(fold['fold'])
            q_pos = np.searchsorted(cp_ids, fold['oof_ids'])
            r_pos = np.setdiff1d(np.arange(n_base), q_pos)
            r_ids = cp_ids[r_pos]
            r_y = cp_y[r_pos]
            r_clean_s = src_scores_all[0, r_pos]
            r_v10_clean_q = {h: rank_to_class(v10_oof_rp[h][0, r_pos], r_clean_s) for h in HEADS}
            r_all_s, r_all_y, r_all_id, r_all_q, r_all_sq, r_sx_w, r_sx_d = {}, {}, {}, {}, {}, {}, {}
            for h in HEADS:
                allowed = head_spec(h)['allowed_views']
                n_al = len(allowed)
                r_all_s[h] = np.concatenate([src_scores_all[v, r_pos] for v in allowed], axis=0)
                r_all_y[h] = np.tile(r_y, n_al)
                r_all_id[h] = np.tile(r_ids, n_al)
                r_all_q[h] = np.concatenate([rank_to_class(cal_oof_rp[h][v, r_pos], src_scores_all[v, r_pos]) for v in allowed], axis=0)
                r_all_sq[h] = np.stack(
                    [np.concatenate([oof_snr_q[h][ci, v, r_pos] for v in allowed], axis=0) for ci in range(len(cfg['coverages']))],
                    axis=0,
                )
                keep = np.concatenate([v * n_base + r_pos for v in range(n_al)])
                rw = sx_weights[h][keep]
                r_sx_w[h] = rw / max(float(rw.sum()), 1e-18)
                r_sx_d[h] = {**sx_diags[h], 'n_views': n_al}

            for v in (0, 3, 5, 6, 7):
                sv_q = src_scores_all[v, q_pos]
                qv_v10 = {h: rank_to_class(v10_oof_rp[h][v, q_pos], sv_q) for h in HEADS}
                qv_cal = {h: rank_to_class(cal_oof_rp[h][v, q_pos], sv_q) for h in HEADS}
                q_sq = {h: oof_snr_q[h][:, v, q_pos] for h in HEADS}
                recs, _ = v11_calibration_records(
                    scorer, sv_q, cp_ids[q_pos], qv_v10, qv_cal, q_sq,
                    r_clean_s, r_y, r_ids, r_v10_clean_q,
                    r_all_s, r_all_y, r_all_id, r_all_q, r_all_sq,
                    r_sx_w, r_sx_d, cfg['coverages'], piv_seed + 1000 * v,
                )
                r_actual = r_clean_s[np.arange(len(r_y)), r_y]
                recs += [
                    dict(scorer=scorer, head='baseline', method='source_cal_lac', score_space='marginal',
                         nominal=float(n), budget=0, **threshold_record(conformal_quantile(r_actual, 1.0 - n)), diagnostics={})
                    for n in cfg['coverages']
                ]
                for rec in recs:
                    audit_records.append(dict(fold=k, view=v, view_name=CHANNEL_VIEWS[v]['name'], **rec))
                    sp = rec['score_space']
                    if sp == 'pivotal':
                        piv_q = pivotal_scores(sv_q, qv_cal[rec['head']], cp_ids[q_pos], piv_seed + 1000 * v)
                        audit_masks.append(piv_q <= decode_threshold(rec))
                    elif sp == 'snr_adaptive':
                        ci = [float(c) for c in cfg['coverages']].index(float(rec['nominal']))
                        snrs_q = snr_adaptive_scores(sv_q, q_sq[rec['head']][ci])
                        audit_masks.append(snrs_q <= decode_threshold(rec))
                    else:
                        audit_masks.append(sv_q <= decode_threshold(rec))

        audit_npz = sc_dir / 'source_oof_audit.npz'
        audit_json = sc_dir / 'source_oof_audit.json'
        max_fl = max(len(f['oof_ids']) for f in folds)
        padded = np.zeros((len(audit_masks), max_fl, classes), dtype=bool)
        mask_lens = np.array([len(m) for m in audit_masks], dtype=np.int32)
        for idx_m, m in enumerate(audit_masks):
            padded[idx_m, :len(m)] = m
        atomic_npz(audit_npz, packed_sets=np.packbits(padded, axis=2), mask_lens=mask_lens)
        atomic_json(audit_json, dict(records=audit_records, honest_oof_non_circular=True, audit_labels_used=False))
        files_to_hash.extend((audit_npz, audit_json))

        # 2) Target U calibration & T prediction sets across all batches.
        cov_list = [float(c) for c in cfg['coverages']]
        for batch, assigned in batches.items():
            ids, u, t = assigned['ids'], assigned['u'], assigned['t']
            pos = np.searchsorted(tgt_bundle['ids'], ids)
            np.testing.assert_array_equal(tgt_bundle['ids'][pos], ids)
            z = tgt_logits_all[pos]
            s = scores_from_logits(z)

            q_v10_rank = np.stack([v10_tgt_rp[j, pos] for j in range(len(HEADS))], axis=0)
            q_cal_rank = np.stack([cal_tgt_rp[h][pos] for h in HEADS], axis=0)
            q_snr_batch = np.stack([tgt_snr_q[h][:, pos] for h in HEADS], axis=0)  # (H, n_q, N)

            q_v10_cls = {h: rank_to_class(q_v10_rank[j], s) for j, h in enumerate(HEADS)}
            q_cal_cls = {h: rank_to_class(q_cal_rank[j], s) for j, h in enumerate(HEADS)}
            q_snr_u = {h: q_snr_batch[j, :, :][:, u] for j, h in enumerate(HEADS)}
            q_snr_t = {h: q_snr_batch[j, :, :][:, t] for j, h in enumerate(HEADS)}

            extra_recs, _ = v11_calibration_records(
                scorer, s[u], ids[u],
                {h: q_v10_cls[h][u] for h in HEADS},
                {h: q_cal_cls[h][u] for h in HEADS},
                q_snr_u,
                src_scores_all[0], cp_y, cp_ids, oof_v10_clean_q,
                src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                sx_weights, sx_diags, cfg['coverages'], piv_seed,
            )
            extra_masks = []
            for rec in extra_recs:
                sp = rec['score_space']
                if sp == 'pivotal':
                    piv_t = pivotal_scores(s[t], q_cal_cls[rec['head']][t], ids[t], piv_seed)
                    extra_masks.append(piv_t <= decode_threshold(rec))
                elif sp == 'snr_adaptive':
                    ci = cov_list.index(float(rec['nominal']))
                    snrs_t = snr_adaptive_scores(s[t], q_snr_t[rec['head']][ci])
                    extra_masks.append(snrs_t <= decode_threshold(rec))
                else:
                    extra_masks.append(s[t] <= decode_threshold(rec))

            # Carry forward sealed legacy working points bitwise-exact (v9 + v4 + v10 primaries).
            if scorer == 'split_cdan':
                old_p = v9_dir / 'predictions' / f'{batch}.npz'
                old_f = load_npz(old_p)
                np.testing.assert_array_equal(old_f['logits'], z)
                old_recs_raw = read_json(old_p.with_suffix('.json'))['records']
                old_masks_all = np.unpackbits(old_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                keep_methods = {
                    ('student', 'sfcp_independent'),
                    ('split_cdan', 'source_lac'),
                    ('split_cdan', 'sfcp_independent'),
                    ('split_cdan', 'cdan_soft'),
                    ('split_cdan', 'self_soft'),
                    ('split_cdan', 'rank_rps_split_soft'),
                    ('split_cdan', 'six_split_raw'),
                    ('split_cdan', 'six_split_residual'),
                }
                legacy_recs, legacy_masks = [], []
                for rec, msk in zip(old_recs_raw, old_masks_all):
                    if (rec['scorer'], rec['method']) in keep_methods:
                        legacy_recs.append(dict(score_space='marginal', head='legacy', **rec))
                        legacy_masks.append(msk)
                        legacy_checked += 1
            else:
                old_p = v4_orig_dir / 'predictions' / f'{batch}.npz'
                old_f = load_npz(old_p)
                np.testing.assert_array_equal(old_f['logits'], z)
                old_recs_raw = read_json(old_p.with_suffix('.json'))['records']
                old_masks_all = np.unpackbits(old_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                keep_orig = {'source_lac', 'raw_soft', 'dr_raw', 'qtc', 'hard_pseudo', 'sfcp_shared_features', 'sfcp_independent'}
                legacy_recs, legacy_masks = [], []
                for rec, msk in zip(old_recs_raw, old_masks_all):
                    if rec['method'] in keep_orig:
                        legacy_recs.append(dict(scorer='original', score_space='marginal', head='legacy', **rec))
                        legacy_masks.append(msk)
                        legacy_checked += 1

            # Also carry forward sealed v10 primary working points bitwise-exact for direct v10 vs v11 comparison.
            v10_p = v10_sc_dir / 'predictions' / f'{batch}.npz'
            v10_f = load_npz(v10_p)
            np.testing.assert_array_equal(v10_f['logits'], z)
            v10_recs_raw = read_json(v10_p.with_suffix('.json'))['records']
            v10_masks_all = np.unpackbits(v10_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            for rec, msk in zip(v10_recs_raw, v10_masks_all):
                if rec['method'] in ('phy_full_pbdr_marginal', 'phy_full_pbdr_pivotal'):
                    legacy_recs.append(dict(rec, method='v10_' + rec['method'], head='legacy_v10'))
                    legacy_masks.append(msk)
                    legacy_checked += 1

            records = legacy_recs + extra_recs
            masks = np.stack(legacy_masks + extra_masks, axis=0)
            dest = sc_dir / 'predictions' / f'{batch}.npz'
            atomic_npz(
                dest,
                ids=ids,
                u=u,
                t=t,
                logits=z,
                v10_rank_posteriors=q_v10_rank,
                cal_rank_posteriors=q_cal_rank,
                snr_quantiles=q_snr_batch,
                packed_sets=np.packbits(masks, axis=2),
            )
            atomic_json(dest.with_suffix('.json'), dict(records=records, target_labels_used=False, audit_labels_used=False))
            files_to_hash.extend((dest, dest.with_suffix('.json')))

    atomic_json(directory / 'sealed.json', dict(
        identity=identity,
        hashes={str(p.relative_to(directory)): file_hash(p) for p in files_to_hash},
        dependencies=dependencies,
        legacy_working_points_bitwise_equal=legacy_checked,
        target_labels_used=False,
        audit_labels_used_for_fitting=False,
    ))


def run(cfg: dict, predict_only: bool = False) -> Path:
    root = Path(cfg['artifact_root'])
    root.mkdir(parents=True, exist_ok=True)
    v10_root = Path(cfg['v10_root'])
    v9_root = Path(cfg['previous_root'])
    v4_root = Path(cfg['baseline_root'])

    with (root / 'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = snapshot(root, cfg)
        torch.set_num_threads(int(cfg['threads']))
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        if not (root / 'predictions_sealed.json').exists():
            v10_seals = read_json(v10_root / 'predictions_sealed.json')['hashes']
            v9_seals = read_json(v9_root / 'predictions_sealed.json')['hashes']
            v4_seals = read_json(v4_root / 'predictions_sealed.json')['hashes']

            for dataset in cfg['datasets']:
                base_ds = v4_root / dataset
                batches_map = {
                    d: {b: load_npz(base_ds / 'batches' / d / f'{b}.npz', ('ids', 'u', 't')) for b in cfg['seeds']}
                    for d in ('low', 'high')
                }
                for group in ('roles', 'adaptation', 'batches'):
                    dest = root / dataset / group
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        dest.symlink_to((base_ds / group).resolve(), target_is_directory=True)
                v10_iv = read_json(v10_root / dataset / 'inputs_verified.json')
                atomic_json(root / dataset / 'inputs_verified.json', dict(**v10_iv, reused_v10_verified=True))

                for seed in cfg['training_seeds']:
                    for source in cfg['sources']:
                        base = root / f'seed_{seed}' / dataset / source
                        base.mkdir(parents=True, exist_ok=True)
                        v10_fold_path = v10_root / f'seed_{seed}' / dataset / source / 'kfold_ids.npz'
                        assert v10_fold_path.exists()
                        for target in cfg['targets']:
                            directory = base / target
                            directory.mkdir(parents=True, exist_ok=True)
                            rel = Path(f'seed_{seed}') / dataset / source / target
                            verify_parent_context(v10_root, rel, v10_seals)
                            verify_parent_context(v9_root, rel, v9_seals)
                            verify_parent_context(v4_root, Path(f'seed_{seed}') / dataset / source / 'original' / target, v4_seals)

                            atomic_json(root / 'state.json', dict(status='v11_calibrating', dataset=dataset, training_seed=seed, source=source, target=target))
                            deps = {
                                str(v10_fold_path): file_hash(v10_fold_path),
                                str(v10_root / rel / 'sealed.json'): file_hash(v10_root / rel / 'sealed.json'),
                                str(v9_root / rel / 'sealed.json'): file_hash(v9_root / rel / 'sealed.json'),
                                str(v4_root / f'seed_{seed}' / dataset / source / 'original' / target / 'sealed.json'):
                                    file_hash(v4_root / f'seed_{seed}' / dataset / source / 'original' / target / 'sealed.json'),
                            }
                            seal_context(
                                directory, v10_root / rel, v10_fold_path,
                                dataset, seed, source, target,
                                batches_map[target], cfg, identity, deps,
                            )
                            log(f'Closed-set v11 PhyCal-CP sealed: {dataset}, seed={seed}, {source}->{target}')

            seals = {str((d / 'sealed.json').relative_to(root)): file_hash(d / 'sealed.json') for *_, d in contexts(root, cfg)}
            atomic_json(root / 'predictions_sealed.json', dict(
                identity=identity,
                hashes=seals,
                contexts=len(seals),
                scorers=list(SCORERS),
                target_labels_used=False,
                audit_labels_used_for_fitting=False,
                primary_marginal_method=cfg['primary_marginal_method'],
                primary_conditional_method=cfg['primary_conditional_method'],
                secondary_pivotal_method=cfg['secondary_pivotal_method'],
            ))
            atomic_json(root / 'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))

        if not predict_only:
            from scripts.evaluate_view_mixture_calibration import evaluate
            evaluate(root, cfg)
    return root


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/view_mixture_calibration.yaml')
    p.add_argument('--predict-only', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    cfg = configuration(args.config)
    with threadpool_limits(limits=int(cfg['threads'])):
        root = run(cfg, predict_only=args.predict_only or args.verify_only)
        if args.verify_only:
            from scripts.evaluate_view_mixture_calibration import verify_predictions
            verify_predictions(root, cfg)
            log(f'Label-free replay verification passed: {root / "validation.json"}')


if __name__ == '__main__':
    main()
