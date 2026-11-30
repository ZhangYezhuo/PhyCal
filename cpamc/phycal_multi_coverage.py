"""PhyCal-CP Multi-Alpha Study (phycal_multialpha_v1):
6-point nominal coverage reliability study {0.75, 0.80, 0.85, 0.90, 0.95, 0.99}
across all 4 scorer tracks (ResNet18-Adapt, ResNet18-Src, CSPMNet-PhyAdapt, CSPMNet-Src).

Strictly read-only SHA-256-verified reuse of sealed v10/v11/v4 and cspmnet_phycal_v1
bundles, calibrated rank posteriors, and View-Simplex weights. Zero sealed parent
files or original A/U/T waveforms are ever modified.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .phycal_conformal import HEADS as V11_HEADS, pivotal_scores
from .view_mixture import (
    fit_snr_quantile_oof,
    snr_adaptive_scores,
    v11_calibration_records,
)
from .cspmnet_phyadapt import CSPM_HEADS
from .rank_calibration import rank_to_class
from .scores import conformal_quantile
from .shift_calibrators import qtc_threshold
from .confidence_teachers import contexts
from .physical_probe_calibration import _assemble_source_views
from .view_mixture_calibration import _load_folds, _assemble_source_snr_q
from .uda_shift_baselines import decode_threshold, threshold_record
from .uda_cdan_sfcp import load_npz, take
from .unlabeled_cdf import SourceReference, scores_from_logits, estimate_cdf, threshold_from_cdf
from .utils import load_config, read_json, atomic_json, atomic_npz, file_hash, digest, environment, log

ALL_TRACKS: tuple[str, ...] = ('split_cdan', 'original', 'cspmnet_phy_cdan', 'cspmnet_source')
RESNET_TRACKS: tuple[str, ...] = ('split_cdan', 'original')
CSPM_TRACKS: tuple[str, ...] = ('cspmnet_phy_cdan', 'cspmnet_source')


def configuration(path: str = 'configs/phycal_multi_coverage.yaml') -> dict:
    return load_config(path)


def snapshot(root: Path, cfg: dict) -> str:
    v11_root = Path(cfg['v11_root'])
    v10_root = Path(cfg['v10_root'])
    v4_root = Path(cfg['v4_root'])
    cspm_root = Path(cfg['cspm_root'])

    for p_root, name in ((v11_root, 'v11'), (v10_root, 'v10'), (v4_root, 'v4'), (cspm_root, 'cspmnet_phycal_v1')):
        assert read_json(p_root / 'state.json')['status'] == 'complete', f'Parent {name} incomplete'

    v11_proto = read_json(v11_root / 'protocol.json')
    assert int(cfg['pivotal_seed']) == int(v11_proto['config']['pivotal_seed']), 'pivotal_seed must match sealed v11'
    for path, sha in v11_proto['implementation'].items():
        assert file_hash(Path(path)) == sha, f'Sealed v11 implementation changed: {path}'
    cspm_proto = read_json(cspm_root / 'protocol.json')
    for path, sha in cspm_proto['implementation'].items():
        assert file_hash(Path(path)) == sha, f'Sealed cspmnet implementation changed: {path}'

    tracked = [
        'cpamc/phycal_conformal.py',
        'cpamc/view_mixture.py',
        'cpamc/shift_calibrators.py',
        'cpamc/unlabeled_cdf.py',
        'cpamc/scores.py',
        'cpamc/phycal_multi_coverage.py',
        'scripts/evaluate_phycal_multi_coverage.py',
        'tests/test_phycal_multialpha.py',
        'configs/phycal_multi_coverage.yaml',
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
            v11_protocol_sha256=file_hash(v11_root / 'protocol.json'),
            v10_protocol_sha256=file_hash(v10_root / 'protocol.json'),
            v4_protocol_sha256=file_hash(v4_root / 'protocol.json'),
            cspm_protocol_sha256=file_hash(cspm_root / 'protocol.json'),
            environment=environment(),
            target_labels_used=False,
            coverages=[float(c) for c in cfg['coverages']],
            tracks=list(cfg['tracks']),
            heads=list(cfg['heads']),
            primary_marginal_method=cfg['primary_marginal_method'],
            primary_conditional_method=cfg['primary_conditional_method'],
            secondary_pivotal_method=cfg['secondary_pivotal_method'],
            zero_backbone_or_rankhead_retraining=True,
        ))
    return identity


def multialpha_baseline_records(
    track: str,
    src_clean_logits: np.ndarray,
    src_clean_scores: np.ndarray,
    src_y: np.ndarray,
    src_ids: np.ndarray,
    u_logits: np.ndarray,
    u_scores: np.ndarray,
    sfcp_ind_u: np.ndarray,
    coverages: list[float],
) -> list[dict]:
    """Compute exact unlabeled baseline thresholds across arbitrary nominal coverage levels."""
    src_actual = src_clean_scores[np.arange(len(src_y)), src_y]
    ref = SourceReference(src_ids, src_clean_scores, src_y, np.ones(len(src_ids)))
    p_u = softmax(np.asarray(u_logits, dtype=np.float64), axis=1)
    dummy_ps = np.full_like(src_clean_scores, 1.0 / float(src_clean_scores.shape[1]), dtype=np.float64)
    raw = estimate_cdf(u_scores, p_u, ref, dummy_ps, False)
    sfcp_s = u_scores[np.arange(len(u_scores)), np.asarray(sfcp_ind_u, dtype=np.int64)]

    records = []
    for nominal in coverages:
        nom = float(nominal)
        qtc_thr, qdiag = qtc_threshold(src_clean_logits, src_y, u_logits, nom)
        thrs = dict(
            source_lac=(conformal_quantile(src_actual, 1.0 - nom), {}),
            raw_soft=(threshold_from_cdf(raw, nom, len(u_scores)), {}),
            qtc=(qtc_thr, qdiag),
            sfcp_independent=(conformal_quantile(sfcp_s, 1.0 - nom), {}),
        )
        for method, (thr, diag) in thrs.items():
            records.append(dict(
                scorer=track,
                head='baseline',
                method=method,
                score_space='marginal',
                nominal=nom,
                budget=0,
                **threshold_record(thr),
                diagnostics=diag,
            ))
    return records


def _verify_parent_context_files(parent_root: Path, rel: Path, parent_seals: dict, subpaths: list[str]) -> dict[str, str]:
    local_seal_path = parent_root / rel / 'sealed.json'
    rel_seal = str(local_seal_path.relative_to(parent_root))
    assert file_hash(local_seal_path) == parent_seals[rel_seal], f'Parent seal mismatch: {local_seal_path}'
    local = read_json(local_seal_path)
    deps = {str(local_seal_path): parent_seals[rel_seal]}
    for sp in subpaths:
        full = parent_root / rel / sp
        expected = local['hashes'][sp]
        actual = file_hash(full)
        assert actual == expected, f'Parent hash mismatch: {full}'
        deps[str(full)] = actual
    return deps


def seal_context(
    directory: Path,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    cfg: dict,
    identity: str,
    v10_seals: dict,
    v11_seals: dict,
    cspm_seals: dict,
) -> None:
    if (directory / 'sealed.json').exists():
        seal = read_json(directory / 'sealed.json')
        assert seal['identity'] == identity
        for name, sha in seal['hashes'].items():
            assert file_hash(directory / name) == sha
        return

    rel = Path(f'seed_{seed}') / dataset / source / target
    v11_root = Path(cfg['v11_root'])
    v10_root = Path(cfg['v10_root'])
    v4_root = Path(cfg['v4_root'])
    cspm_root = Path(cfg['cspm_root'])
    tracks = tuple(cfg['tracks'])
    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    overlap_covs = [float(c) for c in cfg['overlap_coverages']]
    piv_seed = int(cfg['pivotal_seed'])
    di = ('rml22', 'migou_mod').index(dataset)
    device = cfg['device']

    fold_path = v10_root / f'seed_{seed}' / dataset / source / 'kfold_ids.npz'
    folds = _load_folds(fold_path, int(cfg['n_folds']))
    dependencies = {str(fold_path): file_hash(fold_path)}

    need_resnet = any(tr in RESNET_TRACKS for tr in tracks)
    need_cspm = any(tr in CSPM_TRACKS for tr in tracks)

    if need_resnet:
        v10_sub = ['source_bundles.npz', 'target_bundles.npz']
        dependencies.update(_verify_parent_context_files(v10_root, rel, v10_seals, v10_sub))
        v10_src = load_npz(v10_root / rel / 'source_bundles.npz')
        v10_tgt = load_npz(v10_root / rel / 'target_bundles.npz')
        bank_path = v4_root / f'seed_{seed}' / dataset / source / 'pseudo' / target / 'bank.npz'
        assert file_hash(bank_path) == read_json(bank_path.with_suffix('.json'))['sha256']
        dependencies[str(bank_path)] = file_hash(bank_path)
        v4_bank = load_npz(bank_path, ('ids', 'sfcp_independent'))

    if need_cspm:
        cspm_sub = ['source_bundles.npz', 'target_bundles.npz']
        dependencies.update(_verify_parent_context_files(cspm_root, rel, cspm_seals, cspm_sub))
        cspm_src = load_npz(cspm_root / rel / 'source_bundles.npz')
        cspm_tgt = load_npz(cspm_root / rel / 'target_bundles.npz')

    files_to_hash = []
    bitwise_overlap_checks = 0

    for tr_idx, track in enumerate(tracks):
        is_cspm = track in CSPM_TRACKS
        parent_root = cspm_root if is_cspm else v11_root
        parent_seals = cspm_seals if is_cspm else v11_seals
        parent_heads = CSPM_HEADS if is_cspm else V11_HEADS
        raw_oof_key = 'raw_oof_rank_posteriors' if is_cspm else 'v10_oof_rank_posteriors'
        raw_tgt_key = 'raw_rank_posteriors' if is_cspm else 'v10_rank_posteriors'
        src_bundle = cspm_src if is_cspm else v10_src
        tgt_bundle = cspm_tgt if is_cspm else v10_tgt

        tr_subs = [
            f'{track}/source_calibration.npz',
            f'{track}/simplex_diagnostics.json',
        ] + [f'{track}/predictions/{b}.npz' for b in cfg['seeds']] + [f'{track}/predictions/{b}.json' for b in cfg['seeds']]
        dependencies.update(_verify_parent_context_files(parent_root, rel, parent_seals, tr_subs))

        p_sc_dir = parent_root / rel / track
        p_cal = load_npz(p_sc_dir / 'source_calibration.npz')
        p_diag_all = read_json(p_sc_dir / 'simplex_diagnostics.json')['diagnostics']

        cp_ids = p_cal['ids']
        cp_y = p_cal['labels']
        src_scores_all = p_cal['scores'].astype(np.float64)
        src_clean_logits = src_bundle[f'{track}_logits'][0]
        phys_src_all = src_bundle[f'{track}_phys'].astype(np.float64)
        phys_tgt_all = tgt_bundle[f'{track}_phys'].astype(np.float64)
        classes = src_scores_all.shape[-1]

        raw_oof_rp = {h: p_cal[raw_oof_key][parent_heads.index(h)].astype(np.float64) for h in heads}
        cal_oof_rp = {h: p_cal['cal_oof_rank_posteriors'][parent_heads.index(h)].astype(np.float64) for h in heads}
        sx_w = {h: p_cal[f'simplex_weights_{h}'].astype(np.float64) for h in heads}
        sx_diag = {h: p_diag_all[h] for h in heads}

        # Fit ONLY the class-agnostic signal-physics PinballQuantileMLP across the expanded nominal grid.
        oof_snr_q, tgt_snr_q = {}, {}
        base_seed = int(cfg['multialpha_seed']) + tr_idx * 50000 + di * 1000 + 100 * (source == 'high') + 10 * (target == 'high') + seed
        for h_idx, h in enumerate(heads):
            oq, tq = fit_snr_quantile_oof(
                phys_src_all, phys_tgt_all,
                src_scores_all, cp_y,
                cp_ids, folds, h, cov_list,
                epochs=int(cfg['quantile_epochs']),
                lr=float(cfg['quantile_lr']),
                weight_decay=float(cfg['quantile_weight_decay']),
                batch_size=int(cfg['quantile_batch']),
                seed=base_seed + h_idx * 1000 + 37,
                device=device,
            )
            oof_snr_q[h] = oq
            tgt_snr_q[h] = tq

        oof_raw_clean_q = {h: rank_to_class(raw_oof_rp[h][0], src_scores_all[0]) for h in heads}
        src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq = {}, {}, {}, {}, {}
        for h in heads:
            src_all_s[h], src_all_y[h], src_all_id[h], src_all_q[h] = _assemble_source_views(
                src_scores_all, cp_y, cp_ids, cal_oof_rp, h,
            )
            src_all_sq[h] = _assemble_source_snr_q(oof_snr_q[h], h)

        tr_dir = directory / track
        tr_dir.mkdir(parents=True, exist_ok=True)
        cal_path = tr_dir / 'source_calibration.npz'
        atomic_npz(
            cal_path,
            ids=cp_ids,
            labels=cp_y,
            scores=src_scores_all,
            clean_logits=src_clean_logits,
            raw_oof_rank_posteriors=np.stack([raw_oof_rp[h] for h in heads], axis=0),
            cal_oof_rank_posteriors=np.stack([cal_oof_rp[h] for h in heads], axis=0),
            oof_snr_quantiles=np.stack([oof_snr_q[h] for h in heads], axis=0),
            **{f'simplex_weights_{h}': sx_w[h] for h in heads},
        )
        diag_path = tr_dir / 'simplex_diagnostics.json'
        atomic_json(diag_path, dict(scorer=track, diagnostics=sx_diag))
        files_to_hash.extend((cal_path, diag_path))

        for batch in cfg['seeds']:
            p_pred_path = p_sc_dir / 'predictions' / f'{batch}.npz'
            pf = load_npz(p_pred_path)
            p_recs = read_json(p_pred_path.with_suffix('.json'))['records']
            p_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)

            ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
            pos = np.searchsorted(tgt_bundle['ids'], ids)
            np.testing.assert_array_equal(tgt_bundle['ids'][pos], ids)
            s = scores_from_logits(z)

            if is_cspm:
                sfcp_ind_batch = pf['sfcp_independent']
            else:
                sfcp_ind_batch = take(v4_bank, ids, 'sfcp_independent')

            base_recs = multialpha_baseline_records(
                track, src_clean_logits, src_scores_all[0], cp_y, cp_ids, z[u], s[u], sfcp_ind_batch[u], cov_list,
            )
            base_masks = [s[t] <= decode_threshold(r) for r in base_recs]

            q_raw_rank = np.stack([pf[raw_tgt_key][parent_heads.index(h)] for h in heads], axis=0)
            q_cal_rank = np.stack([pf['cal_rank_posteriors'][parent_heads.index(h)] for h in heads], axis=0)
            q_snr_batch = np.stack([tgt_snr_q[h][:, pos] for h in heads], axis=0)

            q_raw_cls = {h: rank_to_class(q_raw_rank[j], s) for j, h in enumerate(heads)}
            q_cal_cls = {h: rank_to_class(q_cal_rank[j], s) for j, h in enumerate(heads)}
            q_snr_u = {h: q_snr_batch[j][:, u] for j, h in enumerate(heads)}
            q_snr_t = {h: q_snr_batch[j][:, t] for j, h in enumerate(heads)}

            phy_recs, _ = v11_calibration_records(
                track, s[u], ids[u],
                {h: q_raw_cls[h][u] for h in heads},
                {h: q_cal_cls[h][u] for h in heads},
                q_snr_u,
                src_scores_all[0], cp_y, cp_ids, oof_raw_clean_q,
                src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                sx_w, sx_diag, cov_list, piv_seed,
                heads=heads,
            )
            phy_masks = []
            for rec in phy_recs:
                sp = rec['score_space']
                if sp == 'pivotal':
                    phy_masks.append(pivotal_scores(s[t], q_cal_cls[rec['head']][t], ids[t], piv_seed) <= decode_threshold(rec))
                elif sp == 'snr_adaptive':
                    ci = cov_list.index(float(rec['nominal']))
                    phy_masks.append(snr_adaptive_scores(s[t], q_snr_t[rec['head']][ci]) <= decode_threshold(rec))
                else:
                    phy_masks.append(s[t] <= decode_threshold(rec))

            records = base_recs + phy_recs
            masks = np.stack(base_masks + phy_masks, axis=0)

            # Strict bitwise equivalence assertion against sealed parent at overlapping {0.80, 0.90, 0.95}.
            non_pinball_methods = {
                'source_lac', 'sfcp_independent',
                *(f'{h}_source_res' for h in heads),
                *(f'{h}_simplex_raw' for h in heads),
                *(f'{h}_simplex_pbdr_marginal' for h in heads),
                *(f'{h}_simplex_pivotal' for h in heads),
            }
            if track in ('original', 'cspmnet_phy_cdan', 'cspmnet_source'):
                non_pinball_methods.add('raw_soft')
            if track == 'original':
                non_pinball_methods.add('qtc')

            for rec, msk in zip(records, masks):
                if rec['method'] in non_pinball_methods and any(abs(rec['nominal'] - oc) < 1e-9 for oc in overlap_covs):
                    j = next(
                        j for j, pr in enumerate(p_recs)
                        if pr['scorer'] == track and pr['method'] == rec['method'] and abs(float(pr['nominal']) - rec['nominal']) < 1e-9
                    )
                    np.testing.assert_array_equal(msk, p_masks[j])
                    bitwise_overlap_checks += 1

            dest = tr_dir / 'predictions' / f'{batch}.npz'
            atomic_npz(
                dest,
                ids=ids,
                u=u,
                t=t,
                logits=z,
                sfcp_independent=sfcp_ind_batch,
                raw_rank_posteriors=q_raw_rank,
                cal_rank_posteriors=q_cal_rank,
                snr_quantiles=q_snr_batch,
                packed_sets=np.packbits(masks, axis=2),
            )
            atomic_json(dest.with_suffix('.json'), dict(records=records, target_labels_used=False))
            files_to_hash.extend((dest, dest.with_suffix('.json')))

    atomic_json(directory / 'sealed.json', dict(
        identity=identity,
        hashes={str(p.relative_to(directory)): file_hash(p) for p in files_to_hash},
        dependencies=dependencies,
        bitwise_overlap_checks_passed=bitwise_overlap_checks,
        target_labels_used=False,
    ))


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
            v11_seals = read_json(Path(cfg['v11_root']) / 'predictions_sealed.json')['hashes']
            cspm_seals = read_json(Path(cfg['cspm_root']) / 'predictions_sealed.json')['hashes']

            ctx_list = list(contexts(root, cfg))
            if smoke:
                ctx_list = [c for c in ctx_list if c[2] == 'high' and c[3] == 'low']

            seals = {}
            for ds, seed, source, target, directory in ctx_list:
                directory.mkdir(parents=True, exist_ok=True)
                atomic_json(root / 'state.json', dict(
                    status='sealing_multialpha',
                    dataset=ds,
                    training_seed=seed,
                    source=source,
                    target=target,
                ))
                seal_context(directory, ds, seed, source, target, cfg, identity, v10_seals, v11_seals, cspm_seals)
                s_path = directory / 'sealed.json'
                seals[str(s_path.relative_to(root))] = file_hash(s_path)
                log(f'Multi-alpha sealed: {ds} seed={seed} {source}->{target}')

            atomic_json(root / 'predictions_sealed.json', dict(
                identity=identity,
                hashes=seals,
                contexts=len(seals),
                tracks=list(cfg['tracks']),
                coverages=[float(c) for c in cfg['coverages']],
                target_labels_used=False,
            ))
            atomic_json(root / 'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))

        if not predict_only:
            from scripts.evaluate_phycal_multi_coverage import evaluate
            evaluate(root, cfg, smoke=smoke)
    return root


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/phycal_multi_coverage.yaml')
    p.add_argument('--predict-only', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    cfg = configuration(args.config)
    with threadpool_limits(limits=int(cfg['threads'])):
        run(cfg, predict_only=args.predict_only, smoke=args.smoke)


if __name__ == '__main__':
    main()
