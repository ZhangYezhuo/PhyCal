"""PhyCal-CP Deployment Robustness Stress Tests (phycal_robustness_v1):
Strictly read-only, zero-retraining stress tests across all three within-dataset
benchmarks (RML22, MIGOU-MOD, Belousov & Ronkin Multipath OTA) x 4 scorer tracks
x 3 risk budgets {90%, 95%, 99%}:
  - Study A (nu_sweep): Unlabeled calibration buffer N_U in {64, 128, 256, 512, 1024}
    with exact bitwise equivalence verified against sealed parents at N_U = 1024.
  - Study B (na_sweep): Semigroup-Gated View-Simplex EM buffer N_A in {64..1024}
    (isolated na_only and joint na_nu_joint regimes).
  - Study C (label_shift): Non-uniform target class priors (dominant_hard_digital,
    dominant_easy_legacy, dirichlet_0p5) jointly with channel shift.

Zero target labels are ever passed to any unlabeled calibration function.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .phycal_baselines import aps_raps_scores
from .phycal_conformal import pivotal_scores
from .phycal_multi_coverage import CSPM_TRACKS, RESNET_TRACKS
from .phycal_track import unified_head_spec
from .view_mixture import (
    compute_snr_shift_delta,
    fit_view_classifier,
    predict_view_posterior,
    snr_adaptive_scores,
    solve_view_simplex_em,
)
from .rank_calibration import rank_to_class
from .scores import conformal_quantile
from .shift_calibrators import ecp_threshold, qtc_threshold
from .physical_probe_calibration import _assemble_source_views
from .view_mixture_calibration import _assemble_source_snr_q
from .source_training import state_hash
from .uda_initial import weighted_source_thresholds
from .uda_shift_baselines import decode_threshold, threshold_record
from .uda_cdan_sfcp import load_npz
from .array_utils import array_hash
from .unlabeled_cdf import (
    SourceReference,
    estimate_cdf,
    posterior,
    scores_from_logits,
    threshold_from_cdf,
)
from .utils import (
    atomic_json,
    atomic_npz,
    digest,
    environment,
    file_hash,
    load_config,
    log,
    read_json,
)

ALL_TRACKS: tuple[str, ...] = ('split_cdan', 'original', 'cspmnet_phy_cdan', 'cspmnet_source')
ALL_HEADS: tuple[str, ...] = ('phy_full', 'phy_analytic_lite')
BASELINE_METHODS: tuple[str, ...] = (
    'source_lac',
    'source_aps',
    'raw_soft',
    'wcp',
    'ecp',
    'qtc',
    'pseudocal_soft',
    'sfcp_independent',
)


def configuration(path: str = 'configs/phycal_robustness.yaml') -> dict:
    return load_config(path)


def _worker_init() -> None:
    torch.set_num_threads(1)
    threadpool_limits(limits=1)


def _stable_seed(*parts: object) -> int:
    payload = '|'.join(str(p) for p in parts).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], 'little')


def robustness_contexts(root: Path, cfg: dict):
    """Yield (dataset, seed, source, target, context_dir) across all 3 within-dataset benchmarks."""
    for ds_name, ds_cfg in cfg['datasets'].items():
        doms = list(ds_cfg['domains'])
        for seed in cfg['training_seeds']:
            for src in doms:
                for tgt in doms:
                    yield (
                        str(ds_name),
                        int(seed),
                        str(src),
                        str(tgt),
                        root / str(ds_name) / f'seed_{int(seed)}' / f'{src}_to_{tgt}',
                    )


def allocate_exact_counts(
    probs: np.ndarray,
    total_n: int,
    available: np.ndarray,
) -> np.ndarray:
    """Largest-remainder integer allocation respecting per-class availability and >=1 floor."""
    p = np.asarray(probs, dtype=np.float64)
    avail = np.asarray(available, dtype=np.int64)
    k = len(p)
    if k == 0 or total_n < k or int(avail.sum()) < int(total_n):
        raise ValueError('Infeasible integer count allocation')
    if (p <= 0).any() or not np.isfinite(p).all():
        raise ValueError('Strictly positive finite class probabilities required')
    p = p / p.sum()
    raw = p * float(total_n)
    counts = np.maximum(1, np.floor(raw).astype(np.int64))
    counts = np.minimum(counts, avail)

    diff = int(total_n) - int(counts.sum())
    if diff > 0:
        frac = raw - np.floor(raw)
        order = np.argsort(-frac, kind='stable')
        while diff > 0:
            progressed = False
            for c in order:
                if counts[c] < avail[c]:
                    counts[c] += 1
                    diff -= 1
                    progressed = True
                    if diff == 0:
                        break
            if not progressed:
                raise RuntimeError('Unable to reach exact target total_n')
    elif diff < 0:
        frac = raw - np.floor(raw)
        order = np.argsort(frac, kind='stable')
        while diff < 0:
            progressed = False
            for c in order:
                if counts[c] > 1:
                    counts[c] -= 1
                    diff += 1
                    progressed = True
                    if diff == 0:
                        break
            if not progressed:
                raise RuntimeError('Unable to reduce to exact target total_n')

    assert int(counts.sum()) == int(total_n)
    assert np.all(counts >= 1) and np.all(counts <= avail)
    return counts


def generate_dirichlet_prior(
    k: int,
    alpha: float,
    min_prob: float,
    max_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a Dirichlet(alpha) class prior clipped cleanly to [min_prob, max_prob]."""
    p = rng.dirichlet(np.full(int(k), float(alpha), dtype=np.float64))
    for _ in range(50):
        p = np.clip(p, float(min_prob), float(max_prob))
        p = p / p.sum()
        if np.all(p >= float(min_prob) - 1e-12) and np.all(p <= float(max_prob) + 1e-12):
            break
    p = np.clip(p, float(min_prob), float(max_prob))
    p = p / p.sum()
    return p.astype(np.float64)


def _regime_prior(
    regime: str,
    classes: list[str],
    ds_cfg: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    k = len(classes)
    if regime in ('dominant_hard_digital', 'dominant_easy_legacy'):
        key = 'dominant_hard_classes' if regime == 'dominant_hard_digital' else 'dominant_easy_classes'
        dom_names = list(ds_cfg[key])
        dom_idx = [classes.index(c) for c in dom_names]
        dom_mass = float(ds_cfg['dominant_mass'])
        tail_mass = 1.0 - dom_mass
        p = np.full(k, tail_mass / float(k - len(dom_idx)), dtype=np.float64)
        for idx in dom_idx:
            p[idx] = dom_mass / float(len(dom_idx))
        return p / p.sum()
    if regime == 'dirichlet_0p5':
        return generate_dirichlet_prior(
            k=k,
            alpha=float(cfg['label_shift_dirichlet_alpha']),
            min_prob=float(cfg['label_shift_min_prob']),
            max_prob=float(cfg['label_shift_max_prob']),
            rng=rng,
        )
    raise ValueError(f'Unknown label-shift regime: {regime}')


def prepare_label_shift_splits(cfg: dict, root: Path, datasets_filter: list[str] | None = None) -> dict[str, str]:
    """Environment-only target traffic simulator (runs before calibration; writes IDs ONLY).

    Draws paired disjoint (U_skew, T_skew) without replacement from sealed pool_ids = query_ids \\ A
    under realistic non-uniform class priors. Never writes u_labels or t_labels to disk.
    """
    split_dir = root / 'label_shift_splits'
    split_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}

    prep_root = Path(cfg['prepared_root'])
    v10_root = Path(cfg['v10_root'])
    ota_root = Path(cfg['ota_root'])
    regimes = list(cfg['label_shift_regimes'])
    n_rep = int(cfg['label_shift_repeats'])
    n_u = int(cfg['label_shift_nu'])
    n_t = int(cfg['label_shift_nt'])
    base_seed = int(cfg['label_shift_seed'])

    for ds_name, ds_cfg in cfg['datasets'].items():
        if datasets_filter is not None and ds_name not in datasets_filter:
            continue
        manifest = read_json(prep_root / ds_name / 'manifest.json')
        classes = list(manifest['classes'])
        k = len(classes)
        meta = load_npz(prep_root / ds_name / 'metadata.npz', ('labels',))
        all_labels = meta['labels'].astype(np.int64)
        seed0 = int(cfg['training_seeds'][0])
        src0 = str(ds_cfg['domains'][0])

        for tgt in ds_cfg['domains']:
            out_npz = split_dir / f'{ds_name}_{tgt}.npz'
            out_json = split_dir / f'{ds_name}_{tgt}.json'

            if ds_name == 'multipath_ota':
                tb = load_npz(ota_root / f'seed_{seed0}' / f'{src0}_to_{tgt}' / 'target_bundles.npz', ('ids', 'a_ids'))
            else:
                tb = load_npz(v10_root / f'seed_{seed0}' / ds_name / src0 / tgt / 'target_bundles.npz', ('ids', 'a_ids'))
            a_set = set(int(x) for x in tb['a_ids'].tolist())
            pool_ids = np.array(sorted(int(x) for x in tb['ids'].tolist() if int(x) not in a_set), dtype=np.int64)
            pool_y = all_labels[pool_ids]
            by_class = [pool_ids[pool_y == c] for c in range(k)]
            avail = np.array([len(arr) for arr in by_class], dtype=np.int64)

            if out_npz.exists() and out_json.exists():
                rec = read_json(out_json)
                if rec.get('pool_hash') == array_hash(pool_ids) and rec.get('npz_sha256') == file_hash(out_npz):
                    hashes[f'{ds_name}_{tgt}.npz'] = rec['npz_sha256']
                    hashes[f'{ds_name}_{tgt}.json'] = file_hash(out_json)
                    continue

            u_ids_all = np.empty((len(regimes), n_rep, n_u), dtype=np.int64)
            t_ids_all = np.empty((len(regimes), n_rep, n_t), dtype=np.int64)
            priors_all = np.empty((len(regimes), n_rep, k), dtype=np.float64)
            counts_u_all = np.empty((len(regimes), n_rep, k), dtype=np.int64)
            counts_t_all = np.empty((len(regimes), n_rep, k), dtype=np.int64)

            for r_idx, regime in enumerate(regimes):
                for rep in range(n_rep):
                    rng = np.random.default_rng(_stable_seed(base_seed, ds_name, tgt, regime, rep))
                    pi_t = _regime_prior(regime, classes, ds_cfg, cfg, rng)
                    c_tot = allocate_exact_counts(pi_t, n_u + n_t, avail)
                    c_u = allocate_exact_counts(pi_t, n_u, c_tot - 1)
                    c_t = c_tot - c_u
                    assert np.all(c_u >= 1) and np.all(c_t >= 1) and np.all(c_u + c_t <= avail)

                    u_parts, t_parts = [], []
                    for c in range(k):
                        chosen = rng.choice(by_class[c], size=int(c_u[c] + c_t[c]), replace=False)
                        u_parts.append(chosen[:int(c_u[c])])
                        t_parts.append(chosen[int(c_u[c]):])
                    u_draw = np.concatenate(u_parts)
                    t_draw = np.concatenate(t_parts)
                    rng.shuffle(u_draw)
                    rng.shuffle(t_draw)

                    assert len(np.unique(u_draw)) == n_u and len(np.unique(t_draw)) == n_t
                    assert len(set(u_draw.tolist()) & set(t_draw.tolist())) == 0
                    assert len((set(u_draw.tolist()) | set(t_draw.tolist())) & a_set) == 0

                    u_ids_all[r_idx, rep] = u_draw
                    t_ids_all[r_idx, rep] = t_draw
                    priors_all[r_idx, rep] = pi_t
                    counts_u_all[r_idx, rep] = c_u
                    counts_t_all[r_idx, rep] = c_t

            # Strictly IDs and prior metadata ONLY (never u_labels / t_labels!).
            atomic_npz(
                out_npz,
                u_ids=u_ids_all,
                t_ids=t_ids_all,
                target_priors=priors_all,
                counts_u=counts_u_all,
                counts_t=counts_t_all,
            )
            atomic_json(out_json, dict(
                dataset=ds_name,
                target_domain=tgt,
                classes=classes,
                regimes=regimes,
                repeats=n_rep,
                n_u=n_u,
                n_t=n_t,
                pool_size=int(len(pool_ids)),
                pool_min_class_count=int(avail.min()),
                pool_hash=array_hash(pool_ids),
                npz_sha256=file_hash(out_npz),
                contains_target_labels=False,
            ))
            hashes[f'{ds_name}_{tgt}.npz'] = file_hash(out_npz)
            hashes[f'{ds_name}_{tgt}.json'] = file_hash(out_json)

    return hashes


def snapshot(root: Path, cfg: dict) -> str:
    """Verify all sealed parent artifacts strictly read-only and freeze protocol identity."""
    parents = (
        ('v10_root', 'snr_aware_calibration_v10'),
        ('cspm_root', 'cspmnet_phycal_v1'),
        ('multialpha_root', 'phycal_multialpha_v1'),
        ('lite_root', 'phycal_lite_v1'),
        ('baselines_root', 'phycal_baselines_v1'),
        ('ota_root', 'phycal_multipath_ota_v1'),
    )
    parent_proto_hashes: dict[str, str] = {}
    for key, name in parents:
        p_root = Path(cfg[key])
        assert read_json(p_root / 'state.json')['status'] == 'complete', f'Sealed parent incomplete: {name}'
        proto_path = p_root / 'protocol.json'
        parent_proto_hashes[name] = file_hash(proto_path)

    tracked = [
        'cpamc/phycal_conformal.py',
        'cpamc/view_mixture.py',
        'cpamc/phycal_baselines.py',
        'cpamc/phycal_track.py',
        'cpamc/shift_calibrators.py',
        'cpamc/unlabeled_cdf.py',
        'cpamc/scores.py',
        'cpamc/uda_initial.py',
        'cpamc/phycal_robustness.py',
        'scripts/evaluate_phycal_robustness.py',
        'tests/test_phycal_robustness_v1.py',
        'configs/phycal_robustness.yaml',
    ]
    implementation = {p: file_hash(Path(p)) for p in tracked}
    identity = digest(dict(config=cfg, implementation=implementation, parent_protocols=parent_proto_hashes))
    proto_file = root / 'protocol.json'
    if proto_file.exists():
        assert read_json(proto_file)['identity'] == identity, 'Changed protocol: use a new artifact_root'
    else:
        atomic_json(proto_file, dict(
            identity=identity,
            config=cfg,
            implementation=implementation,
            parent_protocols=parent_proto_hashes,
            environment=environment(),
            target_labels_used=False,
            zero_backbone_or_rankhead_retraining=True,
            tracks=list(cfg['tracks']),
            heads=list(cfg['heads']),
            coverages=[float(c) for c in cfg['coverages']],
            nu_budgets=[int(x) for x in cfg['nu_budgets']],
            na_budgets=[int(x) for x in cfg['na_budgets']],
            label_shift_regimes=list(cfg['label_shift_regimes']),
        ))
    return identity


def _verify_parent_files(parent_root: Path, rel: Path, parent_seals: dict, subpaths: list[str]) -> dict[str, str]:
    local_seal_path = parent_root / rel / 'sealed.json'
    rel_seal = str(local_seal_path.relative_to(parent_root))
    assert file_hash(local_seal_path) == parent_seals[rel_seal], f'Parent seal mismatch: {local_seal_path}'
    local = read_json(local_seal_path)
    deps = {str(local_seal_path): parent_seals[rel_seal]}
    for sp in subpaths:
        full = parent_root / rel / sp
        expected = local['hashes'][sp]
        actual = file_hash(full)
        assert actual == expected, f'Parent file hash mismatch: {full}'
        deps[str(full)] = actual
    return deps


def load_sealed_track_pool(
    dataset: str,
    seed: int,
    source: str,
    target: str,
    track: str,
    cfg: dict,
    parent_seals: dict[str, dict],
) -> tuple[dict, dict[str, str]]:
    """Strictly read-only loader assembling unified per-frame unlabeled pool & sealed source views.

    NEVER reads target labels or target SNR metadata.
    """
    parent_covs = [float(c) for c in cfg['parent_coverages']]
    covs = [float(c) for c in cfg['coverages']]
    cov_idx = np.array([parent_covs.index(c) for c in covs], dtype=np.int64)
    batches = [int(b) for b in cfg['datasets'][dataset]['batches']]
    deps: dict[str, str] = {}

    if dataset == 'multipath_ota':
        ota_root = Path(cfg['ota_root'])
        rel = Path(f'seed_{seed}') / f'{source}_to_{target}'
        subpaths = [
            'source_bundles.npz',
            'target_bundles.npz',
            'nuisance_embeddings.npz',
            'gpu_stage.json',
            f'{track}/phycal_calibration.npz',
            f'{track}/phycal_calibration.json',
        ] + [f'{track}/predictions/{b}.npz' for b in batches] + [f'{track}/predictions/{b}.json' for b in batches]
        deps.update(_verify_parent_files(ota_root, rel, parent_seals['ota'], subpaths))

        ctx = ota_root / rel
        src_b = load_npz(ctx / 'source_bundles.npz')
        tgt_b = load_npz(ctx / 'target_bundles.npz')
        nuis = load_npz(ctx / 'nuisance_embeddings.npz')
        gpu_meta = read_json(ctx / 'gpu_stage.json')
        cal = load_npz(ctx / track / 'phycal_calibration.npz')
        cal_json = read_json(ctx / track / 'phycal_calibration.json')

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
        parent_anchor_refs = {}
        for b in batches:
            p_path = ctx / track / 'predictions' / f'{b}.npz'
            pf = load_npz(p_path, ('ids', 'u', 't', 'packed_sets'))
            sealed_batches[b] = dict(ids=pf['ids'].astype(np.int64), u=pf['u'].astype(np.int64), t=pf['t'].astype(np.int64))
            parent_anchor_refs[b] = dict(
                ota_path=str(p_path),
                ota_json=str(p_path.with_suffix('.json')),
            )
    else:
        is_cspm = track in CSPM_TRACKS
        rel = Path(f'seed_{seed}') / dataset / source / target
        bundle_root = Path(cfg['cspm_root'] if is_cspm else cfg['v10_root'])
        bundle_seal_key = 'cspm' if is_cspm else 'v10'
        ma_root = Path(cfg['multialpha_root'])
        lite_root = Path(cfg['lite_root'])
        base_root = Path(cfg['baselines_root'])

        parent_batches = [int(b) for b in cfg['datasets'][dataset].get('parent_batches', cfg['datasets'][dataset]['batches'])]
        deps.update(_verify_parent_files(bundle_root, rel, parent_seals[bundle_seal_key], ['source_bundles.npz', 'target_bundles.npz']))
        ma_subs = [f'{track}/source_calibration.npz', f'{track}/simplex_diagnostics.json'] + [
            f'{track}/predictions/{b}.npz' for b in parent_batches
        ] + [f'{track}/predictions/{b}.json' for b in parent_batches]
        deps.update(_verify_parent_files(ma_root, rel, parent_seals['multialpha'], ma_subs))

        lite_subs = [f'{track}/source_calibration.npz', f'{track}/simplex_diagnostics.json'] + [
            f'{track}/predictions/{b}.npz' for b in parent_batches
        ] + [f'{track}/predictions/{b}.json' for b in parent_batches]
        deps.update(_verify_parent_files(lite_root, rel, parent_seals['lite'], lite_subs))

        base_subs = [f'{track}/nuisance.npz', f'{track}/nuisance.json'] + [
            f'{track}/predictions/{b}.npz' for b in parent_batches
        ] + [f'{track}/predictions/{b}.json' for b in parent_batches]
        deps.update(_verify_parent_files(base_root, rel, parent_seals['baselines'], base_subs))

        src_b = load_npz(bundle_root / rel / 'source_bundles.npz')
        tgt_b = load_npz(bundle_root / rel / 'target_bundles.npz')
        ma_cal = load_npz(ma_root / rel / track / 'source_calibration.npz')
        ma_diag = read_json(ma_root / rel / track / 'simplex_diagnostics.json')['diagnostics']
        lite_cal = load_npz(lite_root / rel / track / 'source_calibration.npz')
        lite_diag = read_json(lite_root / rel / track / 'simplex_diagnostics.json')['diagnostics']
        base_nuis = load_npz(base_root / rel / track / 'nuisance.npz')
        base_json = read_json(base_root / rel / track / 'nuisance.json')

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
        classes = src_scores_all.shape[-1]

        np.testing.assert_array_equal(base_nuis['query_ids'], tgt_ids)
        w_cp = base_nuis['w_cp'].astype(np.float64)
        w_query = base_nuis['w_query'].astype(np.float64)
        wcp_diag = dict(base_json['wcp_diag'])
        pseudocal_info = dict(base_json['pseudocal'])

        # Assemble exact per-frame target predictions across the union of all sealed batches (pool_ids = query_ids \ A).
        n_q = len(tgt_ids)
        tgt_sfcp_ind = np.full(n_q, -1, dtype=np.int64)
        full_tgt_rp = np.full((n_q, classes), np.nan, dtype=np.float64)
        full_tgt_sq = np.full((len(covs), n_q), np.nan, dtype=np.float64)
        lite_tgt_rp = np.full((n_q, classes), np.nan, dtype=np.float64)
        lite_tgt_sq = np.full((len(covs), n_q), np.nan, dtype=np.float64)
        filled = np.zeros(n_q, dtype=bool)

        sealed_batches = {}
        parent_anchor_refs = {}
        for b in parent_batches:
            ma_p = ma_root / rel / track / 'predictions' / f'{b}.npz'
            lt_p = lite_root / rel / track / 'predictions' / f'{b}.npz'
            bs_p = base_root / rel / track / 'predictions' / f'{b}.npz'
            mpf = load_npz(ma_p, ('ids', 'u', 't', 'sfcp_independent', 'cal_rank_posteriors', 'snr_quantiles'))
            lpf = load_npz(lt_p, ('ids', 'cal_rank_posteriors', 'snr_quantiles'))

            b_ids = mpf['ids'].astype(np.int64)
            np.testing.assert_array_equal(lpf['ids'].astype(np.int64), b_ids)
            pos = np.searchsorted(tgt_ids, b_ids)
            np.testing.assert_array_equal(tgt_ids[pos], b_ids)

            sf_b = mpf['sfcp_independent'].astype(np.int64)
            frp_b = mpf['cal_rank_posteriors'][0].astype(np.float64)
            fsq_b = mpf['snr_quantiles'][0, cov_idx].astype(np.float64)
            lrp_b = lpf['cal_rank_posteriors'][0].astype(np.float64)
            lsq_b = lpf['snr_quantiles'][0, cov_idx].astype(np.float64)

            already = filled[pos]
            if np.any(already):
                ap = pos[already]
                np.testing.assert_array_equal(tgt_sfcp_ind[ap], sf_b[already])
                np.testing.assert_allclose(full_tgt_rp[ap], frp_b[already], atol=0.0, rtol=0.0)
                np.testing.assert_allclose(full_tgt_sq[:, ap], fsq_b[:, already], atol=0.0, rtol=0.0)
                np.testing.assert_allclose(lite_tgt_rp[ap], lrp_b[already], atol=0.0, rtol=0.0)
                np.testing.assert_allclose(lite_tgt_sq[:, ap], lsq_b[:, already], atol=0.0, rtol=0.0)

            tgt_sfcp_ind[pos] = sf_b
            full_tgt_rp[pos] = frp_b
            full_tgt_sq[:, pos] = fsq_b
            lite_tgt_rp[pos] = lrp_b
            lite_tgt_sq[:, pos] = lsq_b
            filled[pos] = True

            sealed_batches[b] = dict(ids=b_ids, u=mpf['u'].astype(np.int64), t=mpf['t'].astype(np.int64))
            parent_anchor_refs[b] = dict(
                ma_path=str(ma_p), ma_json=str(ma_p.with_suffix('.json')),
                lite_path=str(lt_p), lite_json=str(lt_p.with_suffix('.json')),
                base_path=str(bs_p), base_json=str(bs_p.with_suffix('.json')),
            )

        pool_mask = np.ones(n_q, dtype=bool)
        pool_mask[a_indices] = False
        assert np.all(filled[pool_mask]), 'Missing target pool frame across sealed batches'

        cal_oof_rp = dict(
            phy_full=ma_cal['cal_oof_rank_posteriors'][0].astype(np.float64),
            phy_analytic_lite=lite_cal['cal_oof_rank_posteriors'][0].astype(np.float64),
        )
        cal_tgt_rp = dict(phy_full=full_tgt_rp, phy_analytic_lite=lite_tgt_rp)
        oof_snr_q = dict(
            phy_full=ma_cal['oof_snr_quantiles'][0, cov_idx].astype(np.float64),
            phy_analytic_lite=lite_cal['oof_snr_quantiles'][0, cov_idx].astype(np.float64),
        )
        tgt_snr_q = dict(phy_full=full_tgt_sq, phy_analytic_lite=lite_tgt_sq)
        sx_weights = dict(
            phy_full=ma_cal['simplex_weights_phy_full'].astype(np.float64),
            phy_analytic_lite=lite_cal['simplex_weights_phy_analytic_lite'].astype(np.float64),
        )
        sx_diags = dict(
            phy_full=dict(ma_diag['phy_full']),
            phy_analytic_lite=dict(lite_diag['phy_analytic_lite']),
        )

    # Precompute source-only flattened views, pivotal scores, and APS scores (strictly zero target data).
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
        n_views = len(allowed)
        n_base = len(cp_ids)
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
        src_all_s[h] = sa
        src_all_y[h] = ya
        src_all_id[h] = ia
        src_all_q[h] = qa
        src_all_sq[h] = sqa
        src_all_piv[h] = piv_s

    pool = dict(
        dataset=dataset,
        seed=seed,
        source=source,
        target=target,
        track=track,
        classes=int(src_scores_all.shape[-1]),
        cp_ids=cp_ids,
        cp_y=cp_y,
        src_clean_logits=src_clean_logits,
        src_clean_scores=src_clean_scores,
        src_actual=src_actual,
        src_aps_actual=src_aps_actual,
        src_p_clean=src_p_clean,
        src_phys=src_phys,
        tgt_ids=tgt_ids,
        a_ids=a_ids,
        a_indices=a_indices,
        tgt_logits=tgt_logits,
        tgt_phys=tgt_phys,
        tgt_sfcp_ind=tgt_sfcp_ind,
        w_cp=w_cp,
        w_query=w_query,
        wcp_diag=wcp_diag,
        pseudocal_info=pseudocal_info,
        cal_tgt_rp=cal_tgt_rp,
        tgt_snr_q=tgt_snr_q,
        sx_weights=sx_weights,
        sx_diags=sx_diags,
        src_all_s=src_all_s,
        src_all_y=src_all_y,
        src_all_id=src_all_id,
        src_all_q=src_all_q,
        src_all_sq=src_all_sq,
        src_all_piv=src_all_piv,
        sealed_batches=sealed_batches,
        parent_anchor_refs=parent_anchor_refs,
    )
    return pool, deps


def fit_na_simplex_curve(
    src_phys: np.ndarray,
    tgt_phys_a: np.ndarray,
    sealed_sx_diag: dict[str, dict],
    na_budgets: list[int],
    snr_gate_threshold: float,
    em_iters: int,
    perm_a: np.ndarray,
    vclf_seed_base: int,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, dict[int, dict]]]:
    """Fit label-free Semigroup-Gated View-Simplex EM along nested unbiased prefixes of A.

    Fits the source-only view classifier once per head so the N_A curve isolates pure target EM
    sample complexity without seed-jump artifacts.
    """
    n_base = src_phys.shape[1]
    weights_by_head: dict[str, dict[int, np.ndarray]] = {}
    diags_by_head: dict[str, dict[int, dict]] = {}

    for h_idx, head in enumerate(ALL_HEADS):
        spec = unified_head_spec(head)
        allowed = spec['allowed_views']
        sig_cols = np.asarray(spec['sig_cols'], dtype=np.int64)
        n_allowed = len(allowed)

        z_src = src_phys[allowed][:, :, sig_cols].astype(np.float64)
        vclf = fit_view_classifier(z_src, seed=int(vclf_seed_base) + 1009 * h_idx, device='cpu')
        pa_perm = tgt_phys_a[perm_a]
        p_a_all = predict_view_posterior(vclf, pa_perm[:, sig_cols].astype(np.float64), device='cpu')

        w_map: dict[int, np.ndarray] = {}
        d_map: dict[int, dict] = {}
        pi_by_na: dict[int, np.ndarray] = {}
        sealed_pi = np.asarray(sealed_sx_diag[head]['view_weights'], dtype=np.float64)

        for na in [int(x) for x in na_budgets]:
            delta_snr = compute_snr_shift_delta(src_phys[0], pa_perm[:na], spec['snr_cols'])
            pi_em = solve_view_simplex_em(p_a_all[:na], max_iter=int(em_iters))
            projected = bool(delta_snr >= float(snr_gate_threshold))
            if projected:
                pi_star = np.zeros(n_allowed, dtype=np.float64)
                pi_star[0] = 1.0
            else:
                pi_star = pi_em.copy()
            w_star = np.repeat(pi_star / float(n_base), n_base)
            w_star /= max(float(w_star.sum()), 1e-18)
            w_map[na] = w_star
            pi_by_na[na] = pi_star
            d_map[na] = dict(
                na=na,
                delta_snr_sd=float(delta_snr),
                semigroup_projected_clean=projected,
                view_clf_train_acc=float(vclf['train_acc']),
                n_views=int(n_allowed),
                n_base=int(n_base),
                ess_base=float(n_base),
                view_weights=[float(x) for x in pi_star],
                raw_em_weights=[float(x) for x in pi_em],
                l1_vs_sealed=float(np.abs(pi_star - sealed_pi).sum()),
            )

        pi_full_na = pi_by_na[max(int(x) for x in na_budgets)]
        for na in [int(x) for x in na_budgets]:
            l1 = float(np.abs(pi_by_na[na] - pi_full_na).sum())
            d_map[na]['l1_vs_na1024'] = l1
            d_map[na]['tv_vs_na1024'] = 0.5 * l1

        weights_by_head[head] = w_map
        diags_by_head[head] = d_map

    return weights_by_head, diags_by_head


def _precompute_target_eval_tensors(pool: dict, t_pos: np.ndarray, t_ids: np.ndarray, cfg: dict) -> dict:
    """Precompute test-set scores (LAC, APS, pivotal, SNR-adaptive) once per T split."""
    t_logits = pool['tgt_logits'][t_pos]
    t_scores = scores_from_logits(t_logits)
    t_aps = aps_raps_scores(t_logits, t_ids, int(cfg['aps_seed']), 'aps')
    w_t = pool['w_query'][t_pos]
    piv_seed = int(cfg['pivotal_seed'])
    covs = [float(c) for c in cfg['coverages']]

    t_piv = {}
    t_snrs = {}
    for h in ALL_HEADS:
        qt = rank_to_class(pool['cal_tgt_rp'][h][t_pos], t_scores)
        t_piv[h] = pivotal_scores(t_scores, qt, t_ids, piv_seed)
        t_snrs[h] = [snr_adaptive_scores(t_scores, pool['tgt_snr_q'][h][ci, t_pos]) for ci in range(len(covs))]

    return dict(
        t_scores=t_scores,
        t_aps=t_aps,
        w_t=w_t,
        t_piv=t_piv,
        t_snrs=t_snrs,
    )


def compute_full_unlabeled_suite(
    pool: dict,
    u_pos: np.ndarray,
    u_ids: np.ndarray,
    t_tensors: dict,
    sx_weights: dict[str, np.ndarray],
    sx_diags: dict[str, dict],
    cfg: dict,
    extra_meta: dict,
) -> tuple[list[dict], np.ndarray]:
    """Pure zero-target-label calibration & prediction boundary for all 14 unlabeled methods."""
    track = pool['track']
    covs = [float(c) for c in cfg['coverages']]
    piv_seed = int(cfg['pivotal_seed'])

    u_logits = pool['tgt_logits'][u_pos]
    u_scores = scores_from_logits(u_logits)
    n_u = len(u_scores)

    t_scores = t_tensors['t_scores']
    t_aps = t_tensors['t_aps']
    w_t = t_tensors['w_t']

    cp_ids = pool['cp_ids']
    cp_y = pool['cp_y']
    src_clean_logits = pool['src_clean_logits']
    src_clean_scores = pool['src_clean_scores']
    src_actual = pool['src_actual']
    src_aps_actual = pool['src_aps_actual']
    w_cp = pool['w_cp']
    wcp_diag = pool['wcp_diag']
    pc_info = pool['pseudocal_info']

    # Core + extended baselines
    ref = SourceReference(cp_ids, src_clean_scores, cp_y, np.ones(len(cp_ids)))
    p_u = softmax(np.asarray(u_logits, dtype=np.float64), axis=1)
    dummy_ps = np.full_like(src_clean_scores, 1.0 / float(src_clean_scores.shape[1]), dtype=np.float64)
    raw = estimate_cdf(u_scores, p_u, ref, dummy_ps, False)

    sfcp_u = pool['tgt_sfcp_ind'][u_pos]
    sfcp_s = u_scores[np.arange(n_u), sfcp_u]

    temp_a = float(pc_info['temperature']) if pc_info.get('available') else 1.0
    p_u_pc = posterior(u_logits, temp_a)
    est_pc = estimate_cdf(u_scores, p_u_pc, ref, pool['src_p_clean'], False)

    ess_wcp = float(w_cp.sum() ** 2 / max(float(np.square(w_cp).sum()), 1e-18))

    records: list[dict] = []
    masks: list[np.ndarray] = []

    for nom in covs:
        # 1) source_lac
        thr = conformal_quantile(src_actual, 1.0 - nom)
        rec = dict(scorer=track, head='baseline', method='source_lac', score_space='marginal',
                   nominal=nom, **extra_meta, **threshold_record(thr), diagnostics={})
        records.append(rec)
        masks.append(t_scores <= decode_threshold(rec))

        # 2) source_aps
        thr = conformal_quantile(src_aps_actual, 1.0 - nom)
        rec = dict(scorer=track, head='baseline', method='source_aps', score_space='aps',
                   nominal=nom, **extra_meta, **threshold_record(thr), diagnostics={})
        records.append(rec)
        masks.append(t_aps <= decode_threshold(rec))

        # 3) raw_soft
        thr = threshold_from_cdf(raw, nom, n_u)
        rec = dict(scorer=track, head='baseline', method='raw_soft', score_space='marginal',
                   nominal=nom, **extra_meta, **threshold_record(thr), diagnostics={})
        records.append(rec)
        masks.append(t_scores <= decode_threshold(rec))

        # 4) wcp (per-test-point weighted threshold)
        wcp_thrs = weighted_source_thresholds(src_actual, w_cp, w_t, nom)
        finite = np.isfinite(wcp_thrs)
        rec = dict(
            scorer=track, head='baseline', method='wcp', score_space='marginal',
            nominal=nom, **extra_meta,
            threshold=float(np.mean(wcp_thrs)) if np.all(finite) else None,
            threshold_kind='per_sample_weighted',
            diagnostics=dict(ess_wcp=ess_wcp, infinite_threshold_rate=float(np.mean(~finite)),
                             domain_train_acc=float(wcp_diag.get('domain_train_acc', 0.0))),
        )
        records.append(rec)
        masks.append(t_scores <= wcp_thrs[:, None])

        # 5) ecp
        thr, e_diag = ecp_threshold(src_actual, u_logits, nom)
        rec = dict(scorer=track, head='baseline', method='ecp', score_space='marginal',
                   nominal=nom, **extra_meta, **threshold_record(thr), diagnostics=e_diag)
        records.append(rec)
        masks.append(t_scores <= decode_threshold(rec))

        # 6) qtc
        thr, q_diag = qtc_threshold(src_clean_logits, cp_y, u_logits, nom)
        rec = dict(scorer=track, head='baseline', method='qtc', score_space='marginal',
                   nominal=nom, **extra_meta, **threshold_record(thr), diagnostics=q_diag)
        records.append(rec)
        masks.append(t_scores <= decode_threshold(rec))

        # 7) pseudocal_soft
        thr = threshold_from_cdf(est_pc, nom, n_u)
        rec = dict(scorer=track, head='baseline', method='pseudocal_soft', score_space='marginal',
                   nominal=nom, **extra_meta, **threshold_record(thr),
                   diagnostics=dict(temperature=temp_a, available=bool(pc_info.get('available', False))))
        records.append(rec)
        masks.append(t_scores <= decode_threshold(rec))

        # 8) sfcp_independent
        thr = conformal_quantile(sfcp_s, 1.0 - nom)
        rec = dict(scorer=track, head='baseline', method='sfcp_independent', score_space='marginal',
                   nominal=nom, **extra_meta, **threshold_record(thr), diagnostics={})
        records.append(rec)
        masks.append(t_scores <= decode_threshold(rec))

    # 9-14) PhyCal-Full & PhyCal-AnalyticLite x {marginal, pivotal, snr_adaptive}
    phy_recs, phy_masks = compute_phycal_only(
        pool, u_pos, u_ids, t_tensors, sx_weights, sx_diags, cfg, extra_meta,
    )
    records.extend(phy_recs)
    masks.extend(list(phy_masks))
    return records, np.stack(masks, axis=0)


def compute_phycal_only(
    pool: dict,
    u_pos: np.ndarray,
    u_ids: np.ndarray,
    t_tensors: dict,
    sx_weights: dict[str, np.ndarray],
    sx_diags: dict[str, dict],
    cfg: dict,
    extra_meta: dict,
) -> tuple[list[dict], np.ndarray]:
    """Pure zero-target-label calibration boundary for PhyCal-Full & PhyCal-AnalyticLite."""
    track = pool['track']
    covs = [float(c) for c in cfg['coverages']]
    piv_seed = int(cfg['pivotal_seed'])
    u_scores = scores_from_logits(pool['tgt_logits'][u_pos])
    n_u = len(u_scores)
    t_scores = t_tensors['t_scores']

    records: list[dict] = []
    masks: list[np.ndarray] = []

    for h in ALL_HEADS:
        qu = rank_to_class(pool['cal_tgt_rp'][h][u_pos], u_scores)
        s_all = pool['src_all_s'][h]
        y_all = pool['src_all_y'][h]
        id_all = pool['src_all_id'][h]
        q_all = pool['src_all_q'][h]
        piv_src = pool['src_all_piv'][h]
        w_sx = np.asarray(sx_weights[h], dtype=np.float64)
        w_scaled = w_sx * float(len(s_all))
        diag = sx_diags[h]

        est_marg = estimate_cdf(u_scores, qu, SourceReference(id_all, s_all, y_all, w_scaled), q_all, True)
        piv_u = pivotal_scores(u_scores, qu, u_ids, piv_seed)
        est_piv = estimate_cdf(piv_u, qu, SourceReference(id_all, piv_src, y_all, w_scaled), q_all, True)

        for method, space, est, t_sc in (
            (f'{h}_simplex_pbdr_marginal', 'marginal', est_marg, t_scores),
            (f'{h}_simplex_pivotal', 'pivotal', est_piv, t_tensors['t_piv'][h]),
        ):
            for nom in covs:
                thr = threshold_from_cdf(est, nom, n_u)
                rec = dict(
                    scorer=track, head=h, method=method, score_space=space,
                    nominal=nom, **extra_meta, **threshold_record(thr),
                    diagnostics=dict(
                        delta_snr_sd=float(diag['delta_snr_sd']),
                        semigroup_projected_clean=bool(diag['semigroup_projected_clean']),
                        ess_base=float(diag['ess_base']),
                    ),
                )
                records.append(rec)
                masks.append(t_sc <= decode_threshold(rec))

        for c_idx, nom in enumerate(covs):
            u_snrs = snr_adaptive_scores(u_scores, pool['tgt_snr_q'][h][c_idx, u_pos])
            s_snrs = snr_adaptive_scores(s_all, pool['src_all_sq'][h][c_idx])
            est_snr = estimate_cdf(u_snrs, qu, SourceReference(id_all, s_snrs, y_all, w_scaled), q_all, True)
            thr = threshold_from_cdf(est_snr, nom, n_u)
            rec = dict(
                scorer=track, head=h, method=f'{h}_snr_adaptive', score_space='snr_adaptive',
                nominal=nom, **extra_meta, **threshold_record(thr),
                diagnostics=dict(
                    delta_snr_sd=float(diag['delta_snr_sd']),
                    semigroup_projected_clean=bool(diag['semigroup_projected_clean']),
                    ess_base=float(diag['ess_base']),
                ),
            )
            records.append(rec)
            masks.append(t_tensors['t_snrs'][h][c_idx] <= decode_threshold(rec))

    return records, np.stack(masks, axis=0)


def _verify_anchor_bitwise_vs_parents(
    dataset: str,
    classes: int,
    anchor_recs: list[dict],
    anchor_masks: np.ndarray,
    parent_ref: dict,
    t_scores: np.ndarray,
) -> tuple[int, int]:
    """Assert 0-bit discrepancy at N_U=1024 against sealed parent prediction masks.

    Allows strictly proven <=1e-6 float32-ULP boundary ties ONLY for source_lac on
    rml22/migou_mod (where sealed phycal_multialpha_v1 used float32-stored scores[0]
    while phycal_baselines_v1 and this suite use float64 scores_from_logits).
    """
    checked = 0
    ulp_tie_bits = 0
    if dataset == 'multipath_ota':
        pf = load_npz(Path(parent_ref['ota_path']), ('packed_sets',))
        p_recs = read_json(Path(parent_ref['ota_json']))['records']
        p_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
        lookup = {(r['method'], round(float(r['nominal']), 6)): idx for idx, r in enumerate(p_recs)}
        for rec, msk in zip(anchor_recs, anchor_masks):
            key = (rec['method'], round(float(rec['nominal']), 6))
            np.testing.assert_array_equal(msk, p_masks[lookup[key]])
            checked += 1
    else:
        sources = [
            ('ma', Path(parent_ref['ma_path']), Path(parent_ref['ma_json'])),
            ('lite', Path(parent_ref['lite_path']), Path(parent_ref['lite_json'])),
            ('base', Path(parent_ref['base_path']), Path(parent_ref['base_json'])),
        ]
        lookup = {}
        loaded_masks = {}
        for tag, npz_p, js_p in sources:
            pf = load_npz(npz_p, ('packed_sets',))
            loaded_masks[tag] = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            for idx, r in enumerate(read_json(js_p)['records']):
                key = (r['method'], round(float(r['nominal']), 6))
                if key not in lookup:
                    lookup[key] = (tag, idx, r)
        for rec, msk in zip(anchor_recs, anchor_masks):
            key = (rec['method'], round(float(rec['nominal']), 6))
            tag, idx, pr = lookup[key]
            ref_msk = loaded_masks[tag][idx]
            if not np.array_equal(msk, ref_msk):
                diff_mask = (msk != ref_msk)
                thr_new = rec.get('threshold')
                thr_old = pr.get('threshold')
                if (
                    rec['method'] == 'source_lac'
                    and thr_new is not None
                    and thr_old is not None
                    and abs(float(thr_new) - float(thr_old)) <= 1e-6
                ):
                    lo = min(float(thr_new), float(thr_old)) - 1e-12
                    hi = max(float(thr_new), float(thr_old)) + 1e-12
                    diff_scores = t_scores[diff_mask]
                    assert np.all((diff_scores >= lo) & (diff_scores <= hi)), 'Non-ULP mask discrepancy in source_lac'
                    ulp_tie_bits += int(diff_mask.sum())
                else:
                    np.testing.assert_array_equal(msk, ref_msk)
            checked += 1
    return checked, ulp_tie_bits


def _seal_track_worker(args: tuple) -> dict:
    """CPU worker sealing Studies A, B, and C for one (dataset, seed, source, target, track)."""
    dataset, seed, source, target, track, ctx_dir_str, split_dir_str, cfg, identity, parent_seals = args
    ctx_dir = Path(ctx_dir_str)
    tr_dir = ctx_dir / track
    seal_path = tr_dir / 'track_sealed.json'
    if seal_path.exists():
        rec = read_json(seal_path)
        if rec.get('identity') == identity and all(file_hash(tr_dir / p) == sha for p, sha in rec['hashes'].items()):
            return rec

    t0 = time.monotonic()
    pool, deps = load_sealed_track_pool(dataset, seed, source, target, track, cfg, parent_seals)
    classes = pool['classes']
    tgt_ids = pool['tgt_ids']
    batches = [int(b) for b in cfg['datasets'][dataset]['batches']]
    na_batches = [int(b) for b in cfg['datasets'][dataset]['na_batches']]
    nu_budgets = [int(x) for x in cfg['nu_budgets']]
    na_budgets = [int(x) for x in cfg['na_budgets']]
    sub_seed = int(cfg['subsample_seed'])

    files_to_hash: list[Path] = []
    bitwise_anchor_checks = 0
    ulp_tie_bits = 0
    working_points = 0

    # --- Study A: N_U sweep (sealed N_A = 1024) ---
    nu_dir = tr_dir / 'nu_sweep'
    nu_dir.mkdir(parents=True, exist_ok=True)
    perm_u_by_batch: dict[int, np.ndarray] = {}
    t_tensors_by_batch: dict[int, dict] = {}
    u_pos_full_by_batch: dict[int, np.ndarray] = {}
    u_ids_full_by_batch: dict[int, np.ndarray] = {}

    for b in batches:
        sb = pool['sealed_batches'][b]
        b_ids, u_loc, t_loc = sb['ids'], sb['u'], sb['t']
        u_ids_full = b_ids[u_loc]
        t_ids_full = b_ids[t_loc]
        u_pos_full = np.searchsorted(tgt_ids, u_ids_full)
        t_pos_full = np.searchsorted(tgt_ids, t_ids_full)
        np.testing.assert_array_equal(tgt_ids[u_pos_full], u_ids_full)
        np.testing.assert_array_equal(tgt_ids[t_pos_full], t_ids_full)

        # Unbiased deterministic permutation shared across tracks/sources for the same (dataset, target, batch).
        perm_u = np.random.default_rng(_stable_seed(sub_seed, 'u_perm', dataset, target, b)).permutation(len(u_loc))
        perm_u_by_batch[b] = perm_u
        u_pos_full_by_batch[b] = u_pos_full
        u_ids_full_by_batch[b] = u_ids_full

        t_tensors = _precompute_target_eval_tensors(pool, t_pos_full, t_ids_full, cfg)
        if b in na_batches:
            t_tensors_by_batch[b] = t_tensors

        b_recs: list[dict] = []
        b_masks: list[np.ndarray] = []
        for nu in nu_budgets:
            sel = perm_u[:nu]
            recs_nu, masks_nu = compute_full_unlabeled_suite(
                pool, u_pos_full[sel], u_ids_full[sel], t_tensors,
                pool['sx_weights'], pool['sx_diags'], cfg,
                extra_meta=dict(study='nu_sweep', mode='nu_only', n_a=1024, n_u=nu, batch=b),
            )
            if nu == 1024:
                chk_n, tie_n = _verify_anchor_bitwise_vs_parents(
                    dataset, classes, recs_nu, masks_nu, pool['parent_anchor_refs'][b], t_tensors['t_scores'],
                )
                bitwise_anchor_checks += chk_n
                ulp_tie_bits += tie_n
            b_recs.extend(recs_nu)
            b_masks.append(masks_nu)

        packed = np.packbits(np.concatenate(b_masks, axis=0), axis=2)
        dest = nu_dir / f'{b}.npz'
        atomic_npz(dest, packed_sets=packed, perm_u=perm_u.astype(np.int64))
        atomic_json(dest.with_suffix('.json'), dict(
            dataset=dataset, seed=seed, source=source, target=target, track=track, batch=b,
            records=b_recs, target_labels_used=False,
        ))
        files_to_hash.extend((dest, dest.with_suffix('.json')))
        working_points += len(b_recs)

    # --- Study B: N_A View-Simplex EM sweep (na_only & na_nu_joint) ---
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
    na_diag_path = tr_dir / 'na_simplex_diagnostics.json'
    atomic_json(na_diag_path, dict(
        dataset=dataset, seed=seed, source=source, target=target, track=track,
        vclf_seed=vclf_seed, perm_a_hash=array_hash(perm_a),
        diagnostics={h: {str(k): v for k, v in d.items()} for h, d in na_diags.items()},
        target_labels_used=False,
    ))
    files_to_hash.append(na_diag_path)

    na_dir = tr_dir / 'na_sweep'
    na_dir.mkdir(parents=True, exist_ok=True)
    na_settings: list[tuple[str, int, int]] = (
        [('na_only', na, 1024) for na in na_budgets]
        + [('na_nu_joint', na, na) for na in na_budgets if na < 1024]
    )
    for b in na_batches:
        perm_u = perm_u_by_batch[b]
        u_pos_full = u_pos_full_by_batch[b]
        u_ids_full = u_ids_full_by_batch[b]
        t_tensors = t_tensors_by_batch[b]
        b_recs = []
        b_masks = []
        for mode, na, nu in na_settings:
            sel = perm_u[:nu]
            sx_w_na = {h: na_weights[h][na] for h in ALL_HEADS}
            sx_d_na = {h: na_diags[h][na] for h in ALL_HEADS}
            recs_m, masks_m = compute_phycal_only(
                pool, u_pos_full[sel], u_ids_full[sel], t_tensors,
                sx_w_na, sx_d_na, cfg,
                extra_meta=dict(study='na_sweep', mode=mode, n_a=na, n_u=nu, batch=b),
            )
            b_recs.extend(recs_m)
            b_masks.append(masks_m)

        packed = np.packbits(np.concatenate(b_masks, axis=0), axis=2)
        dest = na_dir / f'{b}.npz'
        atomic_npz(dest, packed_sets=packed)
        atomic_json(dest.with_suffix('.json'), dict(
            dataset=dataset, seed=seed, source=source, target=target, track=track, batch=b,
            records=b_recs, target_labels_used=False,
        ))
        files_to_hash.extend((dest, dest.with_suffix('.json')))
        working_points += len(b_recs)

    # --- Study C: Non-Uniform Class Prior / Joint Channel + Label Shift ---
    ls_dir = tr_dir / 'label_shift'
    ls_dir.mkdir(parents=True, exist_ok=True)
    split_npz_path = Path(split_dir_str) / f'{dataset}_{target}.npz'
    split_json_path = Path(split_dir_str) / f'{dataset}_{target}.json'
    deps[str(split_npz_path)] = file_hash(split_npz_path)
    deps[str(split_json_path)] = file_hash(split_json_path)

    sp_data = load_npz(split_npz_path, ('u_ids', 't_ids'))
    regimes = list(cfg['label_shift_regimes'])
    n_rep = int(cfg['label_shift_repeats'])

    for r_idx, regime in enumerate(regimes):
        r_recs: list[dict] = []
        r_masks: list[np.ndarray] = []
        for rep in range(n_rep):
            u_ids = sp_data['u_ids'][r_idx, rep].astype(np.int64)
            t_ids = sp_data['t_ids'][r_idx, rep].astype(np.int64)
            u_pos = np.searchsorted(tgt_ids, u_ids)
            t_pos = np.searchsorted(tgt_ids, t_ids)
            np.testing.assert_array_equal(tgt_ids[u_pos], u_ids)
            np.testing.assert_array_equal(tgt_ids[t_pos], t_ids)

            t_tensors = _precompute_target_eval_tensors(pool, t_pos, t_ids, cfg)
            recs_r, masks_r = compute_full_unlabeled_suite(
                pool, u_pos, u_ids, t_tensors,
                pool['sx_weights'], pool['sx_diags'], cfg,
                extra_meta=dict(
                    study='label_shift', mode=regime, regime=regime, repeat=rep,
                    n_a=1024, n_u=len(u_ids), n_t=len(t_ids),
                ),
            )
            r_recs.extend(recs_r)
            r_masks.append(masks_r)

        packed = np.packbits(np.concatenate(r_masks, axis=0), axis=2)
        dest = ls_dir / f'{regime}.npz'
        atomic_npz(dest, packed_sets=packed)
        atomic_json(dest.with_suffix('.json'), dict(
            dataset=dataset, seed=seed, source=source, target=target, track=track,
            regime=regime, records=r_recs, target_labels_used=False,
        ))
        files_to_hash.extend((dest, dest.with_suffix('.json')))
        working_points += len(r_recs)

    hashes = {str(p.relative_to(tr_dir)): file_hash(p) for p in files_to_hash}
    seal_rec = dict(
        identity=identity,
        dataset=dataset,
        seed=seed,
        source=source,
        target=target,
        track=track,
        working_points=int(working_points),
        bitwise_anchor_checks=int(bitwise_anchor_checks),
        float32_ulp_tie_bits=int(ulp_tie_bits),
        seconds=round(time.monotonic() - t0, 3),
        target_labels_used=False,
        dependencies=deps,
        hashes=hashes,
    )
    atomic_json(seal_path, seal_rec)
    return seal_rec


def run(cfg_path: str, smoke: bool = False, predict_only: bool = False, workers_override: int | None = None) -> Path:
    cfg = configuration(cfg_path)
    if smoke:
        cfg = dict(cfg)
        cfg['artifact_root'] = 'artifacts/phycal_robustness_v1_smoke'
        cfg['training_seeds'] = [42]
        cfg['tracks'] = ['split_cdan', 'cspmnet_phy_cdan']
        cfg['datasets'] = dict(
            rml22=dict(
                cfg['datasets']['rml22'],
                domains=['low', 'high'],
                parent_batches=list(cfg['datasets']['rml22']['batches']),
                batches=[100],
                na_batches=[100],
            ),
            multipath_ota=dict(
                cfg['datasets']['multipath_ota'],
                domains=['los', 'multipath'],
                parent_batches=list(cfg['datasets']['multipath_ota']['batches']),
                batches=[100],
                na_batches=[100],
            ),
        )
        cfg['label_shift_repeats'] = 2

    root = Path(cfg['artifact_root'])
    root.mkdir(parents=True, exist_ok=True)

    lock_f = (root / '.lock').open('w')
    fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        identity = snapshot(root, cfg)
        log(f'phycal_robustness_v1 identity={identity[:12]} smoke={smoke}')

        split_hashes = prepare_label_shift_splits(cfg, root, datasets_filter=list(cfg['datasets'].keys()))
        log(f'Label-shift environment splits ready ({len(split_hashes)//2} domain pools, IDs only)')

        parent_seals = dict(
            v10=read_json(Path(cfg['v10_root']) / 'predictions_sealed.json')['hashes'],
            cspm=read_json(Path(cfg['cspm_root']) / 'predictions_sealed.json')['hashes'],
            multialpha=read_json(Path(cfg['multialpha_root']) / 'predictions_sealed.json')['hashes'],
            lite=read_json(Path(cfg['lite_root']) / 'predictions_sealed.json')['hashes'],
            baselines=read_json(Path(cfg['baselines_root']) / 'predictions_sealed.json')['hashes'],
            ota=read_json(Path(cfg['ota_root']) / 'predictions_sealed.json')['hashes'],
        )

        # Build task list (skip in-domain duplicates only in smoke to keep smoke ~15s)
        tasks = []
        for ds, seed, src, tgt, ctx_dir in robustness_contexts(root, cfg):
            if smoke and src == tgt:
                continue
            for track in cfg['tracks']:
                tasks.append((
                    ds, seed, src, tgt, track,
                    str(ctx_dir), str(root / 'label_shift_splits'),
                    cfg, identity, parent_seals,
                ))

        workers = int(workers_override or cfg.get('workers', 8))
        log(f'Launching {len(tasks)} track-context tasks on {workers} spawn CPU workers...')
        t_start = time.monotonic()
        seals: dict[str, str] = {}
        total_wp = 0
        total_bitwise = 0
        total_ulp_ties = 0

        mp_ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx, initializer=_worker_init) as ex:
            futs = [ex.submit(_seal_track_worker, task) for task in tasks]
            done = 0
            for fut in as_completed(futs):
                rec = fut.result()
                done += 1
                tr_seal = (
                    root / rec['dataset'] / f"seed_{rec['seed']}" / f"{rec['source']}_to_{rec['target']}"
                    / rec['track'] / 'track_sealed.json'
                )
                seals[str(tr_seal.relative_to(root))] = file_hash(tr_seal)
                total_wp += int(rec['working_points'])
                total_bitwise += int(rec['bitwise_anchor_checks'])
                total_ulp_ties += int(rec.get('float32_ulp_tie_bits', 0))
                if done % 12 == 0 or done == len(tasks):
                    log(
                        f'Progress {done}/{len(tasks)} | working_points={total_wp} | '
                        f'bitwise_anchor_checks={total_bitwise} (ulp_ties={total_ulp_ties}) | elapsed={time.monotonic()-t_start:.1f}s'
                    )

        atomic_json(root / 'predictions_sealed.json', dict(
            identity=identity,
            smoke=bool(smoke),
            target_labels_used=False,
            total_track_contexts=len(tasks),
            total_working_points=int(total_wp),
            total_bitwise_anchor_checks=int(total_bitwise),
            total_float32_ulp_tie_bits=int(total_ulp_ties),
            label_shift_split_hashes=split_hashes,
            seals=seals,
        ))
        atomic_json(root / 'state.json', dict(
            status='predictions_sealed',
            identity=identity,
            predictions_sealed_sha256=file_hash(root / 'predictions_sealed.json'),
            total_working_points=int(total_wp),
            total_bitwise_anchor_checks=int(total_bitwise),
            total_float32_ulp_tie_bits=int(total_ulp_ties),
        ))
        log(f'Global predictions sealed: {total_wp} working points, {total_bitwise} anchor checks (ulp_ties={total_ulp_ties})!')
        return root
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


def main() -> None:
    p = argparse.ArgumentParser(description='PhyCal-CP Deployment Robustness Stress Tests (phycal_robustness_v1)')
    p.add_argument('--config', default='configs/phycal_robustness.yaml')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--predict-only', action='store_true')
    p.add_argument('--workers', type=int, default=None)
    args = p.parse_args()
    run(args.config, smoke=args.smoke, predict_only=args.predict_only, workers_override=args.workers)


if __name__ == '__main__':
    main()
