"""Unified Calibration Baseline Suite (phycal_baselines_v1):
WCP (Tibshirani 2019), DR-Raw (feature density-ratio DR), OT-CP (Correia & Louizos 2025),
ECP (Kasa 2025), QTC (Yilmaz & Heckel 2022), PseudoCal (Hu 2024), Source-APS (Romano 2020),
and Source-RAPS (Angelopoulos 2021) across all 4 tracks x 24 contexts x 6 nominal levels.

Strictly read-only SHA-256-verified reuse of sealed parents; zero target labels used
prior to global prediction sealing.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .cspmnet_training import load_cspmnet, infer_cspmnet
from .noise_calibration import quality_signature, teacher_features
from .phycal_multi_coverage import CSPM_TRACKS, RESNET_TRACKS
from .scores import ScoreContext, ScoreParameters, conformal_quantile, sample_uniforms
from .shift_calibrators import ecp_threshold, fit_ot_cdf, qtc_threshold, quantile_with_atom
from .confidence_teachers import contexts
from .physical_probe_calibration import _infer_fast, _load_split_adapter, _split_adapter_forward
from .source_training import state_hash
from .uda_initial import load_model, weighted_source_thresholds
from .uda_shift_baselines import decode_threshold, threshold_record
from .uda_cdan_sfcp import load_npz, parent_evidence, take
from .unlabeled_calibration import mass_sets
from .unlabeled_cdf import (
    SourceReference,
    estimate_cdf,
    fit_pseudocal_temperature,
    mix_pairs,
    posterior,
    scores_from_logits,
    threshold_from_cdf,
)
from .utils import atomic_json, atomic_npz, digest, environment, file_hash, load_config, log, read_json

UNLABELED_BASELINE_METHODS: tuple[str, ...] = (
    'wcp',
    'dr_raw',
    'ot_cp',
    'ecp',
    'qtc',
    'pseudocal_soft',
    'pseudocal_topp',
    'source_aps',
    'source_raps',
)


def configuration(path: str = 'configs/phycal_baselines.yaml') -> dict:
    return load_config(path)


def _worker_init() -> None:
    threadpool_limits(limits=1)


def _ot_worker(src_actual: np.ndarray, u_scores: np.ndarray, ot_cfg: dict, seed: int) -> tuple[np.ndarray, dict]:
    return fit_ot_cdf(src_actual, u_scores, ot_cfg, seed)


def fit_wcp_density_ratio(
    h_fit_src: np.ndarray,
    h_target_a: np.ndarray,
    h_query: np.ndarray,
    c_reg: float = 0.5,
    min_w: float = 1e-3,
    max_w: float = 100.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Fit balanced logistic density-ratio classifier strictly on disjoint source train vs target A."""
    hf = np.asarray(h_fit_src, dtype=np.float64)
    ha = np.asarray(h_target_a, dtype=np.float64)
    hq = np.asarray(h_query, dtype=np.float64)
    if hf.ndim != 2 or ha.ndim != 2 or hq.ndim != 2 or hf.shape[1] != ha.shape[1] or hf.shape[1] != hq.shape[1]:
        raise ValueError('Aligned 2D embedding matrices required for WCP density ratio')
    if not np.isfinite(hf).all() or not np.isfinite(ha).all() or not np.isfinite(hq).all():
        raise ValueError('Finite embeddings required for WCP density ratio')

    x = np.concatenate((hf, ha), axis=0)
    y = np.concatenate((np.zeros(len(hf), dtype=np.int64), np.ones(len(ha), dtype=np.int64)))
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(
        C=float(c_reg),
        solver='liblinear',
        max_iter=1000,
        class_weight='balanced',
        random_state=int(seed),
    )
    clf.fit(scaler.transform(x), y)
    if int(clf.n_iter_.max()) >= 1000:
        raise RuntimeError('WCP domain classifier did not converge')
    prob = clf.predict_proba(scaler.transform(hq))[:, 1]
    weights = np.clip(prob / np.maximum(1.0 - prob, 1e-12), float(min_w), float(max_w))
    diag = dict(
        domain_iterations=int(clf.n_iter_.max()),
        domain_train_acc=float(clf.score(scaler.transform(x), y)),
        min_weight=float(min_w),
        max_weight=float(max_w),
    )
    return weights.astype(np.float64), diag


def aps_raps_scores(logits: np.ndarray, ids: np.ndarray, seed: int, method: str, raps_k: int = 2, raps_reg: float = 0.05) -> np.ndarray:
    """Deterministic canonical-ID-keyed APS or RAPS nonconformity scores."""
    p = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    u = sample_uniforms(np.asarray(ids, dtype=np.int64), int(seed))
    ctx = ScoreContext(p, u)
    if method == 'aps':
        return ctx.base(ScoreParameters('aps'))
    if method == 'raps':
        return ctx.base(ScoreParameters('raps', regularization=float(raps_reg), k=int(raps_k)))
    raise ValueError(f'Unknown adaptive score method: {method}')


def compute_batch_baselines(
    track: str,
    src_logits: np.ndarray,
    src_labels: np.ndarray,
    src_ids: np.ndarray,
    w_src: np.ndarray,
    u_logits: np.ndarray,
    t_logits: np.ndarray,
    t_ids: np.ndarray,
    w_t: np.ndarray,
    ot_weights: np.ndarray,
    ot_diag: dict,
    pseudocal_info: dict,
    wcp_diag: dict,
    coverages: list[float],
    aps_seed: int,
    raps_k: int,
    raps_reg: float,
) -> tuple[list[dict], np.ndarray]:
    """Pure calibration & prediction boundary for all unlabeled baselines (zero target labels)."""
    src_scores = scores_from_logits(src_logits)
    u_scores = scores_from_logits(u_logits)
    t_scores = scores_from_logits(t_logits)
    src_y = np.asarray(src_labels, dtype=np.int64)
    src_actual = src_scores[np.arange(len(src_y)), src_y]
    n_u = len(u_scores)

    # Hájek self-normalized feature density-ratio DR-Raw CDF.
    w_src_f = np.asarray(w_src, dtype=np.float64)
    w_t_f = np.asarray(w_t, dtype=np.float64)
    w_src_hajek = w_src_f * (float(len(w_src_f)) / max(float(w_src_f.sum()), 1e-18))
    ess_wcp = float(w_src_f.sum() ** 2 / max(float(np.square(w_src_f).sum()), 1e-18))
    wcp_meta = dict(
        **wcp_diag,
        ess_wcp=ess_wcp,
        clipped_max_fraction=float((w_src_f >= wcp_diag['max_weight'] - 1e-12).mean()),
    )
    dr_ref = SourceReference(src_ids, src_scores, src_y, w_src_hajek)
    p_src = posterior(src_logits)
    p_u = posterior(u_logits)
    est_dr = estimate_cdf(u_scores, p_u, dr_ref, p_src, True)

    # PseudoCal (Hu et al., ICML 2024): Soft-CDF on fixed -log p and direct cumulative calibrated-probability sets.
    temp_a = float(pseudocal_info['temperature']) if pseudocal_info.get('available') else 1.0
    p_u_pc = posterior(u_logits, temp_a)
    p_t_pc = posterior(t_logits, temp_a)
    dummy_ref = SourceReference(src_ids, src_scores, src_y, np.ones(len(src_ids)))
    est_pc_soft = estimate_cdf(u_scores, p_u_pc, dummy_ref, p_src, False)

    # Source-calibrated APS & RAPS (Romano et al., 2020; Angelopoulos et al., 2021).
    src_aps = aps_raps_scores(src_logits, src_ids, aps_seed, 'aps')
    t_aps = aps_raps_scores(t_logits, t_ids, aps_seed, 'aps')
    src_aps_actual = src_aps[np.arange(len(src_y)), src_y]

    src_raps = aps_raps_scores(src_logits, src_ids, aps_seed, 'raps', raps_k=raps_k, raps_reg=raps_reg)
    t_raps = aps_raps_scores(t_logits, t_ids, aps_seed, 'raps', raps_k=raps_k, raps_reg=raps_reg)
    src_raps_actual = src_raps[np.arange(len(src_y)), src_y]

    records: list[dict] = []
    masks: list[np.ndarray] = []

    for nom in [float(c) for c in coverages]:
        # 1) WCP (Tibshirani et al., NeurIPS 2019) — per-test-point threshold!
        wcp_thrs = weighted_source_thresholds(src_actual, w_src_f, w_t_f, nom)
        finite = np.isfinite(wcp_thrs)
        wcp_mask = t_scores <= wcp_thrs[:, None]
        records.append(dict(
            scorer=track, head='baseline', method='wcp', score_space='marginal',
            nominal=nom, budget=0,
            threshold=float(np.mean(wcp_thrs)) if np.all(finite) else None,
            threshold_kind='per_sample_weighted',
            diagnostics=dict(
                **wcp_meta,
                infinite_threshold_count=int(np.sum(~finite)),
                infinite_threshold_rate=float(np.mean(~finite)),
            ),
        ))
        masks.append(wcp_mask)

        # 2) DR-Raw (feature density-ratio doubly robust CDF)
        thr_dr = threshold_from_cdf(est_dr, nom, n_u)
        records.append(dict(
            scorer=track, head='baseline', method='dr_raw', score_space='marginal',
            nominal=nom, budget=0, **threshold_record(thr_dr),
            diagnostics={**est_dr['diagnostics'], 'ess_wcp': ess_wcp},
        ))
        masks.append(t_scores <= thr_dr)

        # 3) OT-CP (Correia & Louizos, NeurIPS 2025)
        thr_ot = quantile_with_atom(src_actual, ot_weights, nom, test_weight=1.0)
        records.append(dict(
            scorer=track, head='baseline', method='ot_cp', score_space='marginal',
            nominal=nom, budget=0, **threshold_record(thr_ot),
            diagnostics=dict(
                ot_ess=float(ot_diag.get('source_effective_size', float(np.sum(ot_weights) ** 2 / max(float(np.square(ot_weights).sum()), 1e-18)))),
                converged=bool(ot_diag.get('converged', True)),
            ),
        ))
        masks.append(t_scores <= thr_ot)

        # 4) ECP (Kasa et al., UAI 2025)
        thr_ecp, ecp_diag = ecp_threshold(src_actual, u_logits, nom)
        records.append(dict(
            scorer=track, head='baseline', method='ecp', score_space='marginal',
            nominal=nom, budget=0, **threshold_record(thr_ecp),
            diagnostics=ecp_diag,
        ))
        masks.append(t_scores <= thr_ecp)

        # 5) QTC (Yilmaz & Heckel, 2022)
        thr_qtc, qtc_diag = qtc_threshold(src_logits, src_y, u_logits, nom)
        records.append(dict(
            scorer=track, head='baseline', method='qtc', score_space='marginal',
            nominal=nom, budget=0, **threshold_record(thr_qtc),
            diagnostics=qtc_diag,
        ))
        masks.append(t_scores <= thr_qtc)

        # 6) PseudoCal + Soft-CDF (Hu et al., ICML 2024)
        thr_pc = threshold_from_cdf(est_pc_soft, nom, n_u)
        records.append(dict(
            scorer=track, head='baseline', method='pseudocal_soft', score_space='marginal',
            nominal=nom, budget=0, **threshold_record(thr_pc),
            diagnostics=dict(temperature=temp_a, available=bool(pseudocal_info.get('available', False))),
        ))
        masks.append(t_scores <= thr_pc)

        # 7) PseudoCal + direct top-p cumulative calibrated probability mass sets
        records.append(dict(
            scorer=track, head='baseline', method='pseudocal_topp', score_space='calibrated_mass',
            nominal=nom, budget=0, threshold=None, threshold_kind='direct_mass',
            diagnostics=dict(temperature=temp_a, available=bool(pseudocal_info.get('available', False))),
        ))
        masks.append(mass_sets(p_t_pc, nom))

        # 8) Source-APS (Romano et al., NeurIPS 2020)
        thr_aps = conformal_quantile(src_aps_actual, 1.0 - nom)
        records.append(dict(
            scorer=track, head='baseline', method='source_aps', score_space='aps',
            nominal=nom, budget=0, **threshold_record(thr_aps),
            diagnostics={},
        ))
        masks.append(t_aps <= thr_aps)

        # 9) Source-RAPS (Angelopoulos et al., ICLR 2021)
        thr_raps = conformal_quantile(src_raps_actual, 1.0 - nom)
        records.append(dict(
            scorer=track, head='baseline', method='source_raps', score_space='raps',
            nominal=nom, budget=0, **threshold_record(thr_raps),
            diagnostics=dict(k=int(raps_k), reg=float(raps_reg)),
        ))
        masks.append(t_raps <= thr_raps)

    return records, np.stack(masks, axis=0)


def snapshot(root: Path, cfg: dict) -> str:
    ma_root = Path(cfg['multialpha_root'])
    v11_root = Path(cfg['v11_root'])
    v10_root = Path(cfg['v10_root'])
    v4_root = Path(cfg['v4_root'])
    v3_root = Path(cfg['v3_root'])
    v2_root = Path(cfg['v2_root'])
    cspm_root = Path(cfg['cspm_root'])

    for p_root, name in (
        (ma_root, 'phycal_multialpha_v1'),
        (v11_root, 'v11'),
        (v10_root, 'v10'),
        (v4_root, 'v4'),
        (v3_root, 'v3'),
        (v2_root, 'v2'),
        (cspm_root, 'cspmnet_phycal_v1'),
    ):
        assert read_json(p_root / 'state.json')['status'] == 'complete', f'Parent {name} incomplete'

    ma_proto = read_json(ma_root / 'protocol.json')
    for path, sha in ma_proto['implementation'].items():
        assert file_hash(Path(path)) == sha, f'Sealed multialpha implementation changed: {path}'

    tracked = [
        'cpamc/shift_calibrators.py',
        'cpamc/unlabeled_cdf.py',
        'cpamc/scores.py',
        'cpamc/uda_initial.py',
        'cpamc/unlabeled_calibration.py',
        'cpamc/phycal_baselines.py',
        'scripts/evaluate_phycal_baselines.py',
        'tests/test_phycal_baselines_v1.py',
        'configs/phycal_baselines.yaml',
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
            multialpha_protocol_sha256=file_hash(ma_root / 'protocol.json'),
            v3_protocol_sha256=file_hash(v3_root / 'protocol.json'),
            v2_protocol_sha256=file_hash(v2_root / 'protocol.json'),
            environment=environment(),
            target_labels_used=False,
            methods=list(UNLABELED_BASELINE_METHODS),
            coverages=[float(c) for c in cfg['coverages']],
            tracks=list(cfg['tracks']),
        ))
    return identity


def _extract_track_nuisances(
    track: str,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    cp_ids: np.ndarray,
    query_ids: np.ndarray,
    a_ids: np.ndarray,
    a_logits: np.ndarray,
    iq_mmap: np.ndarray,
    cfg: dict,
    dependencies: dict,
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Compute read-only WCP weights (on cp_ids & query_ids) and PseudoCal target temperature T_A.

    Strictly uses disjoint source train (iw_fit_ids) + unlabeled target A ONLY (zero U/T labels).
    """
    v2_orig_dir = Path(cfg['v2_root']) / f'seed_{seed}' / dataset / source / 'original' / target
    v2_ev_meta = read_json(v2_orig_dir / 'evidence.json')
    iw_fit_ids = np.asarray(v2_ev_meta['iw_fit_ids'], dtype=np.int64)
    assert not np.intersect1d(iw_fit_ids, cp_ids).size, 'WCP fit IDs must be disjoint from source Cp'
    assert not np.intersect1d(iw_fit_ids, query_ids).size, 'WCP fit IDs must be disjoint from target queries'

    device = cfg['device']
    inf_b = int(cfg['inference_batch'])
    classes = a_logits.shape[1]
    di = ('rml22', 'migou_mod').index(dataset)
    mix_seed = int(cfg['mix_seed']) + di * 1000 + (0 if target == 'low' else 100)
    left, right, pseudo = mix_pairs(a_ids, a_logits, mix_seed)
    a_iq = np.asarray(iq_mmap[a_ids], dtype=np.float32)
    if len(left):
        mixed_iq = np.float32(cfg['mix_ratio']) * a_iq[left] + np.float32(1.0 - float(cfg['mix_ratio'])) * a_iq[right]
    else:
        mixed_iq = np.empty((0, 2, a_iq.shape[-1]), dtype=np.float32)

    if track == 'original':
        orig_ev, orig_meta = parent_evidence(v2_orig_dir)
        dependencies[orig_meta['path']] = orig_meta['sha256']
        h_fit = take(orig_ev, iw_fit_ids, 'embedding')
        h_cp = take(orig_ev, cp_ids, 'embedding')
        h_a = take(orig_ev, a_ids, 'embedding')
        h_q = take(orig_ev, query_ids, 'embedding')

        # Reuse exact verified PseudoCal temperature from sealed uda_v2 nuisance.json!
        v2_nuis_path = v2_orig_dir / 'nuisance.json'
        dependencies[str(v2_nuis_path)] = file_hash(v2_nuis_path)
        pc_info = read_json(v2_nuis_path)['pseudocal']

    elif track == 'split_cdan':
        v4_base = Path(cfg['v4_root']) / f'seed_{seed}' / dataset / source
        cdan_ev_path = v4_base / 'cdan' / target / 'evidence.npz'
        cdan_ev_meta = read_json(cdan_ev_path.with_suffix('.json'))
        assert file_hash(cdan_ev_path) == cdan_ev_meta['evidence_sha256']
        dependencies[str(cdan_ev_path)] = cdan_ev_meta['evidence_sha256']
        cdan_ev = load_npz(cdan_ev_path, ('ids', 'embedding'))
        h_fit = take(cdan_ev, iw_fit_ids, 'embedding')
        h_cp = take(cdan_ev, cp_ids, 'embedding')
        h_a = take(cdan_ev, a_ids, 'embedding')
        h_q = take(cdan_ev, query_ids, 'embedding')

        # Inference-stage I/Q Mixup through frozen sealed split_cdan pipeline (zero weight updates).
        if len(mixed_iq):
            teacher_ckpt = v4_base / 'teacher' / 'best.pt'
            cdan_ckpt = v4_base / 'cdan' / target / 'best.pt'
            v6_dir = Path(cfg['v6_root']) / f'seed_{seed}' / dataset / source / target
            split_ckpt = v6_dir / 'heads' / 'split_cdan' / 'best.pt'
            bank_path = v4_base / 'pseudo' / target / 'bank.npz'
            assert file_hash(teacher_ckpt) == read_json(v4_base / 'teacher' / 'training.json')['best_sha256']
            assert file_hash(cdan_ckpt) == read_json(v4_base / 'cdan' / target / 'training.json')['best_sha256']
            assert file_hash(split_ckpt) == read_json(v6_dir / 'sealed.json')['head_checkpoints']['split_cdan']['sha256']
            assert file_hash(bank_path) == read_json(bank_path.with_suffix('.json'))['sha256']
            dependencies[str(split_ckpt)] = file_hash(split_ckpt)
            ind_centers = load_npz(bank_path, ('independent_centers',))['independent_centers']

            t_model = load_model(teacher_ckpt, classes, cfg)
            c_model = load_model(cdan_ckpt, classes, cfg)
            s_model, s_mean, s_scale = _load_split_adapter(split_ckpt, device)
            hb = (state_hash(t_model), state_hash(c_model), state_hash(s_model))
            tz, th = _infer_fast(t_model, mixed_iq, device, inf_b)
            cz, _ = _infer_fast(c_model, mixed_iq, device, inf_b)
            qual = quality_signature(mixed_iq)
            raw48 = teacher_features(th, tz, cz, ind_centers, qual)
            mz = _split_adapter_forward(s_model, s_mean, s_scale, raw48, device)
            assert hb == (state_hash(t_model), state_hash(c_model), state_hash(s_model))
            del t_model, c_model, s_model
            if str(device).startswith('cuda'):
                torch.cuda.empty_cache()
        else:
            mz = np.empty((0, classes), dtype=np.float32)
        pc_info = fit_pseudocal_temperature(mz, pseudo, cfg)

    elif track in CSPM_TRACKS:
        cspm_ctx = Path(cfg['cspm_root']) / f'seed_{seed}' / dataset / source / target
        cspm_seal = read_json(cspm_ctx / 'sealed.json')
        if track == 'cspmnet_phy_cdan':
            ckpt = Path(cfg['cspm_root']) / f'seed_{seed}' / dataset / source / target / 'cspmnet_phy_cdan_model' / 'best.pt'
        else:
            ckpt = Path(cfg['cspm_root']) / f'seed_{seed}' / dataset / source / 'cspmnet_source_model' / 'best.pt'
        resolved_key = str(ckpt.resolve())
        expected_sha = cspm_seal['dependencies'].get(resolved_key) or cspm_seal['dependencies'].get(str(ckpt))
        assert expected_sha is not None and file_hash(ckpt) == expected_sha, f'CSPMNet checkpoint hash mismatch: {ckpt}'
        dependencies[str(ckpt)] = expected_sha

        model = load_cspmnet(ckpt, classes, device)
        hb = state_hash(model)
        # Extract 64-d penultimate features for WCP strictly read-only.
        all_need = np.unique(np.concatenate((iw_fit_ids, cp_ids, query_ids)))
        _, all_h = infer_cspmnet(model, np.asarray(iq_mmap[all_need], dtype=np.float32), device, inf_b)
        def _take_h(ids_sub: np.ndarray) -> np.ndarray:
            pos = np.searchsorted(all_need, ids_sub)
            np.testing.assert_array_equal(all_need[pos], ids_sub)
            return all_h[pos]
        h_fit = _take_h(iw_fit_ids)
        h_cp = _take_h(cp_ids)
        h_a = _take_h(a_ids)
        h_q = _take_h(query_ids)

        if len(mixed_iq):
            mz, _ = infer_cspmnet(model, mixed_iq, device, inf_b)
        else:
            mz = np.empty((0, classes), dtype=np.float32)
        assert hb == state_hash(model)
        del model
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
        pc_info = fit_pseudocal_temperature(mz, pseudo, cfg)
    else:
        raise ValueError(f'Unknown track: {track}')

    all_w, wcp_diag = fit_wcp_density_ratio(
        h_fit, h_a, np.concatenate((h_cp, h_q), axis=0),
        c_reg=float(cfg['iw_regularization']),
        min_w=float(cfg['iw_min_weight']),
        max_w=float(cfg['iw_max_weight']),
        seed=int(cfg['iw_seed']),
    )
    w_cp = all_w[:len(cp_ids)]
    w_q = all_w[len(cp_ids):]
    return w_cp, w_q, wcp_diag, pc_info


def seal_context(
    directory: Path,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    iq_mmap: np.ndarray,
    cfg: dict,
    identity: str,
    ma_seals: dict,
    v10_seals: dict,
    cspm_seals: dict,
    v3_seals: dict,
    ot_pool: ProcessPoolExecutor,
) -> None:
    if (directory / 'sealed.json').exists():
        seal = read_json(directory / 'sealed.json')
        assert seal['identity'] == identity
        for name, sha in seal['hashes'].items():
            assert file_hash(directory / name) == sha
        return

    rel = Path(f'seed_{seed}') / dataset / source / target
    ma_root = Path(cfg['multialpha_root'])
    v10_root = Path(cfg['v10_root'])
    cspm_root = Path(cfg['cspm_root'])
    v3_root = Path(cfg['v3_root'])
    tracks = tuple(cfg['tracks'])
    cov_list = [float(c) for c in cfg['coverages']]
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])

    # Verify multialpha parent context seal.
    ma_seal_path = ma_root / rel / 'sealed.json'
    assert file_hash(ma_seal_path) == ma_seals[str(rel / 'sealed.json')]
    ma_local = read_json(ma_seal_path)
    dependencies = {str(ma_seal_path): ma_seals[str(rel / 'sealed.json')]}

    # Verify v10 & cspmnet target/source bundles (for A IDs and clean logits).
    v10_seal_path = v10_root / rel / 'sealed.json'
    assert file_hash(v10_seal_path) == v10_seals[str(rel / 'sealed.json')]
    v10_local = read_json(v10_seal_path)
    dependencies[str(v10_seal_path)] = v10_seals[str(rel / 'sealed.json')]
    v10_tgt_p = v10_root / rel / 'target_bundles.npz'
    assert file_hash(v10_tgt_p) == v10_local['hashes']['target_bundles.npz']
    v10_tgt = load_npz(v10_tgt_p, ('ids', 'a_ids', 'a_indices', 'split_cdan_logits', 'original_logits'))

    cspm_seal_path = cspm_root / rel / 'sealed.json'
    assert file_hash(cspm_seal_path) == cspm_seals[str(rel / 'sealed.json')]
    cspm_local = read_json(cspm_seal_path)
    dependencies[str(cspm_seal_path)] = cspm_seals[str(rel / 'sealed.json')]
    cspm_tgt_p = cspm_root / rel / 'target_bundles.npz'
    assert file_hash(cspm_tgt_p) == cspm_local['hashes']['target_bundles.npz']
    cspm_tgt = load_npz(cspm_tgt_p, ('ids', 'a_ids', 'a_indices', 'cspmnet_phy_cdan_logits', 'cspmnet_source_logits'))

    v3_orig_dir = v3_root / f'seed_{seed}' / dataset / source / 'original' / target
    v3_seal_path = v3_orig_dir / 'sealed.json'
    assert file_hash(v3_seal_path) == v3_seals[str(v3_seal_path.relative_to(v3_root))]
    v3_local = read_json(v3_seal_path)
    dependencies[str(v3_seal_path)] = v3_seals[str(v3_seal_path.relative_to(v3_root))]

    files_to_hash: list[Path] = []
    qtc_bitwise_checks = 0
    ot_v3_reused_checks = 0

    for track in tracks:
        ma_sc_dir = ma_root / rel / track
        cal_rel = f'{track}/source_calibration.npz'
        assert file_hash(ma_sc_dir / 'source_calibration.npz') == ma_local['hashes'][cal_rel]
        p_cal = load_npz(ma_sc_dir / 'source_calibration.npz', ('ids', 'labels', 'clean_logits'))
        cp_ids = p_cal['ids']
        cp_y = p_cal['labels'].astype(np.int64)
        src_clean_logits = p_cal['clean_logits'].astype(np.float64)
        src_scores = scores_from_logits(src_clean_logits)
        src_actual = src_scores[np.arange(len(cp_y)), cp_y]
        classes = src_clean_logits.shape[1]

        tgt_bundle = cspm_tgt if track in CSPM_TRACKS else v10_tgt
        query_ids = tgt_bundle['ids']
        a_ids = tgt_bundle['a_ids']
        ai = tgt_bundle['a_indices']
        a_logits = tgt_bundle[f'{track}_logits'][ai]

        w_cp, w_q, wcp_diag, pc_info = _extract_track_nuisances(
            track, dataset, seed, source, target,
            cp_ids, query_ids, a_ids, a_logits, iq_mmap, cfg, dependencies,
        )

        tr_dir = directory / track
        tr_dir.mkdir(parents=True, exist_ok=True)
        nuis_npz = tr_dir / 'nuisance.npz'
        nuis_json = tr_dir / 'nuisance.json'
        atomic_npz(
            nuis_npz,
            cp_ids=cp_ids,
            cp_labels=cp_y,
            src_clean_logits=src_clean_logits.astype(np.float32),
            query_ids=query_ids,
            w_cp=w_cp,
            w_query=w_q,
        )
        atomic_json(nuis_json, dict(
            scorer=track,
            wcp_diag=wcp_diag,
            ess_wcp=float(w_cp.sum() ** 2 / max(float(np.square(w_cp).sum()), 1e-18)),
            pseudocal=pc_info,
            target_labels_used=False,
        ))
        files_to_hash.extend((nuis_npz, nuis_json))

        # Load all 10 batches and schedule OT-CP in parallel where not reused from v3.
        batch_data = {}
        ot_futures = {}
        for batch in cfg['seeds']:
            mp = ma_sc_dir / 'predictions' / f'{batch}.npz'
            assert file_hash(mp) == ma_local['hashes'][f'{track}/predictions/{batch}.npz']
            pf = load_npz(mp, ('ids', 'u', 't', 'logits', 'packed_sets'))
            ma_recs = read_json(mp.with_suffix('.json'))['records']
            ma_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
            pos = np.searchsorted(query_ids, ids)
            np.testing.assert_array_equal(query_ids[pos], ids)
            batch_data[batch] = (ids, u, t, z, pos, ma_recs, ma_masks)

            if track == 'original':
                v3_p = v3_orig_dir / 'predictions' / f'{batch}.npz'
                assert file_hash(v3_p) == v3_local['hashes'][f'predictions/{batch}.npz']
                v3_f = load_npz(v3_p, ('ids', 'u', 't', 'source_ids', 'ot_weights'))
                np.testing.assert_array_equal(v3_f['ids'], ids)
                np.testing.assert_array_equal(v3_f['u'], u)
                np.testing.assert_array_equal(v3_f['t'], t)
                np.testing.assert_array_equal(v3_f['source_ids'], cp_ids)
                v3_info = read_json(v3_p.with_suffix('.json'))
                ot_futures[batch] = ('reused', v3_f['ot_weights'].astype(np.float64), v3_info['ot_diagnostics'])
                ot_v3_reused_checks += 1
            else:
                u_scores = scores_from_logits(z[u])
                fit_seed = int(cfg['ot']['seed']) + int(batch)
                ot_futures[batch] = ('future', ot_pool.submit(_ot_worker, src_actual, u_scores, cfg['ot'], fit_seed))

        for batch in cfg['seeds']:
            ids, u, t, z, pos, ma_recs, ma_masks = batch_data[batch]
            entry = ot_futures[batch]
            if entry[0] == 'reused':
                ot_w, ot_diag = entry[1], entry[2]
            else:
                ot_w, ot_diag = entry[1].result()

            records, masks = compute_batch_baselines(
                track, src_clean_logits, cp_y, cp_ids, w_cp,
                z[u], z[t], ids[t], w_q[pos[t]],
                ot_w, ot_diag, pc_info, wcp_diag,
                cov_list, aps_seed, raps_k, raps_reg,
            )

            # Bitwise verification of QTC against sealed phycal_multialpha_v1 at every nominal level.
            for rec, msk in zip(records, masks):
                if rec['method'] == 'qtc':
                    j = next(
                        j for j, mr in enumerate(ma_recs)
                        if mr['method'] == 'qtc' and abs(float(mr['nominal']) - rec['nominal']) < 1e-9
                    )
                    np.testing.assert_array_equal(msk, ma_masks[j])
                    qtc_bitwise_checks += 1

            dest = tr_dir / 'predictions' / f'{batch}.npz'
            atomic_npz(
                dest,
                ids=ids,
                u=u,
                t=t,
                logits=z,
                ot_weights=ot_w,
                packed_sets=np.packbits(masks, axis=2),
            )
            atomic_json(dest.with_suffix('.json'), dict(
                records=records,
                ot_diagnostics=ot_diag,
                target_labels_used=False,
            ))
            files_to_hash.extend((dest, dest.with_suffix('.json')))

    atomic_json(directory / 'sealed.json', dict(
        identity=identity,
        hashes={str(p.relative_to(directory)): file_hash(p) for p in files_to_hash},
        dependencies=dependencies,
        qtc_bitwise_checks_passed=qtc_bitwise_checks,
        ot_v3_reused_batches=ot_v3_reused_checks,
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
            ma_seals = read_json(Path(cfg['multialpha_root']) / 'predictions_sealed.json')['hashes']
            v10_seals = read_json(Path(cfg['v10_root']) / 'predictions_sealed.json')['hashes']
            cspm_seals = read_json(Path(cfg['cspm_root']) / 'predictions_sealed.json')['hashes']
            v3_seals = read_json(Path(cfg['v3_root']) / 'predictions_sealed.json')['hashes']

            ctx_list = list(contexts(root, cfg))
            if smoke:
                ctx_list = [c for c in ctx_list if c[2] == 'high' and c[3] == 'low']

            iq_maps = {
                ds: np.load(Path(cfg['prepared_root']) / ds / 'iq.npy', mmap_mode='r')
                for ds in cfg['datasets']
            }
            seals = {}
            with ProcessPoolExecutor(max_workers=int(cfg['ot_workers']), initializer=_worker_init) as ot_pool:
                for ds, seed, source, target, directory in ctx_list:
                    directory.mkdir(parents=True, exist_ok=True)
                    atomic_json(root / 'state.json', dict(
                        status='sealing_baselines',
                        dataset=ds,
                        training_seed=seed,
                        source=source,
                        target=target,
                    ))
                    seal_context(
                        directory, ds, seed, source, target, iq_maps[ds], cfg, identity,
                        ma_seals, v10_seals, cspm_seals, v3_seals, ot_pool,
                    )
                    s_path = directory / 'sealed.json'
                    seals[str(s_path.relative_to(root))] = file_hash(s_path)
                    log(f'Baselines sealed: {ds} seed={seed} {source}->{target}')

            atomic_json(root / 'predictions_sealed.json', dict(
                identity=identity,
                hashes=seals,
                contexts=len(seals),
                tracks=list(cfg['tracks']),
                methods=list(UNLABELED_BASELINE_METHODS),
                coverages=[float(c) for c in cfg['coverages']],
                target_labels_used=False,
            ))
            atomic_json(root / 'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))

        if not predict_only:
            from scripts.evaluate_phycal_baselines import evaluate
            evaluate(root, cfg, smoke=smoke)
    return root


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/phycal_baselines.yaml')
    p.add_argument('--predict-only', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    cfg = configuration(args.config)
    with threadpool_limits(limits=int(cfg['threads'])):
        run(cfg, predict_only=args.predict_only, smoke=args.smoke)


if __name__ == '__main__':
    main()
