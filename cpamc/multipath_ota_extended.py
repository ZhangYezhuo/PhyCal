"""Zero-Retraining 10-Batch Parity Extension for Belousov & Ronkin (2026) Multipath OTA
(`phycal_multipath_ota_10b_v1`).

Extends Multipath OTA from 5 sealed batches (100..104) to all 10 pre-generated batches (100..109)
across ALL 7 calibration tracks (ResNet18-Adapt/Src, MCLDNN-Adapt/Src, CSPMNet-Adapt/Src/PhyAdapt)
and ALL 7 CSPMNet UDA comparison variants (including CDAN-m, DANN-m, MCC-m).

Strictly read-only SHA-256 verification of all sealed parent artifacts (`phycal_multipath_ota_v1`
and `phycal_backbones_v1`). Zero backbones, adapters, blind-spot denoisers, or 5-fold
PhyCalRankHeads are retrained. Zero target labels are accessed before global prediction sealing.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .backbone_registry import get_backbone_spec
from .blindspot_denoiser import blindspot_features, load_blindspot
from .cdan_sfcp import prototype_labels
from .cspmnet_training import infer_cspmnet
from .loading import RowStore
from .noise_calibration import quality_signature, teacher_features
from .phycal_backbones import DATASET_ORDER, NEW_TRACKS
from .phycal_baselines import fit_wcp_density_ratio
from .phycal_conformal import predict_fold_rank_probs
from .multipath_ota import _load_cspmnet_len, _load_resnet18_len, ota_contexts
from .phycal_track import (
    SIM2REAL_TRACKS as OTA_TRACKS,
    _cpu_worker_init,
    _ot_worker,
    compute_track_batch_predictions,
    fit_unified_snr_quantile_oof,
    nested_unified_rps_recalibrate,
    unified_head_spec,
)
from .rank_calibration import rank_features, rank_to_class
from .physical_probe_calibration import _infer_fast, _load_split_adapter, _split_adapter_forward, original_content_features
from .view_mixture_calibration import _load_folds
from .source_training import state_hash
from .uda_cdan_sfcp import load_npz
from .array_utils import array_hash
from .unlabeled_cdf import scores_from_logits
from .utils import atomic_json, atomic_npz, digest, environment, file_hash, fingerprint, load_config, log, read_json
from .wireless_probes import (
    CHANNEL_VIEWS,
    DEFAULT_PHASE_ANGLES,
    classifier_probes,
    subspace_physics_features,
)

ALL_7_TRACKS: tuple[str, ...] = OTA_TRACKS + NEW_TRACKS
DA_VARIANTS: tuple[str, ...] = ('cdan_m', 'dann_m', 'mcc_m')


def configuration(path: str = 'configs/multipath_ota_extended.yaml') -> dict:
    return load_config(path)


def snapshot(root: Path, cfg: dict) -> str:
    """Verify sealed parents strictly read-only and freeze protocol identity."""
    ota5_root = Path(cfg['ota_5b_root'])
    bb5_root = Path(cfg['backbones_5b_root'])
    assert read_json(ota5_root / 'state.json')['status'] == 'complete'
    assert read_json(bb5_root / 'state.json')['status'] == 'complete'

    prep_dir = Path(cfg['prepared_root']) / cfg['dataset']
    man = read_json(prep_dir / 'manifest.json')
    for fn, exp in man['files'].items():
        assert fingerprint(prep_dir / fn) == exp, f'Prepared file changed: {fn}'

    tracked = [
        'CSPMNet.py',
        'cpamc/models.py',
        'cpamc/mcldnn.py',
        'cpamc/backbone_registry.py',
        'cpamc/wireless_probes.py',
        'cpamc/blindspot_denoiser.py',
        'cpamc/phycal_conformal.py',
        'cpamc/view_mixture.py',
        'cpamc/phycal_baselines.py',
        'cpamc/phycal_track.py',
        'cpamc/multipath_ota.py',
        'cpamc/phycal_backbones.py',
        'cpamc/multipath_ota_extended.py',
        'scripts/evaluate_multipath_ota_extended.py',
        'configs/multipath_ota_extended.yaml',
    ]
    implementation = {p: file_hash(Path(p)) for p in tracked}
    parent_protocols = dict(
        phycal_multipath_ota_v1=file_hash(ota5_root / 'protocol.json'),
        phycal_backbones_v1=file_hash(bb5_root / 'protocol.json'),
        prepared_manifest=file_hash(prep_dir / 'manifest.json'),
    )
    identity = digest(dict(config=cfg, implementation=implementation, parent_protocols=parent_protocols))
    proto_file = root / 'protocol.json'
    if proto_file.exists():
        assert read_json(proto_file)['identity'] == identity, 'Changed protocol: use a new artifact_root'
    else:
        atomic_json(proto_file, dict(
            identity=identity,
            config=cfg,
            implementation=implementation,
            parent_protocols=parent_protocols,
            environment=environment(),
            target_labels_used=False,
            zero_retraining=True,
            tracks=list(ALL_7_TRACKS),
            heads=list(cfg['heads']),
            seeds=[int(b) for b in cfg['seeds']],
            coverages=[float(c) for c in cfg['coverages']],
        ))
    return identity


def prepare_10b_inputs(cfg: dict):
    """Load strictly verified roles, adaptation pool A, and all 10 batches (100..109)."""
    prep = Path(cfg['prepared_root']) / cfg['dataset']
    man = read_json(prep / 'manifest.json')
    roles, adaptation, batches, query = {}, {}, {}, {}
    all_ids = []
    for dom in cfg['domains']:
        r = load_npz(prep / 'roles' / f'{dom}.npz')
        for k, arr in r.items():
            assert array_hash(arr) == man['role_hashes'][dom][k]
        roles[dom] = r
        a_ids = load_npz(prep / 'adaptation' / f'{dom}.npz')['ids']
        assert array_hash(a_ids) == man['adaptation_hashes'][dom]
        adaptation[dom] = a_ids
        batches[dom] = {}
        for b in cfg['seeds']:
            batch = load_npz(prep / 'batches' / dom / f'{b}.npz', ('ids', 'u', 't'))
            assert array_hash(batch['ids']) == man['batch_hashes'][f'{dom}/{b}']['ids_sha256']
            assert array_hash(batch['u']) == man['batch_hashes'][f'{dom}/{b}']['u_sha256']
            assert array_hash(batch['t']) == man['batch_hashes'][f'{dom}/{b}']['t_sha256']
            assert not np.intersect1d(a_ids, batch['ids']).size
            batches[dom][int(b)] = batch
        query[dom] = np.unique(np.concatenate([a_ids] + [b['ids'] for b in batches[dom].values()]))
        all_ids.extend([r['cp'], r['train'], query[dom]])

    store = RowStore(
        prep / 'iq.npy',
        np.unique(np.concatenate(all_ids)),
        dict(cfg, loading=dict(cfg['loading'], mode='mmap')),
        'Belousov-Ronkin Multipath OTA 10-batch read-only store (L=1024)',
    )
    return roles, adaptation, batches, query, store, len(man['classes']), int(man['length'])


def merge_sorted_by_ids(
    old_ids: np.ndarray,
    old_arr: np.ndarray,
    new_ids: np.ndarray,
    new_arr: np.ndarray,
    merged_ids: np.ndarray,
) -> np.ndarray:
    """Merge per-frame arrays from old_ids and disjoint new_ids into sorted merged_ids order."""
    out = np.empty((len(merged_ids),) + old_arr.shape[1:], dtype=old_arr.dtype)
    p_old = np.searchsorted(merged_ids, old_ids)
    np.testing.assert_array_equal(merged_ids[p_old], old_ids)
    out[p_old] = old_arr
    if len(new_ids):
        p_new = np.searchsorted(merged_ids, new_ids)
        np.testing.assert_array_equal(merged_ids[p_new], new_ids)
        out[p_new] = new_arr
    return out


def _verify_parent_context_hashes(parent_root: Path, rel: Path, parent_seals: dict, subpaths: list[str]) -> None:
    seal_p = parent_root / rel / 'sealed.json'
    rel_s = str(seal_p.relative_to(parent_root))
    assert file_hash(seal_p) == parent_seals[rel_s], f'Parent seal mismatch: {seal_p}'
    local = read_json(seal_p)
    for sp in subpaths:
        assert file_hash(parent_root / rel / sp) == local['hashes'][sp], f'Parent file mismatch: {parent_root / rel / sp}'


def extend_context_gpu(
    directory: Path,
    seed: int,
    source: str,
    target: str,
    a_ids: np.ndarray,
    query_10b_ids: np.ndarray,
    store: RowStore,
    classes: int,
    length: int,
    cfg: dict,
    identity: str,
    ota5_seals: dict,
    bb5_seals: dict,
) -> dict:
    """Zero-retraining incremental GPU probe & nuisance extraction for batches 105..109 across all 7 tracks + 3 DA models."""
    ready_meta = directory / 'gpu_stage.json'
    tgt_path = directory / 'target_bundles_10b.npz'
    nuis_path = directory / 'nuisance_embeddings_10b.npz'
    da_path = directory / 'da_comparison_logits_10b.npz'
    if ready_meta.exists() and tgt_path.exists() and nuis_path.exists() and da_path.exists():
        rec = read_json(ready_meta)
        if (
            rec['identity'] == identity
            and file_hash(tgt_path) == rec['target_sha256']
            and file_hash(nuis_path) == rec['nuisance_sha256']
            and file_hash(da_path) == rec['da_comparison_sha256']
        ):
            return rec

    directory.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    ota5_root = Path(cfg['ota_5b_root'])
    bb5_root = Path(cfg['backbones_5b_root'])
    rel_ota = Path(f'seed_{seed}') / f'{source}_to_{target}'
    rel_bb = Path(f'seed_{seed}') / 'multipath_ota' / f'{source}_to_{target}'
    ota5_dir = ota5_root / rel_ota
    bb5_dir = bb5_root / rel_bb

    _verify_parent_context_hashes(
        ota5_root, rel_ota, ota5_seals,
        ['gpu_stage.json', 'source_bundles.npz', 'target_bundles.npz', 'nuisance_embeddings.npz'],
    )
    _verify_parent_context_hashes(
        bb5_root, rel_bb, bb5_seals,
        ['gpu_stage.json', 'source_bundles.npz', 'target_bundles.npz', 'nuisance_embeddings.npz', 'da_comparison_logits.npz'],
    )

    ota_meta = read_json(ota5_dir / 'gpu_stage.json')
    bb_meta = read_json(bb5_dir / 'gpu_stage.json')
    ota_tgt5 = load_npz(ota5_dir / 'target_bundles.npz')
    bb_tgt5 = load_npz(bb5_dir / 'target_bundles.npz')
    ota_nuis5 = load_npz(ota5_dir / 'nuisance_embeddings.npz')
    bb_nuis5 = load_npz(bb5_dir / 'nuisance_embeddings.npz')
    bb_da5 = load_npz(bb5_dir / 'da_comparison_logits.npz')

    old_ids = ota_tgt5['ids'].astype(np.int64)
    np.testing.assert_array_equal(old_ids, bb_tgt5['ids'].astype(np.int64))
    np.testing.assert_array_equal(ota_tgt5['a_ids'].astype(np.int64), a_ids)
    np.testing.assert_array_equal(bb_tgt5['a_ids'].astype(np.int64), a_ids)
    if set(int(b) for b in cfg['old_seeds']).issubset(set(int(b) for b in cfg['seeds'])) and len(cfg['old_seeds']) == 5:
        assert np.isin(old_ids, query_10b_ids).all(), '10-batch query_ids must be a strict superset of 5-batch query_ids'
    else:
        query_10b_ids = np.union1d(old_ids, query_10b_ids).astype(np.int64)

    new_ids = np.setdiff1d(query_10b_ids, old_ids, assume_unique=True).astype(np.int64)
    ai_10b = np.searchsorted(query_10b_ids, a_ids)
    np.testing.assert_array_equal(query_10b_ids[ai_10b], a_ids)

    # Verify every checkpoint SHA-256 strictly before loading.
    def _ckpt(meta_dict: dict, key: str) -> Path:
        p = Path(meta_dict['checkpoints'][key]['path'])
        assert file_hash(p) == meta_dict['checkpoints'][key]['sha256'], f'Checkpoint hash mismatch: {key} ({p})'
        return p

    orig_ckpt = _ckpt(ota_meta, 'original')
    teach_ckpt = _ckpt(ota_meta, 'teacher')
    cdan_ckpt = _ckpt(ota_meta, 'cdan')
    split_ckpt = _ckpt(ota_meta, 'split_cdan')
    csrc_ckpt = _ckpt(ota_meta, 'cspmnet_source')
    cind_ckpt = _ckpt(ota_meta, 'cspmnet_ind_teacher')
    cphy_ckpt = _ckpt(ota_meta, 'cspmnet_phy_cdan')
    bs_ckpt = _ckpt(ota_meta, 'blindspot')

    msrc_ckpt = _ckpt(bb_meta, 'mcldnn_source')
    mind_ckpt = _ckpt(bb_meta, 'mcldnn_ind_teacher')
    mcdan_ckpt = _ckpt(bb_meta, 'mcldnn_cdan_student')
    msplit_ckpt = _ckpt(bb_meta, 'mcldnn_split_adapter')
    ccdan3_ckpt = _ckpt(bb_meta, 'cspmnet_cdan3_student')
    csplit_ckpt = _ckpt(bb_meta, 'cspmnet_split_adapter')
    da_ckpts = {m: _ckpt(bb_meta, f'cspmnet_{m}') for m in DA_VARIANTS}

    device = cfg['device']
    inf_ota = int(cfg['inference_batch_ota'])
    inf_bb = int(cfg['inference_batch_backbones'])
    s_idx = 0 if source == 'los' else 1
    t_idx = 0 if target == 'los' else 1
    ota_ctx_tag = s_idx * 2 + t_idx
    di = DATASET_ORDER.index('multipath_ota')
    bb_ctx_tag = di * 4 + ota_ctx_tag

    eta_grid = tuple(float(e) for e in cfg['nrt_etas'])
    mc_draws = int(cfg['nrt_mc_draws'])
    ota_pseed = int(cfg['probe_seed']) + 10000 * ota_ctx_tag + int(seed) + 900000
    bb_pseed = int(cfg['probe_seed']) + 10000 * bb_ctx_tag + int(seed) + 900000

    a_iq = store.read(a_ids)
    new_iq = store.read(new_ids)
    cp_ids = ota_nuis5['cp_ids'].astype(np.int64)
    iw_fit_ids_ota = ota_nuis5['iw_fit_ids'].astype(np.int64)
    iw_fit_ids_bb = bb_nuis5['iw_fit_ids'].astype(np.int64)
    cp_iq = store.read(cp_ids)
    iw_ota_iq = store.read(iw_fit_ids_ota)
    iw_bb_iq = store.read(iw_fit_ids_bb)

    # Shared signal-only descriptors on new_ids (computed ONCE instead of twice!)
    q15_new = quality_signature(new_iq)
    sub_new = subspace_physics_features(new_iq)
    bs_model = load_blindspot(bs_ckpt, device)
    bs_new = blindspot_features(bs_model, new_iq, device=device, batch_size=inf_ota)
    del bs_model

    # =========================================================================
    # Part A: 4 OTA tracks (split_cdan, original, cspmnet_phy_cdan, cspmnet_source)
    # =========================================================================
    orig_model = _load_resnet18_len(orig_ckpt, classes, length, device)
    teach_model = _load_resnet18_len(teach_ckpt, classes, length, device)
    cdan_model = _load_resnet18_len(cdan_ckpt, classes, length, device)
    split_model, split_mean, split_scale = _load_split_adapter(split_ckpt, device)
    csrc_model = _load_cspmnet_len(csrc_ckpt, classes, length, device)
    cind_model = _load_cspmnet_len(cind_ckpt, classes, length, device)
    cphy_model = _load_cspmnet_len(cphy_ckpt, classes, length, device)

    ota_hashes_before = tuple(
        state_hash(m) for m in (orig_model, teach_model, cdan_model, split_model, csrc_model, cind_model, cphy_model)
    )

    # Compute A embeddings & logits for exact prototype reconstruction & WCP density ratios
    a_orig_z, a_orig_h = _infer_fast(orig_model, a_iq, device, inf_ota)
    _, a_teach_h = _infer_fast(teach_model, a_iq, device, inf_ota)
    _, a_cdan_h = _infer_fast(cdan_model, a_iq, device, inf_ota)
    a_csrc_z, a_csrc_h = infer_cspmnet(csrc_model, a_iq, device, inf_ota)
    _, a_cind_h = infer_cspmnet(cind_model, a_iq, device, inf_ota)
    a_cphy_z, a_cphy_h = infer_cspmnet(cphy_model, a_iq, device, inf_ota)

    # Forward on new_ids
    n_orig_z, n_orig_h = _infer_fast(orig_model, new_iq, device, inf_ota)
    n_teach_z, n_teach_h = _infer_fast(teach_model, new_iq, device, inf_ota)
    n_cdan_z, n_cdan_h = _infer_fast(cdan_model, new_iq, device, inf_ota)
    n_csrc_z, n_csrc_h = infer_cspmnet(csrc_model, new_iq, device, inf_ota)
    n_cind_z, n_cind_h = infer_cspmnet(cind_model, new_iq, device, inf_ota)
    n_cphy_z, n_cphy_h = infer_cspmnet(cphy_model, new_iq, device, inf_ota)

    _, orig_centers = prototype_labels(a_orig_h, a_orig_z, n_orig_h)
    sfcp_resnet_new, ind_centers = prototype_labels(a_teach_h, a_orig_z, n_teach_h)
    sfcp_cspm_new, _ = prototype_labels(a_cind_h, a_csrc_z, n_cind_h)
    _, csrc_centers = prototype_labels(a_csrc_h, a_csrc_z, n_csrc_h)
    _, cphy_centers = prototype_labels(a_cphy_h, a_cphy_z, n_cphy_h)

    def split_score_fn(x_arr: np.ndarray) -> np.ndarray:
        tz, th = _infer_fast(teach_model, x_arr, device, inf_ota)
        cz, _ = _infer_fast(cdan_model, x_arr, device, inf_ota)
        raw48 = teacher_features(th, tz, cz, ind_centers, quality_signature(x_arr))
        return _split_adapter_forward(split_model, split_mean, split_scale, raw48, device)

    def orig_score_fn(x_arr: np.ndarray) -> np.ndarray:
        return _infer_fast(orig_model, x_arr, device, inf_ota)[0]

    def cphy_score_fn(x_arr: np.ndarray) -> np.ndarray:
        return infer_cspmnet(cphy_model, x_arr, device, inf_ota)[0]

    def csrc_score_fn(x_arr: np.ndarray) -> np.ndarray:
        return infer_cspmnet(csrc_model, x_arr, device, inf_ota)[0]

    raw48_new = teacher_features(n_teach_h, n_teach_z, n_cdan_z, ind_centers, q15_new)
    sp_z_new = _split_adapter_forward(split_model, split_mean, split_scale, raw48_new, device)
    sp_s_new = scores_from_logits(sp_z_new)
    sp_c_new = rank_features(raw48_new, sp_s_new)[:, :-len(q15_new[0])]
    sp_ph_new, sp_nrt_new = classifier_probes(new_iq, new_ids, sp_z_new, split_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, ota_pseed)
    sp_p_new = np.concatenate((q15_new, sub_new, sp_ph_new, sp_nrt_new, bs_new), axis=1).astype(np.float32)

    or_s_new = scores_from_logits(n_orig_z)
    or_c_new = original_content_features(n_orig_h, n_orig_z, orig_centers, or_s_new)
    or_ph_new, or_nrt_new = classifier_probes(new_iq, new_ids, n_orig_z, orig_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, ota_pseed + 50000)
    or_p_new = np.concatenate((q15_new, sub_new, or_ph_new, or_nrt_new, bs_new), axis=1).astype(np.float32)

    cp_s_new = scores_from_logits(n_cphy_z)
    cp_c_new = original_content_features(n_cphy_h, n_cphy_z, cphy_centers, cp_s_new)
    cp_ph_new, cp_nrt_new = classifier_probes(new_iq, new_ids, n_cphy_z, cphy_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, ota_pseed + 100000)
    cp_p_new = np.concatenate((q15_new, sub_new, cp_ph_new, cp_nrt_new, bs_new), axis=1).astype(np.float32)

    cs_s_new = scores_from_logits(n_csrc_z)
    cs_c_new = original_content_features(n_csrc_h, n_csrc_z, csrc_centers, cs_s_new)
    cs_ph_new, cs_nrt_new = classifier_probes(new_iq, new_ids, n_csrc_z, csrc_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, ota_pseed + 150000)
    cs_p_new = np.concatenate((q15_new, sub_new, cs_ph_new, cs_nrt_new, bs_new), axis=1).astype(np.float32)

    # WCP density-ratio weights for new_ids (and verify w_cp matches sealed parent!)
    _, iw_orig_h = _infer_fast(orig_model, iw_ota_iq, device, inf_ota)
    _, cp_orig_h = _infer_fast(orig_model, cp_iq, device, inf_ota)
    _, iw_cdan_h = _infer_fast(cdan_model, iw_ota_iq, device, inf_ota)
    _, cp_cdan_h = _infer_fast(cdan_model, cp_iq, device, inf_ota)
    _, iw_cphy_h = infer_cspmnet(cphy_model, iw_ota_iq, device, inf_ota)
    _, cp_cphy_h = infer_cspmnet(cphy_model, cp_iq, device, inf_ota)
    _, iw_csrc_h = infer_cspmnet(csrc_model, iw_ota_iq, device, inf_ota)
    _, cp_csrc_h = infer_cspmnet(csrc_model, cp_iq, device, inf_ota)

    nuis_out = dict(cp_ids=cp_ids, query_ids=query_10b_ids, a_ids=a_ids)
    for tr, hf, hcp, ha, hnew in (
        ('split_cdan', iw_cdan_h, cp_cdan_h, a_cdan_h, n_cdan_h),
        ('original', iw_orig_h, cp_orig_h, a_orig_h, n_orig_h),
        ('cspmnet_phy_cdan', iw_cphy_h, cp_cphy_h, a_cphy_h, n_cphy_h),
        ('cspmnet_source', iw_csrc_h, cp_csrc_h, a_csrc_h, n_csrc_h),
    ):
        all_w, _ = fit_wcp_density_ratio(
            hf, ha, np.concatenate((hcp, hnew), axis=0),
            c_reg=float(cfg['iw_regularization']),
            min_w=float(cfg['iw_min_weight']),
            max_w=float(cfg['iw_max_weight']),
            seed=int(cfg['iw_seed']),
        )
        w_cp_chk = all_w[:len(cp_ids)]
        np.testing.assert_allclose(w_cp_chk, ota_nuis5[f'{tr}_w_cp'], rtol=5e-3, atol=1e-3)
        nuis_out[f'{tr}_w_cp'] = ota_nuis5[f'{tr}_w_cp']
        nuis_out[f'{tr}_w_query'] = merge_sorted_by_ids(old_ids, ota_nuis5[f'{tr}_w_query'], new_ids, all_w[len(cp_ids):], query_10b_ids)

    ota_hashes_after = tuple(
        state_hash(m) for m in (orig_model, teach_model, cdan_model, split_model, csrc_model, cind_model, cphy_model)
    )
    assert ota_hashes_before == ota_hashes_after
    del orig_model, teach_model, cdan_model, split_model, cphy_model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    # =========================================================================
    # Part B: 3 Backbone tracks (mcldnn_adapt, mcldnn_source, cspmnet_adapt) + 3 DA models
    # =========================================================================
    mcl_spec = get_backbone_spec('mcldnn')
    cspm_spec = get_backbone_spec('cspmnet')

    msrc_model = mcl_spec.load_fn(msrc_ckpt, classes, length, device)
    mind_model = mcl_spec.load_fn(mind_ckpt, classes, length, device)
    mcdan_model = mcl_spec.load_fn(mcdan_ckpt, classes, length, device)
    msplit_model, msplit_mean, msplit_scale = _load_split_adapter(msplit_ckpt, device)
    ccdan3_model = cspm_spec.load_fn(ccdan3_ckpt, classes, length, device)
    csplit_model, csplit_mean, csplit_scale = _load_split_adapter(csplit_ckpt, device)

    bb_hashes_before = tuple(
        state_hash(m) for m in (msrc_model, mind_model, mcdan_model, msplit_model, csrc_model, cind_model, ccdan3_model, csplit_model)
    )

    a_msrc_z, a_msrc_h = mcl_spec.infer_fn(msrc_model, a_iq, device, inf_bb)
    _, a_mind_h = mcl_spec.infer_fn(mind_model, a_iq, device, inf_bb)
    _, a_mcdan_h = mcl_spec.infer_fn(mcdan_model, a_iq, device, inf_bb)
    _, a_ccdan3_h = cspm_spec.infer_fn(ccdan3_model, a_iq, device, inf_bb)

    n_msrc_z, n_msrc_h = mcl_spec.infer_fn(msrc_model, new_iq, device, inf_bb)
    n_mind_z, n_mind_h = mcl_spec.infer_fn(mind_model, new_iq, device, inf_bb)
    n_mcdan_z, n_mcdan_h = mcl_spec.infer_fn(mcdan_model, new_iq, device, inf_bb)
    n_ccdan3_z, n_ccdan3_h = cspm_spec.infer_fn(ccdan3_model, new_iq, device, inf_bb)
    # Re-infer cind at inf_bb to match phycal_backbones_v1 batch size exactly
    n_cind_z_bb, n_cind_h_bb = cspm_spec.infer_fn(cind_model, new_iq, device, inf_bb)
    a_csrc_z_bb, _ = cspm_spec.infer_fn(csrc_model, a_iq, device, inf_bb)
    _, a_cind_h_bb = cspm_spec.infer_fn(cind_model, a_iq, device, inf_bb)

    _, msrc_centers = prototype_labels(a_msrc_h, a_msrc_z, n_msrc_h)
    sfcp_mcl_new, mind_centers = prototype_labels(a_mind_h, a_msrc_z, n_mind_h)
    sfcp_cspm_bb_new, cind_centers = prototype_labels(a_cind_h_bb, a_csrc_z_bb, n_cind_h_bb)

    def mcl_adapt_score_fn(x_arr: np.ndarray) -> np.ndarray:
        tz, th = mcl_spec.infer_fn(mind_model, x_arr, device, inf_bb)
        cz, _ = mcl_spec.infer_fn(mcdan_model, x_arr, device, inf_bb)
        raw = teacher_features(th, tz, cz, mind_centers, quality_signature(x_arr))
        return _split_adapter_forward(msplit_model, msplit_mean, msplit_scale, raw, device)

    def mcl_src_score_fn(x_arr: np.ndarray) -> np.ndarray:
        return mcl_spec.infer_fn(msrc_model, x_arr, device, inf_bb)[0]

    def cspm_adapt_score_fn(x_arr: np.ndarray) -> np.ndarray:
        tz, th = cspm_spec.infer_fn(cind_model, x_arr, device, inf_bb)
        cz, _ = cspm_spec.infer_fn(ccdan3_model, x_arr, device, inf_bb)
        raw = teacher_features(th, tz, cz, cind_centers, quality_signature(x_arr))
        return _split_adapter_forward(csplit_model, csplit_mean, csplit_scale, raw, device)

    m_raw_new = teacher_features(n_mind_h, n_mind_z, n_mcdan_z, mind_centers, q15_new)
    ma_z_new = _split_adapter_forward(msplit_model, msplit_mean, msplit_scale, m_raw_new, device)
    ma_s_new = scores_from_logits(ma_z_new)
    ma_c_new = rank_features(m_raw_new, ma_s_new)[:, :-len(q15_new[0])]
    ma_ph_new, ma_nrt_new = classifier_probes(new_iq, new_ids, ma_z_new, mcl_adapt_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, bb_pseed)
    ma_p_new = np.concatenate((q15_new, sub_new, ma_ph_new, ma_nrt_new, bs_new), axis=1).astype(np.float32)

    ms_s_new = scores_from_logits(n_msrc_z)
    ms_c_new = original_content_features(n_msrc_h, n_msrc_z, msrc_centers, ms_s_new)
    ms_ph_new, ms_nrt_new = classifier_probes(new_iq, new_ids, n_msrc_z, mcl_src_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, bb_pseed + 50000)
    ms_p_new = np.concatenate((q15_new, sub_new, ms_ph_new, ms_nrt_new, bs_new), axis=1).astype(np.float32)

    c_raw_new = teacher_features(n_cind_h_bb, n_cind_z_bb, n_ccdan3_z, cind_centers, q15_new)
    ca_z_new = _split_adapter_forward(csplit_model, csplit_mean, csplit_scale, c_raw_new, device)
    ca_s_new = scores_from_logits(ca_z_new)
    ca_c_new = rank_features(c_raw_new, ca_s_new)[:, :-len(q15_new[0])]
    ca_ph_new, ca_nrt_new = classifier_probes(new_iq, new_ids, ca_z_new, cspm_adapt_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, bb_pseed + 100000)
    ca_p_new = np.concatenate((q15_new, sub_new, ca_ph_new, ca_nrt_new, bs_new), axis=1).astype(np.float32)

    _, iw_msrc_h = mcl_spec.infer_fn(msrc_model, iw_bb_iq, device, inf_bb)
    _, cp_msrc_h = mcl_spec.infer_fn(msrc_model, cp_iq, device, inf_bb)
    _, iw_mcdan_h = mcl_spec.infer_fn(mcdan_model, iw_bb_iq, device, inf_bb)
    _, cp_mcdan_h = mcl_spec.infer_fn(mcdan_model, cp_iq, device, inf_bb)
    _, iw_ccdan3_h = cspm_spec.infer_fn(ccdan3_model, iw_bb_iq, device, inf_bb)
    _, cp_ccdan3_h = cspm_spec.infer_fn(ccdan3_model, cp_iq, device, inf_bb)

    for tr, hf, hcp, ha, hnew in (
        ('mcldnn_adapt', iw_mcdan_h, cp_mcdan_h, a_mcdan_h, n_mcdan_h),
        ('mcldnn_source', iw_msrc_h, cp_msrc_h, a_msrc_h, n_msrc_h),
        ('cspmnet_adapt', iw_ccdan3_h, cp_ccdan3_h, a_ccdan3_h, n_ccdan3_h),
    ):
        all_w, _ = fit_wcp_density_ratio(
            hf, ha, np.concatenate((hcp, hnew), axis=0),
            c_reg=float(cfg['iw_regularization']),
            min_w=float(cfg['iw_min_weight']),
            max_w=float(cfg['iw_max_weight']),
            seed=int(cfg['iw_seed']),
        )
        np.testing.assert_allclose(all_w[:len(cp_ids)], bb_nuis5[f'{tr}_w_cp'], rtol=5e-3, atol=1e-3)
        nuis_out[f'{tr}_w_cp'] = bb_nuis5[f'{tr}_w_cp']
        nuis_out[f'{tr}_w_query'] = merge_sorted_by_ids(old_ids, bb_nuis5[f'{tr}_w_query'], new_ids, all_w[len(cp_ids):], query_10b_ids)

    bb_hashes_after = tuple(
        state_hash(m) for m in (msrc_model, mind_model, mcdan_model, msplit_model, csrc_model, cind_model, ccdan3_model, csplit_model)
    )
    assert bb_hashes_before == bb_hashes_after
    del msrc_model, mind_model, mcdan_model, msplit_model, csrc_model, cind_model, ccdan3_model, csplit_model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    # Part C: 3 budget-matched CSPMNet DA models (CDAN-m, DANN-m, MCC-m) logits on new_ids
    da_out = dict(
        ids=query_10b_ids,
        a_ids=a_ids,
        cspmnet_source_logits=merge_sorted_by_ids(old_ids, bb_da5['cspmnet_source_logits'], new_ids, n_csrc_z.astype(np.float32), query_10b_ids),
        cspmnet_cdan3_logits=merge_sorted_by_ids(old_ids, bb_da5['cspmnet_cdan3_logits'], new_ids, n_ccdan3_z.astype(np.float32), query_10b_ids),
        cspmnet_adapt_logits=merge_sorted_by_ids(old_ids, bb_da5['cspmnet_adapt_logits'], new_ids, ca_z_new.astype(np.float32), query_10b_ids),
        cspmnet_phy_cdan_logits=merge_sorted_by_ids(old_ids, bb_da5['cspmnet_phy_cdan_logits'], new_ids, n_cphy_z.astype(np.float32), query_10b_ids),
    )
    for da_m in DA_VARIANTS:
        m_mod = cspm_spec.load_fn(da_ckpts[da_m], classes, length, device)
        hb = state_hash(m_mod)
        nz_da, _ = cspm_spec.infer_fn(m_mod, new_iq, device, inf_bb)
        assert hb == state_hash(m_mod)
        da_out[f'cspmnet_{da_m}_logits'] = merge_sorted_by_ids(
            old_ids, bb_da5[f'cspmnet_{da_m}_logits'], new_ids, nz_da.astype(np.float32), query_10b_ids,
        )
        del m_mod
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()

    # Merge unified 7-track target_bundles_10b.npz (preserving sealed 5-batch entries bit-for-bit!)
    new_map = dict(
        split_cdan=(sp_z_new.astype(np.float32), sp_c_new, sp_p_new),
        original=(n_orig_z.astype(np.float32), or_c_new, or_p_new),
        cspmnet_phy_cdan=(n_cphy_z.astype(np.float32), cp_c_new, cp_p_new),
        cspmnet_source=(n_csrc_z.astype(np.float32), cs_c_new, cs_p_new),
        mcldnn_adapt=(ma_z_new.astype(np.float32), ma_c_new, ma_p_new),
        mcldnn_source=(n_msrc_z.astype(np.float32), ms_c_new, ms_p_new),
        cspmnet_adapt=(ca_z_new.astype(np.float32), ca_c_new, ca_p_new),
    )
    tgt_out = dict(
        ids=query_10b_ids,
        a_ids=a_ids,
        a_indices=ai_10b,
        sfcp_resnet=merge_sorted_by_ids(old_ids, ota_tgt5['sfcp_resnet'], new_ids, sfcp_resnet_new.astype(np.int64), query_10b_ids),
        sfcp_cspm=merge_sorted_by_ids(old_ids, ota_tgt5['sfcp_cspm'], new_ids, sfcp_cspm_new.astype(np.int64), query_10b_ids),
        sfcp_mcldnn=merge_sorted_by_ids(old_ids, bb_tgt5['sfcp_mcldnn'], new_ids, sfcp_mcl_new.astype(np.int64), query_10b_ids),
        sfcp_cspm_bb=merge_sorted_by_ids(old_ids, bb_tgt5['sfcp_cspm'], new_ids, sfcp_cspm_bb_new.astype(np.int64), query_10b_ids),
    )
    for tr in ALL_7_TRACKS:
        src_t5 = ota_tgt5 if tr in OTA_TRACKS else bb_tgt5
        nz, nc, np_f = new_map[tr]
        tgt_out[f'{tr}_logits'] = merge_sorted_by_ids(old_ids, src_t5[f'{tr}_logits'], new_ids, nz, query_10b_ids)
        tgt_out[f'{tr}_content'] = merge_sorted_by_ids(old_ids, src_t5[f'{tr}_content'], new_ids, nc, query_10b_ids)
        tgt_out[f'{tr}_phys'] = merge_sorted_by_ids(old_ids, src_t5[f'{tr}_phys'], new_ids, np_f, query_10b_ids)

    atomic_npz(tgt_path, **tgt_out)
    atomic_npz(nuis_path, **nuis_out)
    atomic_npz(da_path, **da_out)

    wcp_diags = {**ota_meta['wcp_diags'], **bb_meta['wcp_diags']}
    pseudocal = {**ota_meta['pseudocal'], **bb_meta['pseudocal']}
    meta = dict(
        identity=identity,
        seed=seed,
        source=source,
        target=target,
        n_old_ids=int(len(old_ids)),
        n_new_ids=int(len(new_ids)),
        n_total_ids=int(len(query_10b_ids)),
        seconds=round(time.monotonic() - t0, 2),
        target_sha256=file_hash(tgt_path),
        nuisance_sha256=file_hash(nuis_path),
        da_comparison_sha256=file_hash(da_path),
        wcp_diags=wcp_diags,
        pseudocal=pseudocal,
        target_labels_used=False,
    )
    atomic_json(ready_meta, meta)
    log(f'10b GPU incremental extraction done: seed={seed} {source}->{target} (+{len(new_ids)} frames in {meta["seconds"]:.1f}s)')
    return meta


def _extend_track_calibration_task(
    directory_str: str,
    seed: int,
    source: str,
    target: str,
    track: str,
    cfg: dict,
    identity: str,
) -> tuple[int, str, str, str, dict]:
    """CPU worker: zero-retraining inference of sealed 5-fold PhyCalRankHeads + exact Pinball/RPS on 10b query_ids."""
    directory = Path(directory_str)
    tr_dir = directory / track
    tr_dir.mkdir(parents=True, exist_ok=True)
    cal_npz = tr_dir / 'phycal_calibration_10b.npz'
    cal_json = tr_dir / 'phycal_calibration_10b.json'
    if cal_npz.exists() and cal_json.exists():
        meta = read_json(cal_json)
        if meta['identity'] == identity and file_hash(cal_npz) == meta['sha256']:
            return seed, source, target, track, meta

    is_ota = track in OTA_TRACKS
    if is_ota:
        p_ctx = Path(cfg['ota_5b_root']) / f'seed_{seed}' / f'{source}_to_{target}'
        folds_path = Path(cfg['ota_5b_root']) / f'seed_{seed}' / f'source_{source}' / 'kfold_ids.npz'
    else:
        p_ctx = Path(cfg['backbones_5b_root']) / f'seed_{seed}' / 'multipath_ota' / f'{source}_to_{target}'
        folds_path = Path(cfg['ota_5b_root']) / f'seed_{seed}' / f'source_{source}' / 'kfold_ids.npz'

    src_bundle = load_npz(p_ctx / 'source_bundles.npz')
    old_cal = load_npz(p_ctx / track / 'phycal_calibration.npz')
    old_cal_meta = read_json(p_ctx / track / 'phycal_calibration.json')
    tgt_bundle = load_npz(directory / 'target_bundles_10b.npz')

    cp_ids = src_bundle['ids'].astype(np.int64)
    cp_y = src_bundle['labels'].astype(np.int64)
    old_qids = old_cal['query_ids'].astype(np.int64)
    qids_10b = tgt_bundle['ids'].astype(np.int64)
    pos_old = np.searchsorted(qids_10b, old_qids)
    np.testing.assert_array_equal(qids_10b[pos_old], old_qids)

    folds = _load_folds(folds_path, int(cfg['n_folds']))
    full_src_p = src_bundle[f'{track}_phys']
    full_src_s = src_bundle[f'{track}_scores']
    full_src_r = src_bundle[f'{track}_ranks']
    full_tgt_c = tgt_bundle[f'{track}_content']
    full_tgt_p = tgt_bundle[f'{track}_phys']

    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    s_idx = 0 if source == 'los' else 1
    t_idx = 0 if target == 'los' else 1
    if is_ota:
        tr_idx = OTA_TRACKS.index(track)
        base_seed = int(cfg['ota_head_seed_offset']) + int(seed) * 10000 + t_idx * 1000 + tr_idx * 200
    else:
        di = DATASET_ORDER.index('multipath_ota')
        tr_idx = NEW_TRACKS.index(track)
        base_seed = int(cfg['backbone_head_seed_offset']) + di * 100000 + int(seed) * 10000 + (s_idx * 2 + t_idx) * 1000 + tr_idx * 200

    out_arrays = dict(cp_ids=cp_ids, cp_labels=cp_y, query_ids=qids_10b)
    for h_idx, head in enumerate(heads):
        spec = unified_head_spec(head)
        cols = np.asarray(spec['phys_cols'], dtype=np.int64)
        tgt_p = full_tgt_p[..., cols]

        # 1) Load strictly sealed 5-fold PhyCalRankHead checkpoints and infer on 10b query_ids (zero retraining!)
        tgt_fold_preds = []
        for fold in folds:
            k = int(fold['fold'])
            ck_info = old_cal_meta['head_checkpoints'][head][f'fold_{k}']
            ckpt = Path(ck_info['path'])
            assert file_hash(ckpt) == ck_info['sha256'], f'Sealed head checkpoint mismatch: {ckpt}'
            tgt_fold_preds.append(predict_fold_rank_probs(ckpt, full_tgt_c, tgt_p, 'cpu'))
        tgt_rp = np.mean(tgt_fold_preds, axis=0)

        # Reconstruct oof_rp from sealed checkpoints to pass exact inputs into nested_unified_rps_recalibrate
        src_c = src_bundle[f'{track}_content']
        src_p = full_src_p[..., cols]
        n_views, n_base, classes = full_src_s.shape
        oof_rp = np.empty((n_views, n_base, classes), dtype=np.float64)
        for fold in folds:
            k = int(fold['fold'])
            ckpt = Path(old_cal_meta['head_checkpoints'][head][f'fold_{k}']['path'])
            oof_pos = np.searchsorted(cp_ids, fold['oof_ids'])
            oof_pred = predict_fold_rank_probs(
                ckpt,
                src_c[:, oof_pos].reshape(-1, src_c.shape[-1]),
                src_p[:, oof_pos].reshape(-1, src_p.shape[-1]),
                'cpu',
            )
            oof_rp[:, oof_pos] = oof_pred.reshape(n_views, len(oof_pos), classes)

        h_seed = base_seed + h_idx * 100 + 77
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

        # Exact consistency assertions against sealed 5-batch parent!
        # (Target inference chunks of 4096 can shift by 1 float32 ULP ~5.96e-8 across chunk boundaries.)
        np.testing.assert_allclose(recal_oof, old_cal[f'{head}_recal_oof_rp'], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(recal_tgt[pos_old], old_cal[f'{head}_recal_tgt_rp'], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(oof_sq, old_cal[f'{head}_oof_snr_q'], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(tgt_sq[:, pos_old], old_cal[f'{head}_tgt_snr_q'], rtol=0.0, atol=1e-6)

        # Pin exact sealed values on source & overlapping 5-batch frames to guarantee 0-ULP continuity
        recal_tgt[pos_old] = old_cal[f'{head}_recal_tgt_rp']
        tgt_sq[:, pos_old] = old_cal[f'{head}_tgt_snr_q']

        out_arrays[f'{head}_recal_oof_rp'] = old_cal[f'{head}_recal_oof_rp'].astype(np.float64)
        out_arrays[f'{head}_recal_tgt_rp'] = recal_tgt.astype(np.float64)
        out_arrays[f'{head}_oof_snr_q'] = old_cal[f'{head}_oof_snr_q'].astype(np.float64)
        out_arrays[f'{head}_tgt_snr_q'] = tgt_sq.astype(np.float64)
        out_arrays[f'{head}_simplex_weights'] = old_cal[f'{head}_simplex_weights'].astype(np.float64)

    atomic_npz(cal_npz, **out_arrays)
    meta = dict(
        identity=identity,
        seed=seed,
        source=source,
        target=target,
        track=track,
        sha256=file_hash(cal_npz),
        simplex_diagnostics=old_cal_meta['simplex_diagnostics'],
        head_checkpoints=old_cal_meta['head_checkpoints'],
        target_labels_used=False,
    )
    atomic_json(cal_json, meta)
    return seed, source, target, track, meta


def seal_10b_context(
    directory: Path,
    seed: int,
    source: str,
    target: str,
    batches: dict,
    cfg: dict,
    identity: str,
    ot_pool: ProcessPoolExecutor,
) -> int:
    """Seal all 10 batches (100..109) across all 7 tracks; assert bitwise equality on batches 100..104."""
    if (directory / 'sealed.json').exists():
        seal = read_json(directory / 'sealed.json')
        assert seal['identity'] == identity
        for name, sha in seal['hashes'].items():
            assert file_hash(directory / name) == sha
        return int(seal['bitwise_5b_checks'])

    gpu_meta = read_json(directory / 'gpu_stage.json')
    tgt_bundle = load_npz(directory / 'target_bundles_10b.npz')
    nuis = load_npz(directory / 'nuisance_embeddings_10b.npz')
    query_ids = tgt_bundle['ids'].astype(np.int64)

    ota5_dir = Path(cfg['ota_5b_root']) / f'seed_{seed}' / f'{source}_to_{target}'
    bb5_dir = Path(cfg['backbones_5b_root']) / f'seed_{seed}' / 'multipath_ota' / f'{source}_to_{target}'
    ota_src = load_npz(ota5_dir / 'source_bundles.npz')
    bb_src = load_npz(bb5_dir / 'source_bundles.npz')

    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    old_seeds = set(int(b) for b in cfg['old_seeds'])
    piv_seed = int(cfg['pivotal_seed'])
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])
    ot_base_seed = int(cfg['ot']['seed'])
    di = DATASET_ORDER.index('multipath_ota')

    files_to_hash: list[Path] = [
        directory / 'gpu_stage.json',
        directory / 'target_bundles_10b.npz',
        directory / 'nuisance_embeddings_10b.npz',
        directory / 'da_comparison_logits_10b.npz',
    ]
    bitwise_5b_checks = 0

    for track in ALL_7_TRACKS:
        is_ota = track in OTA_TRACKS
        src_bundle = ota_src if is_ota else bb_src
        p_ctx = ota5_dir if is_ota else bb5_dir
        tr_idx = OTA_TRACKS.index(track) if is_ota else NEW_TRACKS.index(track)

        tr_dir = directory / track
        cal = load_npz(tr_dir / 'phycal_calibration_10b.npz')
        cal_meta = read_json(tr_dir / 'phycal_calibration_10b.json')
        assert file_hash(tr_dir / 'phycal_calibration_10b.npz') == cal_meta['sha256']
        files_to_hash.extend([tr_dir / 'phycal_calibration_10b.npz', tr_dir / 'phycal_calibration_10b.json'])

        cp_ids = src_bundle['ids'].astype(np.int64)
        cp_y = src_bundle['labels'].astype(np.int64)
        src_clean_logits = src_bundle[f'{track}_logits'][0]
        src_clean_scores = scores_from_logits(src_clean_logits)
        src_actual = src_clean_scores[np.arange(len(cp_y)), cp_y]
        tgt_logits = tgt_bundle[f'{track}_logits']
        tgt_scores_all = scores_from_logits(tgt_logits)
        classes = tgt_logits.shape[1]

        if track in ('split_cdan', 'original'):
            sfcp_q = tgt_bundle['sfcp_resnet']
        elif track in ('cspmnet_phy_cdan', 'cspmnet_source'):
            sfcp_q = tgt_bundle['sfcp_cspm']
        elif track.startswith('mcldnn'):
            sfcp_q = tgt_bundle['sfcp_mcldnn']
        else:
            sfcp_q = tgt_bundle['sfcp_cspm_bb']

        w_cp = nuis[f'{track}_w_cp']
        w_q = nuis[f'{track}_w_query']

        src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq = {}, {}, {}, {}, {}
        tgt_cls, tgt_sq_map, sx_w, sx_d = {}, {}, {}, {}
        for head in heads:
            allowed = unified_head_spec(head)['allowed_views']
            s_v = src_bundle[f'{track}_scores'][allowed]
            rp_v = cal[f'{head}_recal_oof_rp'][allowed]
            q_cls_v = np.stack([rank_to_class(rp_v[i], s_v[i]) for i in range(len(allowed))], axis=0)
            src_all_s[head] = s_v.reshape(-1, s_v.shape[-1])
            src_all_y[head] = np.tile(cp_y, len(allowed))
            src_all_id[head] = np.tile(cp_ids, len(allowed))
            src_all_q[head] = q_cls_v.reshape(-1, q_cls_v.shape[-1])
            src_all_sq[head] = cal[f'{head}_oof_snr_q'][:, allowed, :].reshape(len(cov_list), -1)
            tgt_cls[head] = rank_to_class(cal[f'{head}_recal_tgt_rp'], tgt_scores_all)
            tgt_sq_map[head] = cal[f'{head}_tgt_snr_q']
            sx_w[head] = cal[f'{head}_simplex_weights']
            sx_d[head] = cal_meta['simplex_diagnostics'][head]

        ot_futures = {}
        for batch_seed, batch in batches.items():
            if int(batch_seed) in old_seeds:
                continue
            ids, u = batch['ids'], batch['u']
            pos = np.searchsorted(query_ids, ids)
            np.testing.assert_array_equal(query_ids[pos], ids)
            u_sc = scores_from_logits(tgt_logits[pos[u]])
            ot_seed = (
                (ot_base_seed + int(batch_seed) + tr_idx * 10000 + int(seed) * 100)
                if is_ota
                else (ot_base_seed + di * 100000 + int(batch_seed) + tr_idx * 10000 + int(seed) * 100)
            )
            ot_futures[batch_seed] = ot_pool.submit(_ot_worker, src_actual, u_sc, cfg['ot'], ot_seed)

        for batch_seed, batch in batches.items():
            ids, u, t = batch['ids'], batch['u'], batch['t']
            pos = np.searchsorted(query_ids, ids)
            np.testing.assert_array_equal(query_ids[pos], ids)
            z = tgt_logits[pos]

            if int(batch_seed) in old_seeds:
                old_p = p_ctx / track / 'predictions' / f'{batch_seed}.npz'
                old_pf = load_npz(old_p)
                old_j = read_json(old_p.with_suffix('.json'))
                ot_w = old_pf['ot_weights']
                ot_diag = old_j['ot_diagnostics']
            else:
                ot_w, ot_diag = ot_futures[batch_seed].result()

            u_cal_h = {h: tgt_cls[h][pos[u]] for h in heads}
            t_cal_h = {h: tgt_cls[h][pos[t]] for h in heads}
            u_sq_h = {h: tgt_sq_map[h][:, pos[u]] for h in heads}
            t_sq_h = {h: tgt_sq_map[h][:, pos[t]] for h in heads}

            records, masks = compute_track_batch_predictions(
                track, heads, src_clean_logits, cp_y, cp_ids, w_cp,
                z[u], z[t], ids[u], ids[t], w_q[pos[t]],
                sfcp_q[pos[u]], ot_w, ot_diag,
                gpu_meta['pseudocal'][track], gpu_meta['wcp_diags'][track],
                u_cal_h, t_cal_h, u_sq_h, t_sq_h,
                src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                sx_w, sx_d, cov_list, piv_seed, aps_seed, raps_k, raps_reg,
            )
            if int(batch_seed) in old_seeds:
                old_masks = np.unpackbits(old_pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                np.testing.assert_array_equal(masks, old_masks)
                assert records == old_j['records'], f'5-batch parity mismatch: {track} batch={batch_seed}'
                bitwise_5b_checks += len(records)

            p = tr_dir / 'predictions' / f'{batch_seed}.npz'
            atomic_npz(
                p, ids=ids, u=u, t=t, logits=z,
                sfcp_ind_u=sfcp_q[pos[u]],
                ot_weights=ot_w.astype(np.float64),
                packed_sets=np.packbits(masks, axis=2),
            )
            atomic_json(p.with_suffix('.json'), dict(
                records=records, ot_diagnostics=ot_diag, target_labels_used=False,
            ))
            files_to_hash.extend([p, p.with_suffix('.json')])

    atomic_json(directory / 'sealed.json', dict(
        identity=identity, seed=seed, source=source, target=target,
        hashes={str(p.relative_to(directory)): file_hash(p) for p in files_to_hash},
        bitwise_5b_checks=bitwise_5b_checks,
        target_labels_used=False, target_U_T_used_for_training=False,
    ))
    log(f'10b context sealed: seed={seed} {source}->{target} (5b bitwise checks={bitwise_5b_checks})')
    return bitwise_5b_checks


def run(cfg: dict, predict_only: bool = False, smoke: bool = False) -> Path:
    if smoke:
        cfg = dict(
            cfg,
            artifact_root='artifacts/phycal_multipath_ota_10b_v1_smoke',
            training_seeds=[42],
            seeds=[100, 105],
            old_seeds=[100],
            ot=dict(cfg['ot'], max_iterations=100),
            cpu_workers=4,
        )

    root = Path(cfg['artifact_root'])
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = snapshot(root, cfg)
        torch.set_num_threads(int(cfg['threads']))
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        if not (root / 'predictions_sealed.json').exists():
            roles, adaptation, batches, query, store, classes, length = prepare_10b_inputs(cfg)
            ota5_seals = read_json(Path(cfg['ota_5b_root']) / 'predictions_sealed.json')['hashes']
            bb5_seals = read_json(Path(cfg['backbones_5b_root']) / 'predictions_sealed.json')['hashes']

            ctx_list = list(ota_contexts(root, cfg))
            if smoke:
                ctx_list = [c for c in ctx_list if c[1] == 'los' and c[2] == 'multipath']

            # Phase 1: Incremental GPU probe & DA logits extraction on new_ids only
            atomic_json(root / 'state.json', dict(status='gpu_incremental_probes', contexts=len(ctx_list)))
            for seed, source, target, directory in ctx_list:
                extend_context_gpu(
                    directory, seed, source, target,
                    adaptation[target], query[target], store,
                    classes, length, cfg, identity, ota5_seals, bb5_seals,
                )
            del store

            # Phase 2: Parallel CPU zero-retraining inference of sealed 5-fold PhyCalRankHeads + RPS/Pinball
            atomic_json(root / 'state.json', dict(status='cpu_calibration_10b', contexts=len(ctx_list)))
            tasks = [
                (str(directory), seed, source, target, track, cfg, identity)
                for seed, source, target, directory in ctx_list
                for track in ALL_7_TRACKS
            ]
            mp_ctx = mp.get_context('spawn')
            with ProcessPoolExecutor(max_workers=int(cfg['cpu_workers']), mp_context=mp_ctx, initializer=_cpu_worker_init) as pool:
                futs = [pool.submit(_extend_track_calibration_task, *t) for t in tasks]
                done = 0
                for fut in as_completed(futs):
                    s_d, src_d, tgt_d, tr_d, _ = fut.result()
                    done += 1
                    if done % 7 == 0 or done == len(tasks):
                        log(f'10b CPU calibration [{done}/{len(tasks)}]: seed={s_d} {src_d}->{tgt_d} ({tr_d})')

            # Phase 3: Parallel OT-CP (new batches 105..109) + seal all 10 batches & assert 5b bitwise parity
            atomic_json(root / 'state.json', dict(status='sealing_predictions', contexts=len(ctx_list)))
            total_5b_checks = 0
            with ProcessPoolExecutor(max_workers=int(cfg['cpu_workers']), mp_context=mp_ctx, initializer=_cpu_worker_init) as ot_pool:
                for seed, source, target, directory in ctx_list:
                    total_5b_checks += seal_10b_context(
                        directory, seed, source, target, batches[target], cfg, identity, ot_pool,
                    )

            seals = {str((d / 'sealed.json').relative_to(root)): file_hash(d / 'sealed.json') for _, _, _, d in ctx_list}
            atomic_json(root / 'predictions_sealed.json', dict(
                identity=identity,
                hashes=seals,
                contexts=len(seals),
                tracks=list(ALL_7_TRACKS),
                heads=list(cfg['heads']),
                seeds=[int(b) for b in cfg['seeds']],
                coverages=[float(c) for c in cfg['coverages']],
                bitwise_5b_checks=total_5b_checks,
                target_labels_used=False,
            ))
            atomic_json(root / 'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))
            log(f'All {len(seals)} Multipath OTA 10-batch contexts globally sealed (5b bitwise checks={total_5b_checks})!')

        if not predict_only:
            from scripts.evaluate_multipath_ota_extended import evaluate
            evaluate(root, cfg, smoke=smoke)
    return root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/multipath_ota_extended.yaml')
    parser.add_argument('--predict-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = configuration(args.config)
    with threadpool_limits(limits=int(cfg['threads'])):
        run(cfg, predict_only=args.predict_only, smoke=args.smoke)


if __name__ == '__main__':
    main()
