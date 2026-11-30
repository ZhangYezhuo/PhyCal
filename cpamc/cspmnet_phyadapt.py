"""Phase 4 (cspmnet_phycal_v1): Second-backbone (CSPMNet) cross-architecture
verification and wireless-physics-aware retraining + PhyCal-CP v11 calibration.

Strictly keeps CSPMNet.py, cpamc/models.py, and all sealed v1-v11 / uda_v1-v4
artifacts untouched. Reuses sealed v4 roles/batches and sealed v10 scorer-independent
CausalBlindSpot1D checkpoints strictly read-only after SHA-256 verification.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .blindspot_denoiser import load_blindspot, blindspot_features
from .cdan_sfcp import prototype_labels
from .cspmnet_training import load_cspmnet, infer_cspmnet, train_cspmnet_source, train_cspmnet_phy_cdan
from .loading import RowStore
from .noise_calibration import quality_signature
from .phycal_conformal import (
    head_spec,
    select_head_inputs,
    kfold_base_splits,
    train_fold_head,
    predict_fold_rank_probs,
    pivotal_scores,
)
from .view_mixture import (
    fit_semigroup_simplex_weights,
    nested_oof_rps_recalibrate,
    fit_snr_quantile_oof,
    snr_adaptive_scores,
    v11_calibration_records,
)
from .rank_calibration import true_ranks, rank_to_class
from .scores import conformal_quantile
from .confidence_teachers import contexts
from .physical_probe_calibration import original_content_features, _assemble_source_views
from .view_mixture_calibration import _load_folds, _assemble_source_snr_q
from .source_training import state_hash
from .uda_factorial import source_labels
from .uda_shift_baselines import decode_threshold, threshold_record
from .uda_cdan_sfcp import load_npz
from .array_utils import array_hash
from .unlabeled_cdf import SourceReference, scores_from_logits, estimate_cdf, threshold_from_cdf
from .utils import load_config, read_json, atomic_json, atomic_npz, file_hash, fingerprint, digest, environment, log
from .wireless_probes import (
    CHANNEL_VIEWS,
    DEFAULT_PHASE_ANGLES,
    channel_view,
    id_keyed_noise_view,
    subspace_physics_features,
    classifier_probes,
)

CSPM_SCORERS: tuple[str, ...] = ('cspmnet_phy_cdan', 'cspmnet_source')
CSPM_HEADS: tuple[str, ...] = ('cf_v5feat', 'phy_full')
CSPM_BASELINES: tuple[str, ...] = ('source_lac', 'raw_soft', 'sfcp_independent')


def configuration(path: str = 'configs/cspmnet_phyadapt.yaml') -> dict:
    extra = load_config(path)
    v10_cfg = read_json(Path(extra['v10_root']) / 'protocol.json')['config']
    return dict(v10_cfg, **extra)


def snapshot(root: Path, cfg: dict) -> str:
    v10_root = Path(cfg['v10_root'])
    v4_root = Path(cfg['baseline_root'])
    assert read_json(v10_root / 'state.json')['status'] == 'complete'
    assert read_json(v4_root / 'state.json')['status'] == 'complete'
    assert tuple(cfg['scorers']) == CSPM_SCORERS
    assert tuple(cfg['heads']) == CSPM_HEADS
    assert cfg['primary_scorer'] == 'cspmnet_phy_cdan'
    assert cfg['primary_marginal_method'] == 'phy_full_simplex_pbdr_marginal'
    assert cfg['primary_conditional_method'] == 'phy_full_snr_adaptive'

    v10_proto = read_json(v10_root / 'protocol.json')
    for path, sha in v10_proto['implementation'].items():
        assert file_hash(Path(path)) == sha, f'Sealed v10 implementation changed: {path}'

    tracked = [
        'CSPMNet.py',
        'cpamc/models.py',
        'cpamc/cdan_sfcp.py',
        'cpamc/wireless_probes.py',
        'cpamc/blindspot_denoiser.py',
        'cpamc/phycal_conformal.py',
        'cpamc/view_mixture.py',
        'cpamc/cspmnet_training.py',
        'cpamc/cspmnet_phyadapt.py',
        'scripts/evaluate_cspmnet_phyadapt.py',
        'tests/test_cspmnet_phycal.py',
        'configs/cspmnet_phyadapt.yaml',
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
            v10_protocol_sha256=file_hash(v10_root / 'protocol.json'),
            v4_protocol_sha256=file_hash(v4_root / 'protocol.json'),
            environment=environment(),
            target_labels_used=False,
            primary_scorer=cfg['primary_scorer'],
            primary_marginal_method=cfg['primary_marginal_method'],
            primary_conditional_method=cfg['primary_conditional_method'],
            secondary_pivotal_method=cfg['secondary_pivotal_method'],
            architecture_files_frozen=True,
            reused_scorer_independent_blindspot=True,
        ))
    return identity


def prepare_cspm_dataset(dataset: str, cfg: dict, root: Path):
    """Verify exact v4 roles/adaptation/batches and original IQ waveforms, return unified RowStore."""
    v10_root = Path(cfg['v10_root'])
    base = Path(cfg['baseline_root']) / dataset
    prepared = Path(cfg['prepared_root']) / dataset
    manifest = read_json(prepared / 'manifest.json')
    for name, expected in manifest['files'].items():
        assert fingerprint(prepared / name) == expected
    if dataset == 'migou_mod':
        assert fingerprint(Path(cfg['migou_input'])) == manifest['input_fingerprint']

    prior_tgt = read_json(v10_root / dataset / 'inputs_verified.json')
    prior_src = read_json(v10_root / dataset / 'source_inputs_verified.json')
    roles = {d: load_npz(base / 'roles' / f'{d}.npz') for d in ('low', 'high')}
    adaptation = {d: load_npz(base / 'adaptation' / f'{d}.npz')['ids'] for d in ('low', 'high')}
    batches = {d: {b: load_npz(base / 'batches' / d / f'{b}.npz', ('ids', 'u', 't')) for b in cfg['seeds']} for d in ('low', 'high')}

    query = {}
    all_ids = []
    for d in ('low', 'high'):
        for k, values in roles[d].items():
            assert array_hash(values) == prior_tgt['source_role_hashes'][d][k]
            if k in ('train', 'validation', 'cp'):
                all_ids.append(values)
        assert array_hash(adaptation[d]) == prior_tgt['adaptation_hashes'][d]
        query[d] = np.unique(np.concatenate([adaptation[d]] + [b['ids'] for b in batches[d].values()]))
        assert np.isin(query[d], roles[d]['test']).all()
        for b in batches[d].values():
            assert not np.intersect1d(adaptation[d], b['ids']).size
        all_ids.append(query[d])

    store = RowStore(
        prepared / 'iq.npy',
        np.unique(np.concatenate(all_ids)),
        dict(cfg, loading=dict(cfg['loading'], mode='mmap')),
        dataset + ' CSPMNet fixed roles + original A/U/T',
    )
    assignments = {}
    for d, values in batches.items():
        for batch, b in values.items():
            entry = dict(
                ids_sha256=array_hash(b['ids']),
                u_sha256=array_hash(b['u']),
                t_sha256=array_hash(b['t']),
                waveform_sha256=hashlib.sha256(store.read(b['ids']).tobytes()).hexdigest(),
            )
            assert entry == prior_tgt['assignments'][f'{d}/{batch}']
            assignments[f'{d}/{batch}'] = entry

    cp_all_ids = np.unique(np.r_[roles['low']['cp'], roles['high']['cp']])
    assert array_hash(cp_all_ids) == prior_src['ids_sha256']
    assert array_hash(store.read(cp_all_ids)) == prior_src['waveform_sha256']

    for group in ('roles', 'adaptation', 'batches'):
        dest = root / dataset / group
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to((base / group).resolve(), target_is_directory=True)
    atomic_json(root / dataset / 'inputs_verified.json', dict(
        assignments=assignments,
        source_role_hashes=prior_tgt['source_role_hashes'],
        adaptation_hashes=prior_tgt['adaptation_hashes'],
        cp_ids_sha256=prior_src['ids_sha256'],
        cp_waveform_sha256=prior_src['waveform_sha256'],
        store=store.audit,
        target_labels_used=False,
        same_original_input_payload=True,
    ))
    return roles, adaptation, batches, query, store, len(manifest['classes'])


def cspm_baseline_records(
    scorer_name: str,
    src_clean_scores: np.ndarray,
    src_y: np.ndarray,
    src_ids: np.ndarray,
    u_logits: np.ndarray,
    u_scores: np.ndarray,
    sfcp_ind_u: np.ndarray,
    coverages: list[float],
) -> list[dict]:
    """Exact baseline calibration on CSPMNet: source_lac, raw_soft, sfcp_independent."""
    src_actual = src_clean_scores[np.arange(len(src_y)), src_y]
    ref = SourceReference(src_ids, src_clean_scores, src_y, np.ones(len(src_ids)))
    p_u = softmax(np.asarray(u_logits, dtype=np.float64), axis=1)
    # Note: estimate_cdf(..., adjust=False) ignores source_posteriors and uses p_u only.
    dummy_ps = np.full_like(src_clean_scores, 1.0 / float(src_clean_scores.shape[1]), dtype=np.float64)
    raw = estimate_cdf(u_scores, p_u, ref, dummy_ps, False)
    sfcp_s = u_scores[np.arange(len(u_scores)), np.asarray(sfcp_ind_u, dtype=np.int64)]

    records = []
    for nominal in coverages:
        thrs = dict(
            source_lac=conformal_quantile(src_actual, 1.0 - float(nominal)),
            raw_soft=threshold_from_cdf(raw, float(nominal), len(u_scores)),
            sfcp_independent=conformal_quantile(sfcp_s, 1.0 - float(nominal)),
        )
        for method in CSPM_BASELINES:
            records.append(dict(
                scorer=scorer_name,
                head='baseline',
                method=method,
                score_space='marginal',
                nominal=float(nominal),
                budget=0,
                **threshold_record(thrs[method]),
                diagnostics={},
            ))
    return records


def build_cspm_bundles(
    directory: Path,
    src_ckpt: Path,
    ind_ckpt: Path,
    phy_ckpt: Path,
    bs_ckpt: Path,
    cp_ids: np.ndarray,
    cp_iq: np.ndarray,
    cp_y: np.ndarray,
    a_ids: np.ndarray,
    query_ids: np.ndarray,
    query_iq: np.ndarray,
    classes: int,
    cfg: dict,
    identity: str,
    channel_seed: int,
) -> tuple[dict, dict, dict]:
    """Extract aligned 8-view source Cp + target A/query bundles & A-only pseudo-bank for both CSPMNet scorers."""
    src_path = directory / 'source_bundles.npz'
    tgt_path = directory / 'target_bundles.npz'
    meta_path = directory / 'bundles.json'
    if src_path.exists() and tgt_path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if meta['identity'] == identity and file_hash(src_path) == meta['source_sha256'] and file_hash(tgt_path) == meta['target_sha256']:
            return load_npz(src_path), load_npz(tgt_path), meta

    device = cfg['device']
    inf_b = int(cfg.get('inference_batch', 1024))
    bs_model = load_blindspot(bs_ckpt, device)
    src_model = load_cspmnet(src_ckpt, classes, device)
    ind_model = load_cspmnet(ind_ckpt, classes, device)
    phy_model = load_cspmnet(phy_ckpt, classes, device)
    hashes_before = (state_hash(src_model), state_hash(ind_model), state_hash(phy_model))

    # 1) Fit A-only prototypes & sfcp_independent labels BEFORE any bundle extraction (zero U/T leakage).
    ai = np.searchsorted(query_ids, a_ids)
    np.testing.assert_array_equal(query_ids[ai], a_ids)
    q_src_z, q_src_h = infer_cspmnet(src_model, query_iq, device, inf_b)
    q_ind_z, q_ind_h = infer_cspmnet(ind_model, query_iq, device, inf_b)
    q_phy_z, q_phy_h = infer_cspmnet(phy_model, query_iq, device, inf_b)

    sfcp_ind_labels, ind_centers = prototype_labels(q_ind_h[ai], q_src_z[ai], q_ind_h)
    _, src_centers = prototype_labels(q_src_h[ai], q_src_z[ai], q_src_h)
    _, phy_centers = prototype_labels(q_phy_h[ai], q_phy_z[ai], q_phy_h)

    eta_grid = tuple(float(e) for e in cfg['nrt_etas'])
    mc_draws = int(cfg['nrt_mc_draws'])
    probe_seed = int(cfg['probe_seed'])

    def src_score_fn(x_arr: np.ndarray) -> np.ndarray:
        z, _ = infer_cspmnet(src_model, x_arr, device, inf_b)
        return z

    def phy_score_fn(x_arr: np.ndarray) -> np.ndarray:
        z, _ = infer_cspmnet(phy_model, x_arr, device, inf_b)
        return z

    def extract_block(x_arr: np.ndarray, ids_arr: np.ndarray, pseed: int, precomp: dict | None = None) -> dict:
        q15 = quality_signature(x_arr)
        sub_f = subspace_physics_features(x_arr)
        bs_f = blindspot_features(bs_model, x_arr, device=device)

        if precomp is not None:
            pz, ph = precomp['phy_z'], precomp['phy_h']
            sz, sh = precomp['src_z'], precomp['src_h']
        else:
            pz, ph = infer_cspmnet(phy_model, x_arr, device, inf_b)
            sz, sh = infer_cspmnet(src_model, x_arr, device, inf_b)

        p_scores = scores_from_logits(pz)
        p_content = original_content_features(ph, pz, phy_centers, p_scores)
        p_ph, p_nrt = classifier_probes(x_arr, ids_arr, pz, phy_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, pseed)
        p_phys = np.concatenate((q15, sub_f, p_ph, p_nrt, bs_f), axis=1).astype(np.float32)

        s_scores = scores_from_logits(sz)
        s_content = original_content_features(sh, sz, src_centers, s_scores)
        s_ph, s_nrt = classifier_probes(x_arr, ids_arr, sz, src_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, pseed + 50000)
        s_phys = np.concatenate((q15, sub_f, s_ph, s_nrt, bs_f), axis=1).astype(np.float32)

        return dict(
            phy_logits=pz.astype(np.float32),
            phy_content=p_content,
            phy_phys=p_phys,
            src_logits=sz.astype(np.float32),
            src_content=s_content,
            src_phys=s_phys,
        )

    # 2) Extract 8 physical channel views of source Cp.
    src_views = []
    for v, spec in enumerate(CHANNEL_VIEWS):
        xv = channel_view(cp_iq, spec, channel_seed + v)
        if v == 0:
            np.testing.assert_array_equal(xv, cp_iq)
        src_views.append(extract_block(xv, cp_ids, probe_seed + v * 1000))

    src_bundle = dict(ids=cp_ids, labels=cp_y.astype(np.int64))
    for prefix, sc in (('cspmnet_phy_cdan', 'phy'), ('cspmnet_source', 'src')):
        logits_stack = np.stack([b[f'{sc}_logits'] for b in src_views], axis=0)
        scores_stack = np.stack([scores_from_logits(z) for z in logits_stack], axis=0)
        ranks_stack = np.stack([true_ranks(s, cp_y) for s in scores_stack], axis=0)
        src_bundle[f'{prefix}_logits'] = logits_stack
        src_bundle[f'{prefix}_scores'] = scores_stack.astype(np.float32)
        src_bundle[f'{prefix}_ranks'] = ranks_stack
        src_bundle[f'{prefix}_content'] = np.stack([b[f'{sc}_content'] for b in src_views], axis=0)
        src_bundle[f'{prefix}_phys'] = np.stack([b[f'{sc}_phys'] for b in src_views], axis=0)

    # 3) Extract clean target query pool (original untouched waveforms!).
    tgt_clean = extract_block(
        query_iq, query_ids, probe_seed + 900000,
        precomp=dict(phy_z=q_phy_z, phy_h=q_phy_h, src_z=q_src_z, src_h=q_src_h),
    )

    # 4) Extract Blackwell noisy counterparts strictly for independent target A (never U or T).
    a_iq = query_iq[ai]
    a_noisy_blocks = []
    for k_eta, eta in enumerate(cfg['blackwell_etas']):
        xa_noisy = id_keyed_noise_view(a_iq, a_ids, float(eta), probe_seed + 777000, k_eta + 1)
        a_noisy_blocks.append(extract_block(xa_noisy, a_ids, probe_seed + 800000 + k_eta * 1000))

    tgt_bundle = dict(
        ids=query_ids,
        a_ids=a_ids,
        a_indices=ai,
        sfcp_independent=sfcp_ind_labels.astype(np.int64),
        ind_centers=ind_centers.astype(np.float32),
        src_centers=src_centers.astype(np.float32),
        phy_centers=phy_centers.astype(np.float32),
    )
    for prefix, sc in (('cspmnet_phy_cdan', 'phy'), ('cspmnet_source', 'src')):
        tgt_bundle[f'{prefix}_logits'] = tgt_clean[f'{sc}_logits']
        tgt_bundle[f'{prefix}_content'] = tgt_clean[f'{sc}_content']
        tgt_bundle[f'{prefix}_phys'] = tgt_clean[f'{sc}_phys']
        tgt_bundle[f'{prefix}_a_noisy_content'] = np.stack([b[f'{sc}_content'] for b in a_noisy_blocks], axis=0)
        tgt_bundle[f'{prefix}_a_noisy_phys'] = np.stack([b[f'{sc}_phys'] for b in a_noisy_blocks], axis=0)

    assert hashes_before == (state_hash(src_model), state_hash(ind_model), state_hash(phy_model))
    del bs_model, src_model, ind_model, phy_model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    atomic_npz(src_path, **src_bundle)
    atomic_npz(tgt_path, **tgt_bundle)
    meta = dict(
        identity=identity,
        source_sha256=file_hash(src_path),
        target_sha256=file_hash(tgt_path),
        cspmnet_source_checkpoint=str(src_ckpt),
        cspmnet_source_sha256=file_hash(src_ckpt),
        cspmnet_ind_teacher_checkpoint=str(ind_ckpt),
        cspmnet_ind_teacher_sha256=file_hash(ind_ckpt),
        cspmnet_phy_cdan_checkpoint=str(phy_ckpt),
        cspmnet_phy_cdan_sha256=file_hash(phy_ckpt),
        blindspot_checkpoint=str(bs_ckpt),
        blindspot_sha256=file_hash(bs_ckpt),
        A_only_prototypes=True,
        target_labels_used=False,
    )
    atomic_json(meta_path, meta)
    return src_bundle, tgt_bundle, meta


def train_and_calibrate_cspm_scorer(
    scorer: str,
    directory: Path,
    src_bundle: dict,
    tgt_bundle: dict,
    folds: list[dict],
    cfg: dict,
    identity: str,
    base_seed: int,
) -> dict:
    """5-fold PhyCalRankHead + v11 Semigroup View-Simplex + nested RPS + SNR-Adaptive MLP for CSPM_HEADS."""
    cp_ids = src_bundle['ids']
    cp_y = src_bundle['labels']
    n_base = len(cp_ids)
    n_views = len(CHANNEL_VIEWS)
    classes = src_bundle[f'{scorer}_logits'].shape[-1]
    sc_dir = directory / scorer
    sc_dir.mkdir(parents=True, exist_ok=True)

    full_src_c = src_bundle[f'{scorer}_content']
    full_src_p = src_bundle[f'{scorer}_phys']
    full_src_s = src_bundle[f'{scorer}_scores'].astype(np.float64)
    full_src_r = src_bundle[f'{scorer}_ranks']

    ai = tgt_bundle['a_indices']
    full_tgt_c = tgt_bundle[f'{scorer}_content']
    full_tgt_p = tgt_bundle[f'{scorer}_phys']
    full_a_nc = tgt_bundle[f'{scorer}_a_noisy_content']
    full_a_np = tgt_bundle[f'{scorer}_a_noisy_phys']

    device = cfg['device']
    snr_gate = float(cfg['snr_gate_threshold'])
    em_iters = int(cfg['em_iters'])
    q_epochs = int(cfg['quantile_epochs'])
    q_lr = float(cfg['quantile_lr'])
    q_wd = float(cfg['quantile_weight_decay'])
    q_bs = int(cfg['quantile_batch'])
    coverages = [float(c) for c in cfg['coverages']]

    raw_oof_rp, raw_tgt_rp = {}, {}
    cal_oof_rp, cal_tgt_rp = {}, {}
    oof_snr_q, tgt_snr_q = {}, {}
    sx_weights, sx_diags, recal_diags, ckpts_meta = {}, {}, {}, {}

    for h_idx, head in enumerate(CSPM_HEADS):
        src_c, src_p = select_head_inputs(full_src_c, full_src_p, head)
        tgt_c, tgt_p = select_head_inputs(full_tgt_c, full_tgt_p, head)
        a_nc, a_np = select_head_inputs(full_a_nc, full_a_np, head)

        oof_h = np.empty((n_views, n_base, classes), dtype=np.float64)
        tgt_folds = []
        fold_ckpts = {}
        for fold in folds:
            k = fold['fold']
            fit_pos = np.searchsorted(cp_ids, fold['fit_ids'])
            sel_pos = np.searchsorted(cp_ids, fold['selection_ids'])
            oof_pos = np.searchsorted(cp_ids, fold['oof_ids'])
            fold_seed = base_seed + h_idx * 1000 + k * 10
            ckpt = train_fold_head(
                src_c[:, fit_pos], src_p[:, fit_pos], full_src_s[:, fit_pos], full_src_r[:, fit_pos],
                src_c[:, sel_pos], src_p[:, sel_pos], full_src_s[:, sel_pos], full_src_r[:, sel_pos],
                tgt_c[ai], tgt_p[ai], a_nc, a_np,
                cfg, sc_dir / 'heads' / head / f'fold_{k}', identity, fold_seed, head,
            )
            fold_ckpts[f'fold_{k}'] = dict(path=str(ckpt), sha256=file_hash(ckpt))
            oof_pred = predict_fold_rank_probs(ckpt, src_c[:, oof_pos].reshape(-1, src_c.shape[-1]), src_p[:, oof_pos].reshape(-1, src_p.shape[-1]), device)
            oof_h[:, oof_pos] = oof_pred.reshape(n_views, len(oof_pos), classes)
            tgt_folds.append(predict_fold_rank_probs(ckpt, tgt_c, tgt_p, device))

        raw_oof_rp[head] = oof_h
        raw_tgt_rp[head] = np.mean(tgt_folds, axis=0)
        ckpts_meta[head] = fold_ckpts

        # v11 Semigroup-Directed View-Simplex PB-DR
        w_sx, d_sx, _ = fit_semigroup_simplex_weights(
            full_src_p, full_tgt_p[ai], head=head,
            snr_gate_threshold=snr_gate, em_iters=em_iters,
            seed=base_seed + 500 + h_idx * 37, device=device,
        )
        sx_weights[head] = w_sx
        sx_diags[head] = d_sx

        # v11 Strictly Nested 5-Fold Pure-RPS Mixture-of-Views Recalibration
        c_oof, c_tgt, d_rec = nested_oof_rps_recalibrate(
            raw_oof_rp[head], raw_tgt_rp[head], full_src_s, full_src_r,
            full_src_p, full_tgt_p, cp_ids, folds, head=head,
            seed=base_seed + 600 + h_idx * 53, device=device,
        )
        cal_oof_rp[head] = c_oof
        cal_tgt_rp[head] = c_tgt
        recal_diags[head] = d_rec

        # v11 Class-Agnostic Signal-Physics SNR-Adaptive Pinball Quantile MLP
        oq, tq = fit_snr_quantile_oof(
            full_src_p, full_tgt_p, full_src_s, cp_y, cp_ids, folds,
            head=head, coverages=coverages,
            epochs=q_epochs, lr=q_lr, weight_decay=q_wd, batch_size=q_bs,
            seed=base_seed + 700 + h_idx * 71, device=device,
        )
        oof_snr_q[head] = oq
        tgt_snr_q[head] = tq

    return dict(
        raw_oof_rp=raw_oof_rp,
        raw_tgt_rp=raw_tgt_rp,
        cal_oof_rp=cal_oof_rp,
        cal_tgt_rp=cal_tgt_rp,
        oof_snr_q=oof_snr_q,
        tgt_snr_q=tgt_snr_q,
        sx_weights=sx_weights,
        sx_diags=sx_diags,
        recal_diags=recal_diags,
        checkpoints=ckpts_meta,
    )


def seal_cspm_context(
    directory: Path,
    src_bundle: dict,
    tgt_bundle: dict,
    folds: list[dict],
    scorer_outputs: dict,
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

    cp_ids = src_bundle['ids']
    cp_y = src_bundle['labels']
    n_base = len(cp_ids)
    piv_seed = int(cfg['pivotal_seed'])
    cov_list = [float(c) for c in cfg['coverages']]
    files_to_hash = [directory / 'bundles.json', directory / 'source_bundles.npz', directory / 'target_bundles.npz']
    all_checkpoints = {}

    for scorer in CSPM_SCORERS:
        sc_dir = directory / scorer
        out = scorer_outputs[scorer]
        all_checkpoints[scorer] = out['checkpoints']
        raw_oof_rp, raw_tgt_rp = out['raw_oof_rp'], out['raw_tgt_rp']
        cal_oof_rp, cal_tgt_rp = out['cal_oof_rp'], out['cal_tgt_rp']
        oof_snr_q, tgt_snr_q = out['oof_snr_q'], out['tgt_snr_q']
        sx_w, sx_diag = out['sx_weights'], out['sx_diags']

        src_scores_all = src_bundle[f'{scorer}_scores'].astype(np.float64)
        tgt_logits_all = tgt_bundle[f'{scorer}_logits']
        classes = tgt_logits_all.shape[-1]

        oof_raw_clean_q = {h: rank_to_class(raw_oof_rp[h][0], src_scores_all[0]) for h in CSPM_HEADS}
        src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq = {}, {}, {}, {}, {}
        for h in CSPM_HEADS:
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
            raw_oof_rank_posteriors=np.stack([raw_oof_rp[h] for h in CSPM_HEADS], axis=0),
            cal_oof_rank_posteriors=np.stack([cal_oof_rp[h] for h in CSPM_HEADS], axis=0),
            oof_snr_quantiles=np.stack([oof_snr_q[h] for h in CSPM_HEADS], axis=0),
            **{f'simplex_weights_{h}': sx_w[h] for h in CSPM_HEADS},
        )
        sx_path = sc_dir / 'simplex_diagnostics.json'
        atomic_json(sx_path, dict(scorer=scorer, diagnostics=sx_diag, recalibration=out['recal_diags']))
        files_to_hash.extend((cal_path, sx_path))

        # 1) Honest non-circular 1024-frame OOF source audit across 5 views.
        audit_records, audit_masks = [], []
        for fold in folds:
            k = int(fold['fold'])
            q_pos = np.searchsorted(cp_ids, fold['oof_ids'])
            r_pos = np.setdiff1d(np.arange(n_base), q_pos)
            r_ids = cp_ids[r_pos]
            r_y = cp_y[r_pos]
            r_clean_s = src_scores_all[0, r_pos]
            r_raw_clean_q = {h: rank_to_class(raw_oof_rp[h][0, r_pos], r_clean_s) for h in CSPM_HEADS}
            r_all_s, r_all_y, r_all_id, r_all_q, r_all_sq, r_sx_w, r_sx_d = {}, {}, {}, {}, {}, {}, {}
            for h in CSPM_HEADS:
                allowed = head_spec(h)['allowed_views']
                n_al = len(allowed)
                r_all_s[h] = np.concatenate([src_scores_all[v, r_pos] for v in allowed], axis=0)
                r_all_y[h] = np.tile(r_y, n_al)
                r_all_id[h] = np.tile(r_ids, n_al)
                r_all_q[h] = np.concatenate([rank_to_class(cal_oof_rp[h][v, r_pos], src_scores_all[v, r_pos]) for v in allowed], axis=0)
                r_all_sq[h] = np.concatenate([oof_snr_q[h][:, v, r_pos] for v in allowed], axis=1)
                keep = np.concatenate([v * n_base + r_pos for v in range(n_al)])
                rw = sx_w[h][keep]
                r_sx_w[h] = rw / max(float(rw.sum()), 1e-18)
                r_sx_d[h] = {**sx_diag[h], 'n_views': n_al}

            for v in (0, 3, 5, 6, 7):
                sv_q = src_scores_all[v, q_pos]
                qv_raw = {h: rank_to_class(raw_oof_rp[h][v, q_pos], sv_q) for h in CSPM_HEADS}
                qv_cal = {h: rank_to_class(cal_oof_rp[h][v, q_pos], sv_q) for h in CSPM_HEADS}
                qv_snr = {h: oof_snr_q[h][:, v, q_pos] for h in CSPM_HEADS}
                recs, _ = v11_calibration_records(
                    scorer, sv_q, cp_ids[q_pos], qv_raw, qv_cal, qv_snr,
                    r_clean_s, r_y, r_ids, r_raw_clean_q,
                    r_all_s, r_all_y, r_all_id, r_all_q, r_all_sq,
                    r_sx_w, r_sx_d, cov_list, piv_seed + 1000 * v,
                    heads=CSPM_HEADS,
                )
                r_actual = r_clean_s[np.arange(len(r_y)), r_y]
                recs += [
                    dict(scorer=scorer, head='baseline', method='source_cal_lac', score_space='marginal',
                         nominal=n, budget=0, **threshold_record(conformal_quantile(r_actual, 1.0 - n)), diagnostics={})
                    for n in cov_list
                ]
                for rec in recs:
                    audit_records.append(dict(fold=k, view=v, view_name=CHANNEL_VIEWS[v]['name'], **rec))
                    sp = rec['score_space']
                    if sp == 'pivotal':
                        audit_masks.append(pivotal_scores(sv_q, qv_cal[rec['head']], cp_ids[q_pos], piv_seed + 1000 * v) <= decode_threshold(rec))
                    elif sp == 'snr_adaptive':
                        ci = cov_list.index(float(rec['nominal']))
                        audit_masks.append(snr_adaptive_scores(sv_q, qv_snr[rec['head']][ci]) <= decode_threshold(rec))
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
        for batch, assigned in batches.items():
            ids, u, t = assigned['ids'], assigned['u'], assigned['t']
            pos = np.searchsorted(tgt_bundle['ids'], ids)
            np.testing.assert_array_equal(tgt_bundle['ids'][pos], ids)
            z = tgt_logits_all[pos]
            s = scores_from_logits(z)
            sfcp_ind_batch = tgt_bundle['sfcp_independent'][pos]

            base_recs = cspm_baseline_records(
                scorer, src_scores_all[0], cp_y, cp_ids, z[u], s[u], sfcp_ind_batch[u], cov_list,
            )
            base_masks = [s[t] <= decode_threshold(r) for r in base_recs]

            q_raw_rank = np.stack([raw_tgt_rp[h][pos] for h in CSPM_HEADS], axis=0)
            q_cal_rank = np.stack([cal_tgt_rp[h][pos] for h in CSPM_HEADS], axis=0)
            q_snr_batch = np.stack([tgt_snr_q[h][:, pos] for h in CSPM_HEADS], axis=0)

            q_raw_cls = {h: rank_to_class(q_raw_rank[j], s) for j, h in enumerate(CSPM_HEADS)}
            q_cal_cls = {h: rank_to_class(q_cal_rank[j], s) for j, h in enumerate(CSPM_HEADS)}
            q_snr_u = {h: q_snr_batch[j][:, u] for j, h in enumerate(CSPM_HEADS)}
            q_snr_t = {h: q_snr_batch[j][:, t] for j, h in enumerate(CSPM_HEADS)}

            v11_recs, _ = v11_calibration_records(
                scorer, s[u], ids[u],
                {h: q_raw_cls[h][u] for h in CSPM_HEADS},
                {h: q_cal_cls[h][u] for h in CSPM_HEADS},
                q_snr_u,
                src_scores_all[0], cp_y, cp_ids, oof_raw_clean_q,
                src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                sx_w, sx_diag, cov_list, piv_seed,
                heads=CSPM_HEADS,
            )
            v11_masks = []
            for rec in v11_recs:
                sp = rec['score_space']
                if sp == 'pivotal':
                    v11_masks.append(pivotal_scores(s[t], q_cal_cls[rec['head']][t], ids[t], piv_seed) <= decode_threshold(rec))
                elif sp == 'snr_adaptive':
                    ci = cov_list.index(float(rec['nominal']))
                    v11_masks.append(snr_adaptive_scores(s[t], q_snr_t[rec['head']][ci]) <= decode_threshold(rec))
                else:
                    v11_masks.append(s[t] <= decode_threshold(rec))

            records = base_recs + v11_recs
            masks = np.stack(base_masks + v11_masks, axis=0)
            dest = sc_dir / 'predictions' / f'{batch}.npz'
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
            atomic_json(dest.with_suffix('.json'), dict(records=records, target_labels_used=False, audit_labels_used=False))
            files_to_hash.extend((dest, dest.with_suffix('.json')))

        for h in CSPM_HEADS:
            for fold in folds:
                files_to_hash.append(sc_dir / 'heads' / h / f'fold_{fold["fold"]}' / 'training.json')

    atomic_json(directory / 'sealed.json', dict(
        identity=identity,
        hashes={str(p.relative_to(directory)): file_hash(p) for p in files_to_hash},
        checkpoints=all_checkpoints,
        dependencies=dependencies,
        target_labels_used=False,
        audit_labels_used_for_fitting=False,
    ))


def run(cfg: dict, predict_only: bool = False, verify_only: bool = False) -> Path:
    root = Path(cfg['artifact_root'])
    root.mkdir(parents=True, exist_ok=True)
    v10_root = Path(cfg['v10_root'])

    with (root / 'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = snapshot(root, cfg)
        torch.set_num_threads(int(cfg['threads']))
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        if not (root / 'predictions_sealed.json').exists():
            v10_seals = read_json(v10_root / 'predictions_sealed.json')['hashes']

            for dataset in cfg['datasets']:
                di = ('rml22', 'migou_mod').index(dataset)
                atomic_json(root / 'state.json', dict(status='input_loading', dataset=dataset))
                roles, adaptation, batches, query_map, store, classes = prepare_cspm_dataset(dataset, cfg, root)
                prepared = Path(cfg['prepared_root']) / dataset

                for seed in cfg['training_seeds']:
                    for source in cfg['sources']:
                        base = root / f'seed_{seed}' / dataset / source
                        base.mkdir(parents=True, exist_ok=True)
                        role = roles[source]
                        train_x = store.read(role['train'])
                        val_x = store.read(role['validation'])
                        cp_ids = role['cp']
                        cp_iq = store.read(cp_ids)
                        train_y = source_labels(prepared, role['train'])
                        val_y = source_labels(prepared, role['validation'])
                        cp_y = source_labels(prepared, cp_ids)
                        role_hashes = {k: array_hash(role[k]) for k in ('train', 'validation', 'cp')}

                        # 1) Train clean cspmnet_source & independent cspmnet_ind_teacher (once per seed/dataset/source).
                        atomic_json(root / 'state.json', dict(status='cspmnet_source_training', dataset=dataset, training_seed=seed, source=source))
                        src_ckpt = train_cspmnet_source(
                            train_x, train_y, val_x, val_y, cfg,
                            base / 'cspmnet_source_model', identity, int(seed), classes, role_hashes,
                        )
                        atomic_json(root / 'state.json', dict(status='cspmnet_teacher_training', dataset=dataset, training_seed=seed, source=source))
                        ind_ckpt = train_cspmnet_source(
                            train_x, train_y, val_x, val_y, cfg,
                            base / 'cspmnet_ind_teacher', identity, int(seed) + int(cfg['cspmnet_teacher_seed_offset']), classes, role_hashes,
                        )

                        # 2) K-fold source Cp split (strictly matches v10 when n_folds == 5).
                        folds = kfold_base_splits(cp_ids, int(cfg['n_folds']), int(cfg['kfold_seed']) + di * 100 + 10 * (source == 'high'))
                        if int(cfg['n_folds']) == 5:
                            v10_folds = _load_folds(v10_root / f'seed_{seed}' / dataset / source / 'kfold_ids.npz', 5)
                            for f_new, f_old in zip(folds, v10_folds):
                                for key in ('fit_ids', 'selection_ids', 'oof_ids'):
                                    np.testing.assert_array_equal(f_new[key], f_old[key])
                        fold_path = base / 'kfold_ids.npz'
                        fold_payload = {f'fold_{f["fold"]}_{k}': f[k] for f in folds for k in ('fit_ids', 'selection_ids', 'oof_ids')}
                        atomic_npz(fold_path, **fold_payload)

                        for target in cfg['targets']:
                            directory = base / target
                            directory.mkdir(parents=True, exist_ok=True)
                            rel = Path(f'seed_{seed}') / dataset / source / target
                            v10_seal_path = v10_root / rel / 'sealed.json'
                            assert file_hash(v10_seal_path) == v10_seals[str((rel / 'sealed.json'))]
                            v10_seal = read_json(v10_seal_path)
                            bs_ckpt = v10_root / rel / 'blindspot' / 'best.pt'
                            expected_bs_sha = v10_seal['dependencies'].get(str(bs_ckpt)) or v10_seal['dependencies'][str(bs_ckpt.resolve())]
                            assert file_hash(bs_ckpt) == expected_bs_sha

                            q_ids = query_map[target]
                            q_iq = store.read(q_ids)
                            a_ids = adaptation[target]
                            a_iq = store.read(a_ids)

                            # 3) Train physics-aware cspmnet_phy_cdan (warm-started from cspmnet_source, A-only CDAN).
                            atomic_json(root / 'state.json', dict(status='cspmnet_phy_cdan_training', dataset=dataset, training_seed=seed, source=source, target=target))
                            adapt_seed = int(seed) + 200000 + di * 1000 + 100 * (source == 'high') + 10 * (target == 'high')
                            phy_ckpt = train_cspmnet_phy_cdan(
                                train_x, train_y, val_x, val_y, a_iq, src_ckpt, cfg,
                                directory / 'cspmnet_phy_cdan_model', identity, adapt_seed, classes,
                                dict(**role_hashes, A=array_hash(a_ids)),
                            )

                            # 4) Extract aligned 8-view source + target A/query physical probe bundles for both scorers.
                            atomic_json(root / 'state.json', dict(status='cspmnet_probe_extraction', dataset=dataset, training_seed=seed, source=source, target=target))
                            ch_seed = int(cfg['channel_view_seed']) + di * 10000 + 1000 * (source == 'high') + 100 * (target == 'high') + int(seed)
                            src_bundle, tgt_bundle, _ = build_cspm_bundles(
                                directory, src_ckpt, ind_ckpt, phy_ckpt, bs_ckpt,
                                cp_ids, cp_iq, cp_y, a_ids, q_ids, q_iq,
                                classes, cfg, identity, ch_seed,
                            )

                            # 5) 5-fold PhyCalRankHead + v11 Semigroup View-Simplex + nested RPS + SNR-Adaptive MLP.
                            scorer_outputs = {}
                            for sc_idx, scorer in enumerate(CSPM_SCORERS):
                                atomic_json(root / 'state.json', dict(status='cspmnet_phycal_calibration', scorer=scorer, dataset=dataset, training_seed=seed, source=source, target=target))
                                sc_seed = int(seed) + int(cfg['cspmnet_head_seed_offset']) + sc_idx * 50000 + di * 1000 + 100 * (source == 'high') + 10 * (target == 'high')
                                scorer_outputs[scorer] = train_and_calibrate_cspm_scorer(
                                    scorer, directory, src_bundle, tgt_bundle, folds, cfg, identity, sc_seed,
                                )

                            deps = {
                                str(fold_path): file_hash(fold_path),
                                str(src_ckpt): file_hash(src_ckpt),
                                str(ind_ckpt): file_hash(ind_ckpt),
                                str(phy_ckpt): file_hash(phy_ckpt),
                                str(bs_ckpt): file_hash(bs_ckpt),
                            }
                            seal_cspm_context(
                                directory, src_bundle, tgt_bundle, folds, scorer_outputs,
                                batches[target], cfg, identity, deps,
                            )
                            log(f'Phase 4 CSPMNet PhyCal-CP sealed: {dataset}, seed={seed}, {source}->{target}')

                del store

            seals = {str((d / 'sealed.json').relative_to(root)): file_hash(d / 'sealed.json') for *_, d in contexts(root, cfg)}
            atomic_json(root / 'predictions_sealed.json', dict(
                identity=identity,
                hashes=seals,
                contexts=len(seals),
                scorers=list(CSPM_SCORERS),
                heads=list(CSPM_HEADS),
                primary_scorer=cfg['primary_scorer'],
                primary_marginal_method=cfg['primary_marginal_method'],
                primary_conditional_method=cfg['primary_conditional_method'],
                secondary_pivotal_method=cfg['secondary_pivotal_method'],
                target_labels_used=False,
            ))
            atomic_json(root / 'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))

        if verify_only:
            from scripts.evaluate_cspmnet_phyadapt import verify_predictions
            verify_predictions(root, cfg)
            log(f'Phase 4 label-free replay verification passed: {root / "validation.json"}')
            return root
        if not predict_only:
            from scripts.evaluate_cspmnet_phyadapt import evaluate
            evaluate(root, cfg)
    return root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/cspmnet_phyadapt.yaml')
    parser.add_argument('--predict-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    cfg = configuration(args.config)
    with threadpool_limits(limits=int(cfg['threads'])):
        run(cfg, predict_only=args.predict_only, verify_only=args.verify_only)


if __name__ == '__main__':
    main()
