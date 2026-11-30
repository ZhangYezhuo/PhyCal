"""PhyCal-CP (closed-set v10): wireless physical probes, J-invariant blind-spot
decomposition, 5-fold cross-fitted Blackwell-monotone rank heads, low-dim PB-DR,
and dual marginal (-log p) + SNR-pivotal conditional conformal calibration.

Sealed parent artifacts (v1-v9, UDA v1-v4) remain strictly read-only.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax, softmax
from threadpoolctl import threadpool_limits

from .blindspot_denoiser import train_blindspot, blindspot_features
from .cdan_training import infer_array
from .loading import RowStore
from .noise_calibration import quality_signature, teacher_features
from .phycal_conformal import (
    HEADS,
    head_spec,
    select_head_inputs,
    kfold_base_splits,
    train_fold_head,
    predict_fold_rank_probs,
    fit_physical_weights,
    pivotal_scores,
    phycal_calibration_records,
)
from .quality_adaptation import QualityTeacher
from .rank_calibration import rank_features, true_ranks, rank_to_class
from .scores import conformal_quantile
from .confidence_teachers import contexts
from .confidence_adapters import prepare_targets
from .adapted_scoring import SCORERS as V7_SCORERS
from .source_training import state_hash
from .uda_initial import load_model
from .uda_factorial import source_labels
from .uda_shift_baselines import decode_threshold, threshold_record
from .uda_cdan_sfcp import load_npz, parent_evidence, take
from .array_utils import array_hash
from .unlabeled_cdf import scores_from_logits
from .utils import load_config, read_json, atomic_json, atomic_npz, file_hash, digest, environment, log
from .wireless_probes import (
    CHANNEL_VIEWS,
    DEFAULT_PHASE_ANGLES,
    channel_view,
    id_keyed_noise_view,
    subspace_physics_features,
    classifier_probes,
)

SCORERS: tuple[str, ...] = ('split_cdan', 'original')


def configuration(path: str = 'configs/physical_probe_calibration.yaml') -> dict:
    extra = load_config(path)
    parent_cfg = read_json(Path(extra['previous_root']) / 'protocol.json')['config']
    return dict(parent_cfg, **extra)


def snapshot(root: Path, cfg: dict) -> str:
    parent = Path(cfg['previous_root'])
    assert read_json(parent / 'state.json')['status'] == 'complete'
    assert tuple(cfg['scorers']) == SCORERS
    assert tuple(cfg['heads']) == HEADS
    assert cfg['primary_scorer'] == 'split_cdan'
    assert cfg['primary_marginal_method'] == 'phy_full_pbdr_marginal'
    assert cfg['primary_conditional_method'] == 'phy_full_pbdr_pivotal'

    prior = read_json(parent / 'protocol.json')
    for path, sha in prior['implementation'].items():
        assert file_hash(Path(path)) == sha, f'Sealed parent implementation changed: {path}'

    new_paths = [
        'cpamc/wireless_probes.py',
        'cpamc/blindspot_denoiser.py',
        'cpamc/phycal_conformal.py',
        'cpamc/physical_probe_calibration.py',
        'scripts/evaluate_physical_probe_calibration.py',
        'tests/test_phycal_conformal.py',
        'configs/physical_probe_calibration.yaml',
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
            previous_protocol_sha256=file_hash(parent / 'protocol.json'),
            environment=environment(),
            target_labels_used=False,
            primary_scorer=cfg['primary_scorer'],
            primary_marginal_method=cfg['primary_marginal_method'],
            primary_conditional_method=cfg['primary_conditional_method'],
            source_roles=f'{cfg["n_folds"]}-fold out-of-fold cross-fitting on full 1024 source Cp; fixed AMC scorers',
        ))
    return identity


def verify_parent_context(parent: Path, rel: Path, global_hashes: dict) -> dict:
    directory = parent / rel
    assert file_hash(directory / 'sealed.json') == global_hashes[str((rel / 'sealed.json'))]
    seal = read_json(directory / 'sealed.json')
    for name, sha in seal['hashes'].items():
        assert file_hash(directory / name) == sha
    return seal


def _infer_fast(model: torch.nn.Module, x: np.ndarray, device: str, batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    from .uda_initial import forward
    model.eval()
    zs, hs = [], []
    with torch.inference_mode():
        for offset in range(0, len(x), batch_size):
            tensor = torch.from_numpy(np.ascontiguousarray(x[offset:offset + batch_size])).to(device)
            z, h = forward(model, tensor)
            zs.append(z.cpu().numpy())
            hs.append(h.cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(hs, axis=0)


def _load_split_adapter(checkpoint: Path, device: str) -> tuple[QualityTeacher, np.ndarray, np.ndarray]:
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = QualityTeacher(
        saved['dimensions'], saved['classes'],
        saved['content_hidden'], saved['quality_hidden'], saved['split'],
    ).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    return model, np.asarray(saved['mean'], dtype=np.float32), np.asarray(saved['scale'], dtype=np.float32)


def _split_adapter_forward(model: QualityTeacher, mean: np.ndarray, scale: np.ndarray, raw: np.ndarray, device: str) -> np.ndarray:
    xn = ((np.asarray(raw, dtype=np.float32) - mean) / scale).astype(np.float32)
    out = []
    with torch.inference_mode():
        for offset in range(0, len(xn), 4096):
            out.append(model(torch.as_tensor(xn[offset:offset + 4096], device=device)).cpu().numpy())
    z = np.concatenate(out, axis=0)
    if not np.isfinite(z).all():
        raise FloatingPointError('Nonfinite split_cdan logits')
    return z


def original_content_features(embedding: np.ndarray, logits: np.ndarray, shared_centers: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """22-d class-permutation-invariant sorted evidence using ONLY frozen original ResNet18."""
    h = np.asarray(embedding, dtype=np.float64)
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    c = np.asarray(shared_centers, dtype=np.float64)
    c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    cos = h @ c.T
    logp = np.clip(-np.asarray(scores, dtype=np.float64), -30.0, 0.0)
    order = np.argsort(scores, axis=1, kind='stable')
    return np.concatenate((
        np.take_along_axis(logp, order, axis=1),
        np.take_along_axis(cos, order, axis=1),
    ), axis=1).astype(np.float32)


def build_context_bundles(
    directory: Path,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    cp_ids: np.ndarray,
    cp_iq: np.ndarray,
    cp_y: np.ndarray,
    a_ids: np.ndarray,
    query_ids: np.ndarray,
    query_iq: np.ndarray,
    blindspot_ckpt: Path,
    cfg: dict,
    identity: str,
    channel_seed: int,
) -> tuple[dict, dict, dict]:
    """Extract and cache aligned source 8-view, target A Blackwell, and target query bundles for both scorers."""
    src_path = directory / 'source_bundles.npz'
    tgt_path = directory / 'target_bundles.npz'
    meta_path = directory / 'bundles.json'
    if src_path.exists() and tgt_path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if meta['identity'] == identity and file_hash(src_path) == meta['source_sha256'] and file_hash(tgt_path) == meta['target_sha256']:
            return load_npz(src_path), load_npz(tgt_path), meta

    rel = Path(f'seed_{seed}') / dataset / source / target
    oldbase = Path(cfg['baseline_root']) / f'seed_{seed}' / dataset / source
    v6_dir = Path(cfg['v6_root']) / rel
    v7_dir = Path(cfg['v7_root']) / rel
    v8_dir = Path(cfg['v8_root']) / rel
    v4_orig_dir = oldbase / 'original' / target

    # Load frozen checkpoints & prototypes (strictly verified against sealed parents).
    v4_orig_seal = read_json(v4_orig_dir / 'sealed.json')
    orig_ckpt = Path(v4_orig_seal['checkpoints']['student'])
    assert file_hash(orig_ckpt) == v4_orig_seal['checkpoints']['student_sha256']

    teacher_ckpt = oldbase / 'teacher' / 'best.pt'
    assert file_hash(teacher_ckpt) == read_json(oldbase / 'teacher' / 'training.json')['best_sha256']
    cdan_ckpt = oldbase / 'cdan' / target / 'best.pt'
    assert file_hash(cdan_ckpt) == read_json(oldbase / 'cdan' / target / 'training.json')['best_sha256']
    split_ckpt = v6_dir / 'heads' / 'split_cdan' / 'best.pt'
    assert file_hash(split_ckpt) == read_json(v6_dir / 'sealed.json')['head_checkpoints']['split_cdan']['sha256']

    bank_path = oldbase / 'pseudo' / target / 'bank.npz'
    assert file_hash(bank_path) == read_json(bank_path.with_suffix('.json'))['sha256']
    bank = load_npz(bank_path, ('independent_centers', 'shared_centers'))
    ind_centers = bank['independent_centers']
    orig_centers = bank['shared_centers']

    # Reference sealed clean logits for strict consistency verification.
    v7_src_ref = load_npz(v7_dir / 'source_reference.npz')
    np.testing.assert_array_equal(v7_src_ref['ids'], cp_ids)
    sealed_split_cp_logits = v7_src_ref['logits'][V7_SCORERS.index('split_cdan')]
    v8_tgt_ref = load_npz(v8_dir / 'target_features.npz')
    sealed_split_tgt_logits = take(v8_tgt_ref, query_ids, 'logits')

    orig_ev, _ = parent_evidence(Path(cfg['parent_root']) / f'seed_{seed}' / dataset / source / 'original' / target)
    sealed_orig_cp_logits = take(orig_ev, cp_ids, 'logits')
    sealed_orig_tgt_logits = take(orig_ev, query_ids, 'logits')
    classes = sealed_orig_cp_logits.shape[1]

    device = cfg['device']
    from .blindspot_denoiser import load_blindspot
    bs_model = load_blindspot(blindspot_ckpt, device)
    orig_model = load_model(orig_ckpt, classes, cfg)
    teacher_model = load_model(teacher_ckpt, classes, cfg)
    cdan_model = load_model(cdan_ckpt, classes, cfg)
    split_model, split_mean, split_scale = _load_split_adapter(split_ckpt, device)
    hashes_before = (state_hash(orig_model), state_hash(teacher_model), state_hash(cdan_model), state_hash(split_model))

    def orig_score_fn(x_arr: np.ndarray) -> np.ndarray:
        z, _ = _infer_fast(orig_model, x_arr, device)
        return z

    def split_eval_full(x_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tz, th = _infer_fast(teacher_model, x_arr, device)
        cz, _ = _infer_fast(cdan_model, x_arr, device)
        qual = quality_signature(x_arr)
        raw48 = teacher_features(th, tz, cz, ind_centers, qual)
        sz = _split_adapter_forward(split_model, split_mean, split_scale, raw48, device)
        return sz, raw48, qual

    def split_score_fn(x_arr: np.ndarray) -> np.ndarray:
        sz, _, _ = split_eval_full(x_arr)
        return sz

    eta_grid = tuple(float(e) for e in cfg['nrt_etas'])
    mc_draws = int(cfg['nrt_mc_draws'])
    probe_seed = int(cfg['probe_seed'])

    def extract_block(x_arr: np.ndarray, ids_arr: np.ndarray, pseed: int) -> dict:
        # 1) Scorer-independent wireless signal physics: v5_quality (15), subspace (9), blindspot (6).
        sub_f = subspace_physics_features(x_arr)
        bs_f = blindspot_features(bs_model, x_arr, device=device)

        # 2) split_cdan scorer + probes.
        sp_z, raw48, q15 = split_eval_full(x_arr)
        sp_scores = scores_from_logits(sp_z)
        sp_content = rank_features(raw48, sp_scores)[:, :-len(q15[0])]  # 44-d sorted evidence
        sp_ph, sp_nrt = classifier_probes(x_arr, ids_arr, sp_z, split_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, pseed)
        sp_phys = np.concatenate((q15, sub_f, sp_ph, sp_nrt, bs_f), axis=1).astype(np.float32)

        # 3) original ResNet18 scorer + probes (strictly no CDAN/teacher input).
        or_z, or_h = _infer_fast(orig_model, x_arr, device)
        or_scores = scores_from_logits(or_z)
        or_content = original_content_features(or_h, or_z, orig_centers, or_scores)
        or_ph, or_nrt = classifier_probes(x_arr, ids_arr, or_z, orig_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, pseed + 50000)
        or_phys = np.concatenate((q15, sub_f, or_ph, or_nrt, bs_f), axis=1).astype(np.float32)

        return dict(
            split_logits=sp_z.astype(np.float32),
            split_content=sp_content,
            split_phys=sp_phys,
            orig_logits=or_z.astype(np.float32),
            orig_content=or_content,
            orig_phys=or_phys,
        )

    # Extract 8 physical channel views of source Cp.
    src_views = []
    max_clean_diffs = {}
    for v, spec in enumerate(CHANNEL_VIEWS):
        xv = channel_view(cp_iq, spec, channel_seed + v)
        if v == 0:
            np.testing.assert_array_equal(xv, cp_iq)
        blk = extract_block(xv, cp_ids, probe_seed + v * 1000)
        if v == 0:
            max_clean_diffs['source_split_max_diff'] = float(np.max(np.abs(blk['split_logits'] - sealed_split_cp_logits)))
            max_clean_diffs['source_orig_max_diff'] = float(np.max(np.abs(blk['orig_logits'] - sealed_orig_cp_logits)))
            np.testing.assert_allclose(blk['split_logits'], sealed_split_cp_logits, atol=1e-3, rtol=1e-3)
            np.testing.assert_allclose(blk['orig_logits'], sealed_orig_cp_logits, atol=1e-3, rtol=1e-3)
            blk['split_logits'] = sealed_split_cp_logits.astype(np.float32)
            blk['orig_logits'] = sealed_orig_cp_logits.astype(np.float32)
        src_views.append(blk)

    src_bundle = dict(ids=cp_ids, labels=cp_y.astype(np.int64))
    for prefix, sc in (('split_cdan', 'split'), ('original', 'orig')):
        logits_stack = np.stack([b[f'{sc}_logits'] for b in src_views], axis=0)
        scores_stack = np.stack([scores_from_logits(z) for z in logits_stack], axis=0)
        ranks_stack = np.stack([true_ranks(s, cp_y) for s in scores_stack], axis=0)
        src_bundle[f'{prefix}_logits'] = logits_stack
        src_bundle[f'{prefix}_scores'] = scores_stack.astype(np.float32)
        src_bundle[f'{prefix}_ranks'] = ranks_stack
        src_bundle[f'{prefix}_content'] = np.stack([b[f'{sc}_content'] for b in src_views], axis=0)
        src_bundle[f'{prefix}_phys'] = np.stack([b[f'{sc}_phys'] for b in src_views], axis=0)

    # Extract clean target query pool (A U batches) — original untouched waveforms!
    tgt_clean = extract_block(query_iq, query_ids, probe_seed + 900000)
    max_clean_diffs['target_split_max_diff'] = float(np.max(np.abs(tgt_clean['split_logits'] - sealed_split_tgt_logits)))
    max_clean_diffs['target_orig_max_diff'] = float(np.max(np.abs(tgt_clean['orig_logits'] - sealed_orig_tgt_logits)))
    np.testing.assert_allclose(tgt_clean['split_logits'], sealed_split_tgt_logits, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(tgt_clean['orig_logits'], sealed_orig_tgt_logits, atol=1e-3, rtol=1e-3)
    tgt_clean['split_logits'] = sealed_split_tgt_logits.astype(np.float32)
    tgt_clean['orig_logits'] = sealed_orig_tgt_logits.astype(np.float32)

    # Extract Blackwell noisy counterparts strictly for independent target A (never U or T).
    ai = np.searchsorted(query_ids, a_ids)
    np.testing.assert_array_equal(query_ids[ai], a_ids)
    a_iq = query_iq[ai]
    a_noisy_blocks = []
    for k_eta, eta in enumerate(cfg['blackwell_etas']):
        xa_noisy = id_keyed_noise_view(a_iq, a_ids, float(eta), probe_seed + 777000, k_eta + 1)
        a_noisy_blocks.append(extract_block(xa_noisy, a_ids, probe_seed + 800000 + k_eta * 1000))

    tgt_bundle = dict(ids=query_ids, a_ids=a_ids, a_indices=ai)
    for prefix, sc in (('split_cdan', 'split'), ('original', 'orig')):
        tgt_bundle[f'{prefix}_logits'] = tgt_clean[f'{sc}_logits']
        tgt_bundle[f'{prefix}_content'] = tgt_clean[f'{sc}_content']
        tgt_bundle[f'{prefix}_phys'] = tgt_clean[f'{sc}_phys']
        tgt_bundle[f'{prefix}_a_noisy_content'] = np.stack([b[f'{sc}_content'] for b in a_noisy_blocks], axis=0)
        tgt_bundle[f'{prefix}_a_noisy_phys'] = np.stack([b[f'{sc}_phys'] for b in a_noisy_blocks], axis=0)

    hashes_after = (state_hash(orig_model), state_hash(teacher_model), state_hash(cdan_model), state_hash(split_model))
    assert hashes_before == hashes_after, 'Frozen AMC scorer state changed during probe extraction'
    del bs_model, orig_model, teacher_model, cdan_model, split_model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    atomic_npz(src_path, **src_bundle)
    atomic_npz(tgt_path, **tgt_bundle)
    meta = dict(
        identity=identity,
        source_sha256=file_hash(src_path),
        target_sha256=file_hash(tgt_path),
        blindspot_checkpoint=str(blindspot_ckpt),
        blindspot_sha256=file_hash(blindspot_ckpt),
        original_checkpoint=str(orig_ckpt),
        original_sha256=file_hash(orig_ckpt),
        split_checkpoint=str(split_ckpt),
        split_sha256=file_hash(split_ckpt),
        max_clean_logit_diffs=max_clean_diffs,
        frozen_scorers_unchanged=True,
        target_labels_used=False,
        channel_views=[v['name'] for v in CHANNEL_VIEWS],
    )
    atomic_json(meta_path, meta)
    return src_bundle, tgt_bundle, meta


def train_and_predict_scorer(
    scorer: str,
    directory: Path,
    src_bundle: dict,
    tgt_bundle: dict,
    folds: list[dict],
    cfg: dict,
    identity: str,
    base_seed: int,
) -> tuple[dict, dict, dict, dict, dict]:
    """5-fold cross-fitting for all 4 ablation heads + low-dim physical PB-DR weight fitting."""
    cp_ids = src_bundle['ids']
    n_base = len(cp_ids)
    n_views = len(CHANNEL_VIEWS)
    classes = src_bundle[f'{scorer}_logits'].shape[-1]
    sc_dir = directory / scorer
    sc_dir.mkdir(parents=True, exist_ok=True)

    full_src_c = src_bundle[f'{scorer}_content']
    full_src_p = src_bundle[f'{scorer}_phys']
    full_src_s = src_bundle[f'{scorer}_scores']
    full_src_r = src_bundle[f'{scorer}_ranks']

    ai = tgt_bundle['a_indices']
    full_tgt_c = tgt_bundle[f'{scorer}_content']
    full_tgt_p = tgt_bundle[f'{scorer}_phys']
    full_a_nc = tgt_bundle[f'{scorer}_a_noisy_content']
    full_a_np = tgt_bundle[f'{scorer}_a_noisy_phys']

    oof_rank_probs = {}
    tgt_rank_probs = {}
    pbdr_weights = {}
    pbdr_diags = {}
    checkpoints_meta = {}

    for h_idx, head in enumerate(HEADS):
        spec = head_spec(head)
        allowed = spec['allowed_views']
        n_allowed = len(allowed)
        src_c, src_p = select_head_inputs(full_src_c, full_src_p, head)
        tgt_c, tgt_p = select_head_inputs(full_tgt_c, full_tgt_p, head)
        a_nc, a_np = select_head_inputs(full_a_nc, full_a_np, head)

        oof_h = np.empty((n_views, n_base, classes), dtype=np.float64)
        tgt_fold_preds = []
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
            # Honest out-of-fold predictions for all 8 views of oof_pos.
            oof_c_flat = src_c[:, oof_pos].reshape(-1, src_c.shape[-1])
            oof_p_flat = src_p[:, oof_pos].reshape(-1, src_p.shape[-1])
            oof_pred = predict_fold_rank_probs(ckpt, oof_c_flat, oof_p_flat, cfg['device'])
            oof_h[:, oof_pos] = oof_pred.reshape(n_views, len(oof_pos), classes)
            # Fold prediction on full target query pool (A U batches).
            tgt_fold_preds.append(predict_fold_rank_probs(ckpt, tgt_c, tgt_p, cfg['device']))

        oof_rank_probs[head] = oof_h
        tgt_rank_probs[head] = np.mean(tgt_fold_preds, axis=0)
        checkpoints_meta[head] = fold_ckpts

        # Fit low-dim physical-space PB-DR weights on allowed views vs unlabeled target A.
        pb_cols = np.asarray(spec['pbdr_cols'], dtype=np.int64)
        z_src = full_src_p[allowed][:, :, pb_cols].reshape(-1, len(pb_cols))
        base_idx = np.tile(np.arange(n_base, dtype=np.int64), n_allowed)
        z_a = full_tgt_p[ai][:, pb_cols]
        w_pb, diag = fit_physical_weights(
            z_src, base_idx, z_a, n_views=n_allowed,
            min_ess_base=float(cfg['pbdr_min_ess_base']),
            regularization_c=float(cfg['pbdr_regularization_c']),
            seed=base_seed + h_idx * 17,
        )
        pbdr_weights[head] = w_pb
        pbdr_diags[head] = diag

    return oof_rank_probs, tgt_rank_probs, pbdr_weights, pbdr_diags, checkpoints_meta


def _assemble_source_views(src_scores: np.ndarray, src_labels: np.ndarray, src_ids: np.ndarray, oof_rank_probs: dict, head: str):
    allowed = head_spec(head)['allowed_views']
    n_base = len(src_ids)
    s_list, y_list, id_list, q_list = [], [], [], []
    for v in allowed:
        sv = src_scores[v].astype(np.float64)
        s_list.append(sv)
        y_list.append(src_labels)
        id_list.append(src_ids)
        q_list.append(rank_to_class(oof_rank_probs[head][v], sv))
    return (
        np.concatenate(s_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(id_list, axis=0),
        np.concatenate(q_list, axis=0),
    )


def seal_context(
    directory: Path,
    dataset: str,
    seed: int,
    source: str,
    target: str,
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

    rel = Path(f'seed_{seed}') / dataset / source / target
    v9_dir = Path(cfg['previous_root']) / rel
    v4_orig_dir = Path(cfg['baseline_root']) / f'seed_{seed}' / dataset / source / 'original' / target
    cp_ids = src_bundle['ids']
    cp_y = src_bundle['labels']
    n_base = len(cp_ids)
    piv_seed = int(cfg['pivotal_seed'])
    files_to_hash = [directory / 'bundles.json', directory / 'source_bundles.npz', directory / 'target_bundles.npz']
    legacy_checked = 0
    all_checkpoints = {}

    for scorer in SCORERS:
        sc_dir = directory / scorer
        oof_rp, tgt_rp, pb_w, pb_diag, ckpts = scorer_outputs[scorer]
        all_checkpoints[scorer] = ckpts
        src_scores_all = src_bundle[f'{scorer}_scores'].astype(np.float64)
        tgt_logits_all = tgt_bundle[f'{scorer}_logits']
        tgt_scores_all = scores_from_logits(tgt_logits_all)
        classes = tgt_logits_all.shape[1]

        # Save out-of-fold source calibration cache (for exact post-seal replay).
        oof_clean_q = {h: rank_to_class(oof_rp[h][0], src_scores_all[0]) for h in HEADS}
        src_all_s, src_all_y, src_all_id, src_all_q = {}, {}, {}, {}
        for h in HEADS:
            src_all_s[h], src_all_y[h], src_all_id[h], src_all_q[h] = _assemble_source_views(
                src_scores_all, cp_y, cp_ids, oof_rp, h,
            )

        cal_path = sc_dir / 'source_calibration.npz'
        atomic_npz(
            cal_path,
            ids=cp_ids,
            labels=cp_y,
            scores=src_scores_all,
            oof_rank_posteriors=np.stack([oof_rp[h] for h in HEADS], axis=0),
            **{f'pbdr_weights_{h}': pb_w[h] for h in HEADS},
        )
        cal_meta_path = sc_dir / 'pbdr_diagnostics.json'
        atomic_json(cal_meta_path, dict(scorer=scorer, diagnostics=pb_diag))
        files_to_hash.extend((cal_path, cal_meta_path))

        # 1) Honest non-circular 1024-frame OOF Source Audit (each fold calibrated using ONLY the other K-1 folds!).
        audit_records = []
        audit_masks = []
        for fold in folds:
            k = fold['fold']
            q_pos = np.searchsorted(cp_ids, fold['oof_ids'])
            r_pos = np.setdiff1d(np.arange(n_base), q_pos)
            r_ids = cp_ids[r_pos]
            r_y = cp_y[r_pos]
            r_clean_s = src_scores_all[0, r_pos]
            r_clean_q = {h: rank_to_class(oof_rp[h][0, r_pos], r_clean_s) for h in HEADS}
            r_all_s, r_all_y, r_all_id, r_all_q, r_pb_w, r_pb_d = {}, {}, {}, {}, {}, {}
            for h in HEADS:
                allowed = head_spec(h)['allowed_views']
                n_al = len(allowed)
                r_all_s[h] = np.concatenate([src_scores_all[v, r_pos] for v in allowed], axis=0)
                r_all_y[h] = np.tile(r_y, n_al)
                r_all_id[h] = np.tile(r_ids, n_al)
                r_all_q[h] = np.concatenate([rank_to_class(oof_rp[h][v, r_pos], src_scores_all[v, r_pos]) for v in allowed], axis=0)
                # Restrict PB-DR weights to non-fold-k base frames and renormalize cleanly.
                keep = np.concatenate([v * n_base + r_pos for v in range(n_al)])
                rw = pb_w[h][keep]
                r_pb_w[h] = rw / max(float(rw.sum()), 1e-18)
                r_pb_d[h] = {**pb_diag[h], 'n_views': n_al}

            # Evaluate clean source view 0 (primary audit) and view 5/6/7 migration views.
            for v in (0, 3, 5, 6, 7):
                sv_q = src_scores_all[v, q_pos]
                qv_q = {h: rank_to_class(oof_rp[h][v, q_pos], sv_q) for h in HEADS}
                recs, _ = phycal_calibration_records(
                    scorer, sv_q, cp_ids[q_pos], qv_q,
                    r_clean_s, r_y, r_ids, r_clean_q,
                    r_all_s, r_all_y, r_all_id, r_all_q,
                    r_pb_w, r_pb_d, cfg['coverages'], piv_seed + 1000 * v,
                )
                # Add source_cal_lac baseline on the same non-fold-k frames.
                r_actual = r_clean_s[np.arange(len(r_y)), r_y]
                recs += [
                    dict(scorer=scorer, head='baseline', method='source_cal_lac', score_space='marginal',
                         nominal=float(n), budget=0, **threshold_record(conformal_quantile(r_actual, 1.0 - n)), diagnostics={})
                    for n in cfg['coverages']
                ]
                for rec in recs:
                    audit_records.append(dict(fold=k, view=v, view_name=CHANNEL_VIEWS[v]['name'], **rec))
                    if rec['score_space'] == 'pivotal':
                        piv_q = pivotal_scores(sv_q, qv_q[rec['head']], cp_ids[q_pos], piv_seed + 1000 * v)
                        audit_masks.append(piv_q <= decode_threshold(rec))
                    else:
                        audit_masks.append(sv_q <= decode_threshold(rec))

        audit_npz = sc_dir / 'source_oof_audit.npz'
        audit_json = sc_dir / 'source_oof_audit.json'
        # Masks vary by fold length only if n_base not divisible by K; pad to max fold len with False + store fold_lens.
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
            q_ens_rank = np.stack([tgt_rp[h][pos] for h in HEADS], axis=0)
            q_ens_cls = {h: rank_to_class(q_ens_rank[j], s) for j, h in enumerate(HEADS)}

            extra_recs, _ = phycal_calibration_records(
                scorer, s[u], ids[u], {h: q_ens_cls[h][u] for h in HEADS},
                src_scores_all[0], cp_y, cp_ids, oof_clean_q,
                src_all_s, src_all_y, src_all_id, src_all_q,
                pb_w, pb_diag, cfg['coverages'], piv_seed,
            )
            extra_masks = []
            for rec in extra_recs:
                if rec['score_space'] == 'pivotal':
                    piv_t = pivotal_scores(s[t], q_ens_cls[rec['head']][t], ids[t], piv_seed)
                    extra_masks.append(piv_t <= decode_threshold(rec))
                else:
                    extra_masks.append(s[t] <= decode_threshold(rec))

            # Carry forward sealed legacy working points bitwise-exact for direct comparison.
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
                legacy_recs = []
                legacy_masks = []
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
                legacy_recs = []
                legacy_masks = []
                for rec, msk in zip(old_recs_raw, old_masks_all):
                    if rec['method'] in keep_orig:
                        legacy_recs.append(dict(scorer='original', score_space='marginal', head='legacy', **rec))
                        legacy_masks.append(msk)
                        legacy_checked += 1

            records = legacy_recs + extra_recs
            masks = np.stack(legacy_masks + extra_masks, axis=0)
            dest = sc_dir / 'predictions' / f'{batch}.npz'
            atomic_npz(dest, ids=ids, u=u, t=t, logits=z, rank_posteriors=q_ens_rank, packed_sets=np.packbits(masks, axis=2))
            atomic_json(dest.with_suffix('.json'), dict(records=records, target_labels_used=False, audit_labels_used=False))
            files_to_hash.extend((dest, dest.with_suffix('.json')))

        for h in HEADS:
            for fold in folds:
                files_to_hash.append(sc_dir / 'heads' / h / f'fold_{fold["fold"]}' / 'training.json')

    atomic_json(directory / 'sealed.json', dict(
        identity=identity,
        hashes={str(p.relative_to(directory)): file_hash(p) for p in files_to_hash},
        checkpoints=all_checkpoints,
        dependencies=dependencies,
        legacy_working_points_bitwise_equal=legacy_checked,
        target_labels_used=False,
        audit_labels_used_for_fitting=False,
    ))


def run(cfg: dict, predict_only: bool = False) -> Path:
    root = Path(cfg['artifact_root'])
    root.mkdir(parents=True, exist_ok=True)
    parent_v9 = Path(cfg['previous_root'])
    v4_root = Path(cfg['baseline_root'])

    with (root / 'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = snapshot(root, cfg)
        torch.set_num_threads(int(cfg['threads']))
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        if not (root / 'predictions_sealed.json').exists():
            v9_seals = read_json(parent_v9 / 'predictions_sealed.json')['hashes']
            v4_seals = read_json(v4_root / 'predictions_sealed.json')['hashes']

            for dataset in cfg['datasets']:
                di = ('rml22', 'migou_mod').index(dataset)
                atomic_json(root / 'state.json', dict(status='input_loading', dataset=dataset))
                roles, adaptation, batches, query_map, tgt_store = prepare_targets(dataset, cfg, root)

                # Load original source Cp + small unlabeled source train subset (for blind-spot denoiser).
                src_need = [roles['low']['cp'], roles['high']['cp']]
                bs_src_ids = {}
                for src in ('low', 'high'):
                    rng_bs = np.random.default_rng(int(cfg['kfold_seed']) + 333 + di * 100 + 10 * (src == 'high'))
                    bs_src_ids[src] = np.sort(rng_bs.choice(roles[src]['train'], int(cfg['blindspot_source_samples']), replace=False))
                    src_need.append(bs_src_ids[src])
                src_store = RowStore(
                    Path(cfg['prepared_root']) / dataset / 'iq.npy',
                    np.unique(np.concatenate(src_need)),
                    dict(cfg, loading=dict(cfg['loading'], mode='mmap')),
                    dataset + ' source Cp + unlabeled blindspot pool',
                )
                cp_all_ids = np.unique(np.r_[roles['low']['cp'], roles['high']['cp']])
                cp_audit = read_json(parent_v9 / dataset / 'source_inputs_verified.json')
                assert array_hash(cp_all_ids) == cp_audit['ids_sha256']
                assert array_hash(src_store.read(cp_all_ids)) == cp_audit['waveform_sha256']
                atomic_json(root / dataset / 'source_inputs_verified.json', dict(**cp_audit, phycal_kfold_source_cp=True))

                for seed in cfg['training_seeds']:
                    for source in cfg['sources']:
                        base = root / f'seed_{seed}' / dataset / source
                        base.mkdir(parents=True, exist_ok=True)
                        cp_ids = roles[source]['cp']
                        cp_iq = src_store.read(cp_ids)
                        cp_y = source_labels(Path(cfg['prepared_root']) / dataset, cp_ids)
                        bs_src_iq = src_store.read(bs_src_ids[source])

                        folds = kfold_base_splits(cp_ids, int(cfg['n_folds']), int(cfg['kfold_seed']) + di * 100 + 10 * (source == 'high'))
                        fold_path = base / 'kfold_ids.npz'
                        fold_payload = {f'fold_{f["fold"]}_{k}': f[k] for f in folds for k in ('fit_ids', 'selection_ids', 'oof_ids')}
                        if fold_path.exists():
                            saved = load_npz(fold_path)
                            for k, v in fold_payload.items():
                                np.testing.assert_array_equal(v, saved[k])
                        else:
                            atomic_npz(fold_path, **fold_payload)

                        for target in cfg['targets']:
                            directory = base / target
                            directory.mkdir(parents=True, exist_ok=True)
                            rel = Path(f'seed_{seed}') / dataset / source / target
                            verify_parent_context(parent_v9, rel, v9_seals)
                            verify_parent_context(v4_root, Path(f'seed_{seed}') / dataset / source / 'original' / target, v4_seals)

                            q_ids = query_map[target]
                            q_iq = tgt_store.read(q_ids)
                            a_ids = adaptation[target]
                            a_iq = tgt_store.read(a_ids)

                            # Step 1: Self-supervised strictly J-invariant blind-spot denoiser (unlabeled source + target A).
                            atomic_json(root / 'state.json', dict(status='blindspot_training', dataset=dataset, training_seed=seed, source=source, target=target))
                            bs_seed = seed + int(cfg['blindspot_seed_offset']) + di * 1000 + 100 * (source == 'high') + 10 * (target == 'high')
                            bs_ckpt = train_blindspot(bs_src_iq, a_iq, cfg, directory / 'blindspot', identity, bs_seed)

                            # Step 2: Extract & cache 8-view source + target A/query physical probes for both scorers.
                            atomic_json(root / 'state.json', dict(status='probe_extraction', dataset=dataset, training_seed=seed, source=source, target=target))
                            ch_seed = int(cfg['channel_view_seed']) + di * 10000 + 1000 * (source == 'high') + 100 * (target == 'high') + seed
                            src_bundle, tgt_bundle, bundle_meta = build_context_bundles(
                                directory, dataset, seed, source, target,
                                cp_ids, cp_iq, cp_y, a_ids, q_ids, q_iq,
                                bs_ckpt, cfg, identity, ch_seed,
                            )

                            # Step 3: 5-fold cross-fitting + low-dim physical PB-DR weight fitting for both scorers.
                            scorer_outputs = {}
                            for sc_idx, scorer in enumerate(SCORERS):
                                atomic_json(root / 'state.json', dict(status='phycal_training', scorer=scorer, dataset=dataset, training_seed=seed, source=source, target=target))
                                sc_seed = seed + int(cfg['head_seed_offset']) + sc_idx * 50000 + di * 1000 + 100 * (source == 'high') + 10 * (target == 'high')
                                scorer_outputs[scorer] = train_and_predict_scorer(
                                    scorer, directory, src_bundle, tgt_bundle, folds, cfg, identity, sc_seed,
                                )

                            # Step 4: Seal OOF source audit & all target U/T predictions (both marginal & pivotal).
                            deps = {
                                str(fold_path): file_hash(fold_path),
                                str(bs_ckpt): file_hash(bs_ckpt),
                                str(parent_v9 / rel / 'sealed.json'): file_hash(parent_v9 / rel / 'sealed.json'),
                                str(v4_root / f'seed_{seed}' / dataset / source / 'original' / target / 'sealed.json'):
                                    file_hash(v4_root / f'seed_{seed}' / dataset / source / 'original' / target / 'sealed.json'),
                            }
                            seal_context(
                                directory, dataset, seed, source, target,
                                src_bundle, tgt_bundle, folds, scorer_outputs,
                                batches[target], cfg, identity, deps,
                            )
                            log(f'Closed-set v10 PhyCal-CP sealed: {dataset}, seed={seed}, {source}->{target}')

                del src_store, tgt_store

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
            ))
            atomic_json(root / 'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))

        if not predict_only:
            from scripts.evaluate_physical_probe_calibration import evaluate
            evaluate(root, cfg)
    return root


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/physical_probe_calibration.yaml')
    p.add_argument('--predict-only', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    cfg = configuration(args.config)
    with threadpool_limits(limits=int(cfg['threads'])):
        root = run(cfg, predict_only=args.predict_only or args.verify_only)
        if args.verify_only:
            from scripts.evaluate_physical_probe_calibration import verify_predictions
            verify_predictions(root, cfg)
            log(f'Label-free replay verification passed: {root / "validation.json"}')


if __name__ == '__main__':
    main()
