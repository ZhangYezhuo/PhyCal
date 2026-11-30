"""PhyCal-CP Multi-Backbone Parallel Calibration & Physics-Aware Domain Adaptation Study (phycal_backbones_v1).

Executes across all 36 contexts (3 datasets: RML22, MIGOU-MOD, Multipath OTA x 3 seeds {42, 43, 44} x 4 scenarios):
  1) Three new calibration tracks completing the parallel 3 x {Src, Adapt} classifier grid:
     - mcldnn_source: Frozen clean-source MCLDNN (Xu et al., IEEE WCL 2020)
     - mcldnn_adapt:  Frozen 2-stage adapted MCLDNN (3-ep A-only CDAN student + v6 QualityTeacher split_cdan adapter)
     - cspmnet_adapt: Frozen 2-stage adapted CSPMNet (3-ep A-only CDAN student + v6 QualityTeacher split_cdan adapter)
     (Merged read-only at evaluation with sealed resnet18_source [original], resnet18_adapt [split_cdan],
      cspmnet_source, and cspmnet_phy_cdan [CSPMNet-PhyAdapt].)
  2) Three budget-matched standard UDA baselines on CSPMNet without physical priors:
     - cspmnet_cdan_m (CDAN, Long et al. 2018)
     - cspmnet_dann_m (DANN, Ganin et al. 2016)
     - cspmnet_mcc_m  (MCC, Jin et al. 2020)
     compared directly against sealed CSPMNet-PhyAdapt (U(1) phase symmetry + forward channel bridge + CDAN).

Strictly read-only SHA-256 verification of all sealed parent artifacts. Zero target labels or true target SNRs
enter any training, selection, prototype, WCP, PseudoCal, 5-fold PhyCalRankHead, View-Simplex EM, nested RPS,
or Pinball MLP step.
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

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .backbone_registry import get_backbone_spec
from .backbone_training import (
    train_backbone_cdan_student,
    train_backbone_source,
    train_cspmnet_da_matched,
)
from .blindspot_denoiser import blindspot_features, load_blindspot
from .cdan_sfcp import prototype_labels
from .loading import RowStore
from .noise_calibration import noise_view, quality_signature, teacher_features
from .phycal_baselines import fit_wcp_density_ratio
from .phycal_conformal import kfold_base_splits, predict_fold_rank_probs
from .multipath_ota import _v6_subcfg
from .phycal_track import (
    _cpu_worker_init,
    _ot_worker,
    compute_track_batch_predictions,
    fit_unified_simplex_weights,
    fit_unified_snr_quantile_oof,
    nested_unified_rps_recalibrate,
    train_unified_fold_head,
    unified_head_spec,
)
from .quality_adaptation import train_adapter
from .rank_calibration import rank_features, rank_to_class, true_ranks
from .physical_probe_calibration import _load_split_adapter, _split_adapter_forward, original_content_features
from .view_mixture_calibration import _load_folds
from .source_training import state_hash
from .uda_factorial import source_labels
from .uda_cdan_sfcp import load_npz
from .array_utils import array_hash
from .unlabeled_cdf import fit_pseudocal_temperature, mix_pairs, scores_from_logits
from .utils import atomic_json, atomic_npz, digest, environment, file_hash, fingerprint, load_config, log, read_json
from .wireless_probes import (
    CHANNEL_VIEWS,
    DEFAULT_PHASE_ANGLES,
    channel_view,
    classifier_probes,
    id_keyed_noise_view,
    subspace_physics_features,
)

NEW_TRACKS: tuple[str, ...] = ('mcldnn_adapt', 'mcldnn_source', 'cspmnet_adapt')
DA_COMPARISON_METHODS: tuple[str, ...] = ('cdan_m', 'dann_m', 'mcc_m')
DATASET_ORDER: tuple[str, ...] = ('rml22', 'migou_mod', 'multipath_ota')


def configuration(path: str = 'configs/phycal_backbones.yaml') -> dict:
    return load_config(path)


def backbone_contexts(root: Path, cfg: dict, smoke: bool = False):
    for ds_name, ds_cfg in cfg['datasets'].items():
        doms = list(ds_cfg['domains'])
        for seed in cfg['training_seeds']:
            for source in doms:
                for target in doms:
                    if smoke and not (ds_name == 'rml22' and source == 'high' and target == 'low'):
                        continue
                    yield (
                        str(ds_name),
                        int(seed),
                        str(source),
                        str(target),
                        root / f'seed_{seed}' / str(ds_name) / f'{source}_to_{target}',
                    )


def snapshot(root: Path, cfg: dict) -> str:
    """Verify all sealed parent artifacts strictly read-only and freeze protocol identity."""
    parents = (
        ('v2_root', 'uda_calibration_v2'),
        ('v4_root', 'uda_calibration_v4'),
        ('v5_root', 'snr_aware_calibration_v5'),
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
        parent_proto_hashes[name] = file_hash(p_root / 'protocol.json')

    tracked = [
        'CSPMNet.py',
        'cpamc/models.py',
        'cpamc/mcldnn.py',
        'cpamc/backbone_registry.py',
        'cpamc/backbone_training.py',
        'cpamc/quality_adaptation.py',
        'cpamc/wireless_probes.py',
        'cpamc/blindspot_denoiser.py',
        'cpamc/phycal_conformal.py',
        'cpamc/view_mixture.py',
        'cpamc/phycal_baselines.py',
        'cpamc/phycal_track.py',
        'cpamc/multipath_ota.py',
        'cpamc/phycal_backbones.py',
        'scripts/evaluate_phycal_backbones.py',
        'tests/test_phycal_backbones_v1.py',
        'configs/phycal_backbones.yaml',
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
            new_tracks=list(cfg['new_tracks']),
            da_comparison_methods=list(cfg['da_comparison_methods']),
            heads=list(cfg['heads']),
            coverages=[float(c) for c in cfg['coverages']],
            primary_marginal_method=cfg['primary_marginal_method'],
            primary_conditional_method=cfg['primary_conditional_method'],
            primary_pivotal_method=cfg['primary_pivotal_method'],
        ))
    return identity


def prepare_dataset_inputs(dataset: str, cfg: dict, root: Path):
    """Strictly read-only SHA-256 verification of original splits, A/U/T batches, and waveforms."""
    ds_cfg = cfg['datasets'][dataset]
    doms = list(ds_cfg['domains'])
    batches_list = [int(b) for b in ds_cfg['batches']]
    prep_dir = Path(cfg['prepared_root']) / dataset
    man = read_json(prep_dir / 'manifest.json')
    for fn, exp in man['files'].items():
        assert fingerprint(prep_dir / fn) == exp, f'Prepared file changed: {dataset}/{fn}'
    if dataset == 'migou_mod':
        assert fingerprint(Path(cfg['migou_input'])) == man['input_fingerprint']

    roles, adaptation, batches, query = {}, {}, {}, {}
    all_ids = []

    if dataset in ('rml22', 'migou_mod'):
        v4_ds = Path(cfg['v4_root']) / dataset
        v10_ds = Path(cfg['v10_root']) / dataset
        prior_tgt = read_json(v10_ds / 'inputs_verified.json')
        prior_src = read_json(v10_ds / 'source_inputs_verified.json')
        for dom in doms:
            r = load_npz(v4_ds / 'roles' / f'{dom}.npz')
            for k, arr in r.items():
                assert array_hash(arr) == prior_tgt['source_role_hashes'][dom][k]
            roles[dom] = r
            a_ids = load_npz(v4_ds / 'adaptation' / f'{dom}.npz')['ids']
            assert array_hash(a_ids) == prior_tgt['adaptation_hashes'][dom]
            adaptation[dom] = a_ids
            batches[dom] = {}
            for b in batches_list:
                batch = load_npz(v4_ds / 'batches' / dom / f'{b}.npz', ('ids', 'u', 't'))
                assert not np.intersect1d(a_ids, batch['ids']).size
                batches[dom][b] = batch
            query[dom] = np.unique(np.concatenate([a_ids] + [b['ids'] for b in batches[dom].values()]))
            assert np.isin(query[dom], r['test']).all()
            all_ids.extend([r['train'], r['validation'], r['cp'], query[dom]])

        store = RowStore(
            prep_dir / 'iq.npy',
            np.unique(np.concatenate(all_ids)),
            dict(cfg, loading=dict(cfg['loading'], mode='mmap')),
            f'{dataset} phycal_backbones_v1 read-only store',
        )
        for dom in doms:
            for b, batch in batches[dom].items():
                entry = dict(
                    ids_sha256=array_hash(batch['ids']),
                    u_sha256=array_hash(batch['u']),
                    t_sha256=array_hash(batch['t']),
                    waveform_sha256=hashlib.sha256(store.read(batch['ids']).tobytes()).hexdigest(),
                )
                assert entry == prior_tgt['assignments'][f'{dom}/{b}']
        cp_all = np.unique(np.r_[roles['low']['cp'], roles['high']['cp']])
        assert array_hash(cp_all) == prior_src['ids_sha256']
        assert array_hash(store.read(cp_all)) == prior_src['waveform_sha256']
    elif dataset == 'multipath_ota':
        for dom in doms:
            r = load_npz(prep_dir / 'roles' / f'{dom}.npz')
            for k, arr in r.items():
                assert array_hash(arr) == man['role_hashes'][dom][k]
            roles[dom] = r
            a_ids = load_npz(prep_dir / 'adaptation' / f'{dom}.npz')['ids']
            assert array_hash(a_ids) == man['adaptation_hashes'][dom]
            adaptation[dom] = a_ids
            batches[dom] = {}
            for b in batches_list:
                batch = load_npz(prep_dir / 'batches' / dom / f'{b}.npz', ('ids', 'u', 't'))
                assert array_hash(batch['ids']) == man['batch_hashes'][f'{dom}/{b}']['ids_sha256']
                assert not np.intersect1d(a_ids, batch['ids']).size
                batches[dom][b] = batch
            query[dom] = np.unique(np.concatenate([a_ids] + [b['ids'] for b in batches[dom].values()]))
            all_ids.extend([r['train'], r['validation'], r['cp'], query[dom]])

        store = RowStore(
            prep_dir / 'iq.npy',
            np.unique(np.concatenate(all_ids)),
            dict(cfg, loading=dict(cfg['loading'], mode='mmap')),
            'Belousov-Ronkin Multipath OTA (L=1024) phycal_backbones_v1 read-only store',
        )
    else:
        raise ValueError(f'Unknown dataset: {dataset}')

    return roles, adaptation, batches, query, store, len(man['classes']), int(man['length']), prep_dir


def _resolve_sealed_source_artifacts(dataset: str, seed: int, source: str, cfg: dict) -> dict:
    """Resolve and SHA-256 verify sealed CSPMNet-Src, CSPMNet-IndTeacher, kfold_ids, v5 sub-splits, and iw_fit_ids."""
    if dataset in ('rml22', 'migou_mod'):
        cspm_base = Path(cfg['cspm_root']) / f'seed_{seed}' / dataset / source
        cspm_src_ckpt = cspm_base / 'cspmnet_source_model' / 'best.pt'
        assert file_hash(cspm_src_ckpt) == read_json(cspm_base / 'cspmnet_source_model' / 'training.json')['best_sha256']
        cspm_ind_ckpt = cspm_base / 'cspmnet_ind_teacher' / 'best.pt'
        assert file_hash(cspm_ind_ckpt) == read_json(cspm_base / 'cspmnet_ind_teacher' / 'training.json')['best_sha256']

        v10_folds_p = Path(cfg['v10_root']) / f'seed_{seed}' / dataset / source / 'kfold_ids.npz'
        cspm_folds_p = cspm_base / 'kfold_ids.npz'
        assert file_hash(v10_folds_p) == file_hash(cspm_folds_p)

        v5_base = Path(cfg['v5_root']) / f'seed_{seed}' / dataset / source
        v5_ids = load_npz(v5_base / 'source_ids.npz')
        v5_meta = read_json(v5_base / 'source_teacher.json')
        noise_seed = int(v5_meta['added_noise_seed'])

        v2_orig_ev = read_json(Path(cfg['v2_root']) / f'seed_{seed}' / dataset / source / 'original' / 'low' / 'evidence.json')
        iw_fit_ids = np.asarray(v2_orig_ev['iw_fit_ids'], dtype=np.int64)

        return dict(
            cspmnet_source=cspm_src_ckpt,
            cspmnet_ind_teacher=cspm_ind_ckpt,
            kfold_ids_path=v10_folds_p,
            center_ids=v5_ids['center_ids'].astype(np.int64),
            fit_ids=v5_ids['fit_ids'].astype(np.int64),
            validation_ids=v5_ids['validation_ids'].astype(np.int64),
            iw_fit_ids=iw_fit_ids,
            noise_seed=noise_seed,
        )

    ota_base = Path(cfg['ota_root']) / f'seed_{seed}' / f'source_{source}'
    ota_rec = read_json(ota_base / 'source_base.json')
    for entry in ota_rec['files'].values():
        assert file_hash(Path(entry['path'])) == entry['sha256']
    v5_ota = load_npz(Path(ota_rec['files']['v5_source_teacher']['path']))
    return dict(
        cspmnet_source=Path(ota_rec['files']['cspmnet_source']['path']),
        cspmnet_ind_teacher=Path(ota_rec['files']['cspmnet_ind_teacher']['path']),
        kfold_ids_path=Path(ota_rec['files']['kfold_ids']['path']),
        center_ids=v5_ota['center_ids'].astype(np.int64),
        fit_ids=v5_ota['fit_ids'].astype(np.int64),
        validation_ids=v5_ota['validation_ids'].astype(np.int64),
        iw_fit_ids=v5_ota['iw_fit_ids'].astype(np.int64),
        noise_seed=int(ota_rec['noise_seed']),
    )


def _resolve_sealed_context_artifacts(dataset: str, seed: int, source: str, target: str, cfg: dict) -> dict:
    """Resolve and SHA-256 verify sealed CausalBlindSpot1D and CSPMNet-PhyAdapt checkpoints for 1 context."""
    if dataset in ('rml22', 'migou_mod'):
        rel = Path(f'seed_{seed}') / dataset / source / target
        v10_root = Path(cfg['v10_root'])
        v10_seals = read_json(v10_root / 'predictions_sealed.json')['hashes']
        v10_seal_p = v10_root / rel / 'sealed.json'
        assert file_hash(v10_seal_p) == v10_seals[str(rel / 'sealed.json')]
        v10_seal = read_json(v10_seal_p)
        bs_ckpt = v10_root / rel / 'blindspot' / 'best.pt'
        exp_bs = v10_seal['dependencies'].get(str(bs_ckpt)) or v10_seal['dependencies'][str(bs_ckpt.resolve())]
        assert file_hash(bs_ckpt) == exp_bs

        cspm_root = Path(cfg['cspm_root'])
        cspm_seals = read_json(cspm_root / 'predictions_sealed.json')['hashes']
        cspm_seal_p = cspm_root / rel / 'sealed.json'
        assert file_hash(cspm_seal_p) == cspm_seals[str(rel / 'sealed.json')]
        cspm_seal = read_json(cspm_seal_p)
        phy_ckpt = cspm_root / rel / 'cspmnet_phy_cdan_model' / 'best.pt'
        exp_phy = cspm_seal['dependencies'].get(str(phy_ckpt)) or cspm_seal['dependencies'][str(phy_ckpt.resolve())]
        assert file_hash(phy_ckpt) == exp_phy
        return dict(blindspot=bs_ckpt, cspmnet_phy_cdan=phy_ckpt)

    ota_root = Path(cfg['ota_root'])
    rel = Path(f'seed_{seed}') / f'{source}_to_{target}'
    ota_seals = read_json(ota_root / 'predictions_sealed.json')['hashes']
    ota_seal_p = ota_root / rel / 'sealed.json'
    assert file_hash(ota_seal_p) == ota_seals[str(rel / 'sealed.json')]
    ota_seal = read_json(ota_seal_p)
    bs_info = ota_seal['checkpoints']['blindspot']
    phy_info = ota_seal['checkpoints']['cspmnet_phy_cdan']
    bs_ckpt = Path(bs_info['path'])
    phy_ckpt = Path(phy_info['path'])
    assert file_hash(bs_ckpt) == bs_info['sha256']
    assert file_hash(phy_ckpt) == phy_info['sha256']
    return dict(blindspot=bs_ckpt, cspmnet_phy_cdan=phy_ckpt)


def prepare_source_base(
    base_dir: Path,
    dataset: str,
    seed: int,
    source: str,
    src_roles: dict,
    store: RowStore,
    prep_dir: Path,
    classes: int,
    length: int,
    cfg: dict,
    identity: str,
) -> dict:
    """Train MCLDNN-Src + MCLDNN-IndTeacher, reuse sealed CSPMNet-Src + CSPMNet-IndTeacher,
    and build v5 4-view teacher bundles for both MCLDNN and CSPMNet.
    """
    base_dir.mkdir(parents=True, exist_ok=True)
    meta_p = base_dir / 'source_base.json'
    if meta_p.exists():
        rec = read_json(meta_p)
        if rec['identity'] == identity and all(file_hash(Path(v['path'])) == v['sha256'] for v in rec['files'].values()):
            return rec

    sealed_src = _resolve_sealed_source_artifacts(dataset, seed, source, cfg)
    di = DATASET_ORDER.index(dataset)
    s_idx = 0 if source in ('low', 'los') else 1

    train_ids = src_roles['train']
    val_ids = src_roles['validation']
    cp_ids = src_roles['cp']
    assert not np.intersect1d(sealed_src['iw_fit_ids'], cp_ids).size

    train_x = store.read(train_ids)
    train_y = source_labels(prep_dir, train_ids)
    val_x = store.read(val_ids)
    val_y = source_labels(prep_dir, val_ids)
    role_hashes = {k: array_hash(src_roles[k]) for k in ('train', 'validation', 'cp')}

    # 1) Train clean MCLDNN-Src and independent MCLDNN-IndTeacher.
    mcl_seed_base = int(seed) + di * 1000 + s_idx * 100 + 300
    mcl_src_ckpt = train_backbone_source(
        'mcldnn', train_x, train_y, val_x, val_y, cfg,
        base_dir / 'mcldnn_source', identity, mcl_seed_base, classes, length, role_hashes,
    )
    mcl_ind_ckpt = train_backbone_source(
        'mcldnn', train_x, train_y, val_x, val_y, cfg,
        base_dir / 'mcldnn_ind_teacher', identity, mcl_seed_base + int(cfg['teacher_seed_offset']), classes, length, role_hashes,
    )

    cspm_src_ckpt = sealed_src['cspmnet_source']
    cspm_ind_ckpt = sealed_src['cspmnet_ind_teacher']

    # 2) Build v5 4-view source teacher bundles for MCLDNN and CSPMNet (using exact sealed center/fit/val IDs & noise_seed).
    center_ids = sealed_src['center_ids']
    fit_ids = sealed_src['fit_ids']
    val_sub_ids = sealed_src['validation_ids']
    iw_fit_ids = sealed_src['iw_fit_ids']
    noise_seed = sealed_src['noise_seed']

    device = cfg['device']
    inf_b = int(cfg['inference_batch'])
    cx = store.read(center_ids)
    v5_all_ids = np.r_[fit_ids, val_sub_ids]
    v5_all_iq = store.read(v5_all_ids)
    noise_views = [noise_view(v5_all_iq, float(pwr), noise_seed + vi) for vi, pwr in enumerate(cfg['v6_noise_powers'])]
    qs = np.stack([quality_signature(xv) for xv in noise_views], axis=0)

    for b_name, src_ck, ind_ck in (
        ('mcldnn', mcl_src_ckpt, mcl_ind_ckpt),
        ('cspmnet', cspm_src_ckpt, cspm_ind_ckpt),
    ):
        spec = get_backbone_spec(b_name)
        src_m = spec.load_fn(src_ck, classes, length, device)
        ind_m = spec.load_fn(ind_ck, classes, length, device)
        hb = (state_hash(src_m), state_hash(ind_m))
        _, ch = spec.infer_fn(ind_m, cx, device, inf_b)
        oz, _ = spec.infer_fn(src_m, cx, device, inf_b)
        _, centers = prototype_labels(ch, oz, ch)

        zs, hs = [], []
        for xv in noise_views:
            z, h = spec.infer_fn(ind_m, xv, device, inf_b)
            zs.append(z)
            hs.append(h)
        assert hb == (state_hash(src_m), state_hash(ind_m))
        del src_m, ind_m
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()

        atomic_npz(
            base_dir / f'v5_source_teacher_{b_name}.npz',
            center_ids=center_ids, fit_ids=fit_ids, validation_ids=val_sub_ids, iw_fit_ids=iw_fit_ids,
            logits=np.stack(zs, axis=0), embedding=np.stack(hs, axis=0), quality=qs, centers=centers,
        )

    # Save kfold_ids (matching sealed parent 5-fold split when n_folds == 5).
    if int(cfg['n_folds']) == 5:
        folds_p = sealed_src['kfold_ids_path']
    else:
        folds = kfold_base_splits(cp_ids, int(cfg['n_folds']), int(cfg['kfold_seed']) + di * 100 + int(seed) * 10 + s_idx)
        folds_p = base_dir / 'kfold_ids.npz'
        atomic_npz(folds_p, **{
            f'fold_{f["fold"]}_{k}': f[k]
            for f in folds for k in ('fit_ids', 'selection_ids', 'oof_ids')
        })

    files_map = dict(
        mcldnn_source=dict(path=str(mcl_src_ckpt), sha256=file_hash(mcl_src_ckpt)),
        mcldnn_ind_teacher=dict(path=str(mcl_ind_ckpt), sha256=file_hash(mcl_ind_ckpt)),
        cspmnet_source=dict(path=str(cspm_src_ckpt), sha256=file_hash(cspm_src_ckpt)),
        cspmnet_ind_teacher=dict(path=str(cspm_ind_ckpt), sha256=file_hash(cspm_ind_ckpt)),
        v5_source_teacher_mcldnn=dict(
            path=str(base_dir / 'v5_source_teacher_mcldnn.npz'),
            sha256=file_hash(base_dir / 'v5_source_teacher_mcldnn.npz'),
        ),
        v5_source_teacher_cspmnet=dict(
            path=str(base_dir / 'v5_source_teacher_cspmnet.npz'),
            sha256=file_hash(base_dir / 'v5_source_teacher_cspmnet.npz'),
        ),
        kfold_ids=dict(path=str(folds_p), sha256=file_hash(folds_p)),
    )
    rec = dict(
        identity=identity, dataset=dataset, seed=seed, source=source,
        noise_seed=noise_seed, files=files_map, target_labels_used=False,
    )
    atomic_json(meta_p, rec)
    log(f'Source base ready: {dataset}, seed={seed}, source={source}')
    return rec


def prepare_context_gpu(
    directory: Path,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    src_base: dict,
    src_roles: dict,
    a_ids: np.ndarray,
    query_ids: np.ndarray,
    store: RowStore,
    prep_dir: Path,
    classes: int,
    length: int,
    cfg: dict,
    identity: str,
) -> dict:
    """GPU stage for 1 (dataset, seed, source -> target) context:
      1) Train Stage-1 3-ep CDAN students + Stage-2 v6 split_cdan adapters for MCLDNN and CSPMNet.
      2) Train budget-matched CSPMNet DA baselines (CDAN-m, DANN-m, MCC-m) without physical priors.
      3) Extract 8-view source Cp + target query + A-Blackwell 53-d physical probe bundles, WCP density ratios,
         and PseudoCal Mixup temperatures for the 3 new calibration tracks (mcldnn_adapt, mcldnn_source, cspmnet_adapt).
      4) Cache unlabeled query logits for all CSPMNet DA comparison models (CDAN-m, DANN-m, MCC-m, CDAN-3ep).
    """
    ready_meta = directory / 'gpu_stage.json'
    src_path = directory / 'source_bundles.npz'
    tgt_path = directory / 'target_bundles.npz'
    nuis_path = directory / 'nuisance_embeddings.npz'
    da_path = directory / 'da_comparison_logits.npz'
    if (
        ready_meta.exists() and src_path.exists() and tgt_path.exists()
        and nuis_path.exists() and da_path.exists()
    ):
        rec = read_json(ready_meta)
        if (
            rec['identity'] == identity
            and file_hash(src_path) == rec['source_sha256']
            and file_hash(tgt_path) == rec['target_sha256']
            and file_hash(nuis_path) == rec['nuisance_sha256']
            and file_hash(da_path) == rec['da_comparison_sha256']
        ):
            return rec

    directory.mkdir(parents=True, exist_ok=True)
    ds_cfg = cfg['datasets'][dataset]
    cfg = dict(
        cfg,
        mcldnn_batch=int(ds_cfg.get('mcldnn_batch', cfg['mcldnn_batch'])),
        cspmnet_batch=int(ds_cfg.get('cspmnet_batch', cfg['cspmnet_batch'])),
        inference_batch=int(ds_cfg.get('inference_batch', cfg['inference_batch'])),
    )
    sealed_ctx = _resolve_sealed_context_artifacts(dataset, seed, source, target, cfg)
    bs_ckpt = sealed_ctx['blindspot']
    cspm_phy_ckpt = sealed_ctx['cspmnet_phy_cdan']

    device = cfg['device']
    inf_b = int(cfg['inference_batch'])
    di = DATASET_ORDER.index(dataset)
    s_idx = 0 if source in ('low', 'los') else 1
    t_idx = 0 if target in ('low', 'los') else 1
    ctx_tag = di * 4 + s_idx * 2 + t_idx

    mcl_src_ckpt = Path(src_base['files']['mcldnn_source']['path'])
    mcl_ind_ckpt = Path(src_base['files']['mcldnn_ind_teacher']['path'])
    cspm_src_ckpt = Path(src_base['files']['cspmnet_source']['path'])
    cspm_ind_ckpt = Path(src_base['files']['cspmnet_ind_teacher']['path'])
    v5_mcl = load_npz(Path(src_base['files']['v5_source_teacher_mcldnn']['path']))
    v5_cspm = load_npz(Path(src_base['files']['v5_source_teacher_cspmnet']['path']))
    noise_seed = int(src_base['noise_seed'])

    train_ids = src_roles['train']
    val_ids = src_roles['validation']
    cp_ids = src_roles['cp']
    iw_fit_ids = v5_mcl['iw_fit_ids']
    assert not np.intersect1d(iw_fit_ids, cp_ids).size

    train_x = store.read(train_ids)
    train_y = source_labels(prep_dir, train_ids)
    val_x = store.read(val_ids)
    val_y = source_labels(prep_dir, val_ids)
    cp_x = store.read(cp_ids)
    cp_y = source_labels(prep_dir, cp_ids)

    query_iq = store.read(query_ids)
    ai = np.searchsorted(query_ids, a_ids)
    np.testing.assert_array_equal(query_ids[ai], a_ids)
    a_iq = query_iq[ai]
    role_hashes = dict(
        train=array_hash(train_ids),
        validation=array_hash(val_ids),
        cp=array_hash(cp_ids),
        A=array_hash(a_ids),
    )

    # 1) Stage-1 3-ep CDAN students + Stage-2 v6 split_cdan adapters for MCLDNN and CSPMNet.
    mcl_cdan_ckpt = train_backbone_cdan_student(
        'mcldnn', train_x, train_y, val_x, val_y, a_iq, mcl_src_ckpt,
        cfg, directory / 'cdan_mcldnn', identity, int(seed) + 1000 * ctx_tag + 300, classes, length, role_hashes,
    )
    cspm_cdan3_ckpt = train_backbone_cdan_student(
        'cspmnet', train_x, train_y, val_x, val_y, a_iq, cspm_src_ckpt,
        cfg, directory / 'cdan_cspmnet_3ep', identity, int(seed) + 1000 * ctx_tag + 400, classes, length, role_hashes,
    )

    mcl_spec = get_backbone_spec('mcldnn')
    cspm_spec = get_backbone_spec('cspmnet')

    mcl_src_model = mcl_spec.load_fn(mcl_src_ckpt, classes, length, device)
    mcl_ind_model = mcl_spec.load_fn(mcl_ind_ckpt, classes, length, device)
    mcl_cdan_model = mcl_spec.load_fn(mcl_cdan_ckpt, classes, length, device)

    cspm_src_model = cspm_spec.load_fn(cspm_src_ckpt, classes, length, device)
    cspm_ind_model = cspm_spec.load_fn(cspm_ind_ckpt, classes, length, device)
    cspm_cdan3_model = cspm_spec.load_fn(cspm_cdan3_ckpt, classes, length, device)

    q_msrc_z, q_msrc_h = mcl_spec.infer_fn(mcl_src_model, query_iq, device, inf_b)
    q_mind_z, q_mind_h = mcl_spec.infer_fn(mcl_ind_model, query_iq, device, inf_b)
    q_mcdan_z, q_mcdan_h = mcl_spec.infer_fn(mcl_cdan_model, query_iq, device, inf_b)

    q_csrc_z, q_csrc_h = cspm_spec.infer_fn(cspm_src_model, query_iq, device, inf_b)
    q_cind_z, q_cind_h = cspm_spec.infer_fn(cspm_ind_model, query_iq, device, inf_b)
    q_ccdan3_z, q_ccdan3_h = cspm_spec.infer_fn(cspm_cdan3_model, query_iq, device, inf_b)

    _, msrc_centers = prototype_labels(q_msrc_h[ai], q_msrc_z[ai], q_msrc_h)
    sfcp_mcl_q, mind_centers = prototype_labels(q_mind_h[ai], q_msrc_z[ai], q_mind_h)
    sfcp_cspm_q, cind_centers = prototype_labels(q_cind_h[ai], q_csrc_z[ai], q_cind_h)

    v5_all_ids = np.r_[v5_mcl['fit_ids'], v5_mcl['validation_ids']]
    v5_all_iq = store.read(v5_all_ids)
    v5_fit_y = source_labels(prep_dir, v5_mcl['fit_ids'])
    v5_val_y = source_labels(prep_dir, v5_mcl['validation_ids'])
    n_fit = len(v5_fit_y)
    a_q15 = quality_signature(a_iq)
    v6_cfg = _v6_subcfg(cfg)

    def _fit_split_adapter(b_name: str, cdan_m, v5_b: dict, q_ind_h, q_ind_z, q_cdan_z, ind_c, offset_tag: int) -> Path:
        feats, scs = [], []
        for vi, pwr in enumerate(cfg['v6_noise_powers']):
            xv = noise_view(v5_all_iq, float(pwr), noise_seed + vi)
            cz, _ = get_backbone_spec(b_name).infer_fn(cdan_m, xv, device, inf_b)
            feats.append(teacher_features(
                v5_b['embedding'][vi], v5_b['logits'][vi], cz, v5_b['centers'], v5_b['quality'][vi],
            ))
            scs.append(scores_from_logits(cz))
        f_arr = np.stack(feats, axis=0)
        s_arr = np.stack(scs, axis=0)
        a_raw = teacher_features(q_ind_h[ai], q_ind_z[ai], q_cdan_z[ai], ind_c, a_q15)
        return train_adapter(
            f_arr[:, :n_fit], s_arr[:, :n_fit], v5_fit_y,
            f_arr[:, n_fit:], s_arr[:, n_fit:], v5_val_y,
            a_raw, v6_cfg, directory / f'split_cdan_adapter_{b_name}',
            identity, int(seed) + int(cfg['v6_head_seed_offset']) + 100 * ctx_tag + offset_tag, 'split_cdan',
        )

    mcl_split_ckpt = _fit_split_adapter('mcldnn', mcl_cdan_model, v5_mcl, q_mind_h, q_mind_z, q_mcdan_z, mind_centers, 10)
    cspm_split_ckpt = _fit_split_adapter('cspmnet', cspm_cdan3_model, v5_cspm, q_cind_h, q_cind_z, q_ccdan3_z, cind_centers, 20)

    # 2) Train budget-matched CSPMNet DA baselines (CDAN-m, DANN-m, MCC-m) without physical priors.
    ds_cfg = cfg['datasets'][dataset]
    da_epochs = int(ds_cfg['cspmnet_da_epochs'])
    da_cosine = bool(ds_cfg['cspmnet_da_cosine'])
    # Use the exact seed formula of sealed CSPMNet-PhyAdapt so batch order and target A draws match 1-to-1!
    if dataset in ('rml22', 'migou_mod'):
        phy_adapt_seed = int(seed) + 200000 + di * 1000 + 100 * (source == 'high') + 10 * (target == 'high')
    else:
        phy_adapt_seed = int(seed) + 2000 * (s_idx * 2 + t_idx)

    da_ckpts = {}
    da_logits_map = dict(
        ids=query_ids,
        a_ids=a_ids,
        cspmnet_source_logits=q_csrc_z.astype(np.float32),
        cspmnet_cdan3_logits=q_ccdan3_z.astype(np.float32),
    )
    cspm_phy_model = cspm_spec.load_fn(cspm_phy_ckpt, classes, length, device)
    q_cphy_z, _ = cspm_spec.infer_fn(cspm_phy_model, query_iq, device, inf_b)
    da_logits_map['cspmnet_phy_cdan_logits'] = q_cphy_z.astype(np.float32)
    del cspm_phy_model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    for m_idx, da_m in enumerate(cfg['da_comparison_methods']):
        ck = train_cspmnet_da_matched(
            da_m, train_x, train_y, val_x, val_y, a_iq, cspm_src_ckpt,
            cfg, directory / f'cspmnet_{da_m}_model', identity,
            phy_adapt_seed, classes, length,
            epochs_override=da_epochs, use_cosine_sched=da_cosine, role_record=role_hashes,
        )
        da_ckpts[da_m] = dict(path=str(ck), sha256=file_hash(ck))
        m_mod = cspm_spec.load_fn(ck, classes, length, device)
        hb_da = state_hash(m_mod)
        qz_da, _ = cspm_spec.infer_fn(m_mod, query_iq, device, inf_b)
        assert hb_da == state_hash(m_mod)
        da_logits_map[f'cspmnet_{da_m}_logits'] = qz_da.astype(np.float32)
        del m_mod
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()

    # 3) Extract unified 53-d physical probes & nuisances for the 3 new calibration tracks.
    mcl_split_model, mcl_split_mean, mcl_split_scale = _load_split_adapter(mcl_split_ckpt, device)
    cspm_split_model, cspm_split_mean, cspm_split_scale = _load_split_adapter(cspm_split_ckpt, device)
    bs_model = load_blindspot(bs_ckpt, device)

    hashes_before = (
        state_hash(mcl_src_model), state_hash(mcl_ind_model), state_hash(mcl_cdan_model), state_hash(mcl_split_model),
        state_hash(cspm_src_model), state_hash(cspm_ind_model), state_hash(cspm_cdan3_model), state_hash(cspm_split_model),
    )

    eta_grid = tuple(float(e) for e in cfg['nrt_etas'])
    mc_draws = int(cfg['nrt_mc_draws'])
    probe_seed = int(cfg['probe_seed']) + 10000 * ctx_tag + int(seed)
    if dataset in ('rml22', 'migou_mod'):
        channel_seed = int(cfg['channel_view_seed']) + di * 10000 + 1000 * (source == 'high') + 100 * (target == 'high') + int(seed)
    else:
        channel_seed = int(cfg['channel_view_seed']) + 100 * (s_idx * 2 + t_idx) + int(seed)

    def mcl_adapt_score_fn(x_arr: np.ndarray) -> np.ndarray:
        tz, th = mcl_spec.infer_fn(mcl_ind_model, x_arr, device, inf_b)
        cz, _ = mcl_spec.infer_fn(mcl_cdan_model, x_arr, device, inf_b)
        raw = teacher_features(th, tz, cz, mind_centers, quality_signature(x_arr))
        return _split_adapter_forward(mcl_split_model, mcl_split_mean, mcl_split_scale, raw, device)

    def mcl_src_score_fn(x_arr: np.ndarray) -> np.ndarray:
        return mcl_spec.infer_fn(mcl_src_model, x_arr, device, inf_b)[0]

    def cspm_adapt_score_fn(x_arr: np.ndarray) -> np.ndarray:
        tz, th = cspm_spec.infer_fn(cspm_ind_model, x_arr, device, inf_b)
        cz, _ = cspm_spec.infer_fn(cspm_cdan3_model, x_arr, device, inf_b)
        raw = teacher_features(th, tz, cz, cind_centers, quality_signature(x_arr))
        return _split_adapter_forward(cspm_split_model, cspm_split_mean, cspm_split_scale, raw, device)

    def extract_new_tracks(x_arr: np.ndarray, ids_arr: np.ndarray, pseed: int, precomp: dict | None = None) -> dict:
        q15 = quality_signature(x_arr)
        sub_f = subspace_physics_features(x_arr)
        bs_f = blindspot_features(bs_model, x_arr, device=device, batch_size=inf_b)

        if precomp is not None:
            mtz, mth, mcz = precomp['mtz'], precomp['mth'], precomp['mcz']
            msz, msh = precomp['msz'], precomp['msh']
            ctz, cth, ccz = precomp['ctz'], precomp['cth'], precomp['ccz']
        else:
            mtz, mth = mcl_spec.infer_fn(mcl_ind_model, x_arr, device, inf_b)
            mcz, _ = mcl_spec.infer_fn(mcl_cdan_model, x_arr, device, inf_b)
            msz, msh = mcl_spec.infer_fn(mcl_src_model, x_arr, device, inf_b)
            ctz, cth = cspm_spec.infer_fn(cspm_ind_model, x_arr, device, inf_b)
            ccz, _ = cspm_spec.infer_fn(cspm_cdan3_model, x_arr, device, inf_b)

        # Track 1: mcldnn_adapt
        m_raw = teacher_features(mth, mtz, mcz, mind_centers, q15)
        ma_z = _split_adapter_forward(mcl_split_model, mcl_split_mean, mcl_split_scale, m_raw, device)
        ma_s = scores_from_logits(ma_z)
        ma_content = rank_features(m_raw, ma_s)[:, :-len(q15[0])]
        ma_ph, ma_nrt = classifier_probes(x_arr, ids_arr, ma_z, mcl_adapt_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, pseed)
        ma_phys = np.concatenate((q15, sub_f, ma_ph, ma_nrt, bs_f), axis=1).astype(np.float32)

        # Track 2: mcldnn_source
        ms_s = scores_from_logits(msz)
        ms_content = original_content_features(msh, msz, msrc_centers, ms_s)
        ms_ph, ms_nrt = classifier_probes(x_arr, ids_arr, msz, mcl_src_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, pseed + 50000)
        ms_phys = np.concatenate((q15, sub_f, ms_ph, ms_nrt, bs_f), axis=1).astype(np.float32)

        # Track 3: cspmnet_adapt
        c_raw = teacher_features(cth, ctz, ccz, cind_centers, q15)
        ca_z = _split_adapter_forward(cspm_split_model, cspm_split_mean, cspm_split_scale, c_raw, device)
        ca_s = scores_from_logits(ca_z)
        ca_content = rank_features(c_raw, ca_s)[:, :-len(q15[0])]
        ca_ph, ca_nrt = classifier_probes(x_arr, ids_arr, ca_z, cspm_adapt_score_fn, eta_grid, DEFAULT_PHASE_ANGLES, mc_draws, pseed + 100000)
        ca_phys = np.concatenate((q15, sub_f, ca_ph, ca_nrt, bs_f), axis=1).astype(np.float32)

        return dict(
            mcldnn_adapt_logits=ma_z.astype(np.float32), mcldnn_adapt_content=ma_content, mcldnn_adapt_phys=ma_phys,
            mcldnn_source_logits=msz.astype(np.float32), mcldnn_source_content=ms_content, mcldnn_source_phys=ms_phys,
            cspmnet_adapt_logits=ca_z.astype(np.float32), cspmnet_adapt_content=ca_content, cspmnet_adapt_phys=ca_phys,
        )

    src_views = []
    for v, spec in enumerate(CHANNEL_VIEWS):
        xv = channel_view(cp_x, spec, channel_seed + v)
        if v == 0:
            np.testing.assert_array_equal(xv, cp_x)
        src_views.append(extract_new_tracks(xv, cp_ids, probe_seed + v * 1000))

    src_bundle = dict(ids=cp_ids, labels=cp_y.astype(np.int64))
    for tr in NEW_TRACKS:
        z_st = np.stack([b[f'{tr}_logits'] for b in src_views], axis=0)
        s_st = np.stack([scores_from_logits(z) for z in z_st], axis=0)
        r_st = np.stack([true_ranks(s, cp_y) for s in s_st], axis=0)
        src_bundle[f'{tr}_logits'] = z_st
        src_bundle[f'{tr}_scores'] = s_st.astype(np.float32)
        src_bundle[f'{tr}_ranks'] = r_st
        src_bundle[f'{tr}_content'] = np.stack([b[f'{tr}_content'] for b in src_views], axis=0)
        src_bundle[f'{tr}_phys'] = np.stack([b[f'{tr}_phys'] for b in src_views], axis=0)

    tgt_clean = extract_new_tracks(
        query_iq, query_ids, probe_seed + 900000,
        precomp=dict(
            mtz=q_mind_z, mth=q_mind_h, mcz=q_mcdan_z,
            msz=q_msrc_z, msh=q_msrc_h,
            ctz=q_cind_z, cth=q_cind_h, ccz=q_ccdan3_z,
        ),
    )
    da_logits_map['cspmnet_adapt_logits'] = tgt_clean['cspmnet_adapt_logits'].astype(np.float32)

    a_noisy_blocks = []
    for k_eta, eta in enumerate(cfg['blackwell_etas']):
        xa_noisy = id_keyed_noise_view(a_iq, a_ids, float(eta), probe_seed + 777000, k_eta + 1)
        a_noisy_blocks.append(extract_new_tracks(xa_noisy, a_ids, probe_seed + 800000 + k_eta * 1000))

    tgt_bundle = dict(
        ids=query_ids, a_ids=a_ids, a_indices=ai,
        sfcp_mcldnn=sfcp_mcl_q.astype(np.int64),
        sfcp_cspm=sfcp_cspm_q.astype(np.int64),
    )
    for tr in NEW_TRACKS:
        tgt_bundle[f'{tr}_logits'] = tgt_clean[f'{tr}_logits']
        tgt_bundle[f'{tr}_content'] = tgt_clean[f'{tr}_content']
        tgt_bundle[f'{tr}_phys'] = tgt_clean[f'{tr}_phys']
        tgt_bundle[f'{tr}_a_noisy_content'] = np.stack([b[f'{tr}_content'] for b in a_noisy_blocks], axis=0)
        tgt_bundle[f'{tr}_a_noisy_phys'] = np.stack([b[f'{tr}_phys'] for b in a_noisy_blocks], axis=0)

    # 4) WCP density-ratio weights + PseudoCal Mixup temperatures for the 3 new tracks.
    iw_iq = store.read(iw_fit_ids)
    _, iw_msrc_h = mcl_spec.infer_fn(mcl_src_model, iw_iq, device, inf_b)
    _, cp_msrc_h = mcl_spec.infer_fn(mcl_src_model, cp_x, device, inf_b)
    _, iw_mcdan_h = mcl_spec.infer_fn(mcl_cdan_model, iw_iq, device, inf_b)
    _, cp_mcdan_h = mcl_spec.infer_fn(mcl_cdan_model, cp_x, device, inf_b)
    _, iw_ccdan3_h = cspm_spec.infer_fn(cspm_cdan3_model, iw_iq, device, inf_b)
    _, cp_ccdan3_h = cspm_spec.infer_fn(cspm_cdan3_model, cp_x, device, inf_b)

    wcp_arrs = dict(
        mcldnn_adapt=(iw_mcdan_h, cp_mcdan_h, q_mcdan_h[ai], q_mcdan_h),
        mcldnn_source=(iw_msrc_h, cp_msrc_h, q_msrc_h[ai], q_msrc_h),
        cspmnet_adapt=(iw_ccdan3_h, cp_ccdan3_h, q_ccdan3_h[ai], q_ccdan3_h),
    )
    score_fns = dict(
        mcldnn_adapt=mcl_adapt_score_fn,
        mcldnn_source=mcl_src_score_fn,
        cspmnet_adapt=cspm_adapt_score_fn,
    )

    nuis_data = dict(cp_ids=cp_ids, query_ids=query_ids, a_ids=a_ids, iw_fit_ids=iw_fit_ids)
    wcp_diags, pc_infos = {}, {}
    if dataset in ('rml22', 'migou_mod'):
        mix_seed = int(cfg['mix_seed']) + di * 1000 + (0 if target == 'low' else 100)
    else:
        mix_seed = int(cfg['mix_seed']) + 3000 + 100 * (s_idx * 2 + t_idx)

    for tr in NEW_TRACKS:
        hf, hcp, ha, hq = wcp_arrs[tr]
        all_w, w_diag = fit_wcp_density_ratio(
            hf, ha, np.concatenate((hcp, hq), axis=0),
            c_reg=float(cfg['iw_regularization']),
            min_w=float(cfg['iw_min_weight']),
            max_w=float(cfg['iw_max_weight']),
            seed=int(cfg['iw_seed']),
        )
        nuis_data[f'{tr}_w_cp'] = all_w[:len(cp_ids)]
        nuis_data[f'{tr}_w_query'] = all_w[len(cp_ids):]
        wcp_diags[tr] = w_diag

        a_z = tgt_bundle[f'{tr}_logits'][ai]
        left, right, pseudo = mix_pairs(a_ids, a_z, mix_seed)
        if len(left):
            mixed_iq = np.float32(cfg['mix_ratio']) * a_iq[left] + np.float32(1.0 - float(cfg['mix_ratio'])) * a_iq[right]
            mz = score_fns[tr](mixed_iq)
        else:
            mz = np.empty((0, classes), dtype=np.float32)
        pc_infos[tr] = fit_pseudocal_temperature(mz, pseudo, cfg)

    hashes_after = (
        state_hash(mcl_src_model), state_hash(mcl_ind_model), state_hash(mcl_cdan_model), state_hash(mcl_split_model),
        state_hash(cspm_src_model), state_hash(cspm_ind_model), state_hash(cspm_cdan3_model), state_hash(cspm_split_model),
    )
    assert hashes_before == hashes_after, 'Frozen model weights mutated during probe/nuisance extraction'
    del (
        mcl_src_model, mcl_ind_model, mcl_cdan_model, mcl_split_model,
        cspm_src_model, cspm_ind_model, cspm_cdan3_model, cspm_split_model, bs_model,
    )
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    atomic_npz(src_path, **src_bundle)
    atomic_npz(tgt_path, **tgt_bundle)
    atomic_npz(nuis_path, **nuis_data)
    atomic_npz(da_path, **da_logits_map)
    meta = dict(
        identity=identity, dataset=dataset, seed=seed, source=source, target=target,
        source_sha256=file_hash(src_path),
        target_sha256=file_hash(tgt_path),
        nuisance_sha256=file_hash(nuis_path),
        da_comparison_sha256=file_hash(da_path),
        wcp_diags=wcp_diags,
        pseudocal=pc_infos,
        checkpoints=dict(
            mcldnn_source=src_base['files']['mcldnn_source'],
            mcldnn_ind_teacher=src_base['files']['mcldnn_ind_teacher'],
            mcldnn_cdan_student=dict(path=str(mcl_cdan_ckpt), sha256=file_hash(mcl_cdan_ckpt)),
            mcldnn_split_adapter=dict(path=str(mcl_split_ckpt), sha256=file_hash(mcl_split_ckpt)),
            cspmnet_source=src_base['files']['cspmnet_source'],
            cspmnet_ind_teacher=src_base['files']['cspmnet_ind_teacher'],
            cspmnet_cdan3_student=dict(path=str(cspm_cdan3_ckpt), sha256=file_hash(cspm_cdan3_ckpt)),
            cspmnet_split_adapter=dict(path=str(cspm_split_ckpt), sha256=file_hash(cspm_split_ckpt)),
            cspmnet_phy_cdan=dict(path=str(cspm_phy_ckpt), sha256=file_hash(cspm_phy_ckpt)),
            blindspot=dict(path=str(bs_ckpt), sha256=file_hash(bs_ckpt)),
            **{f'cspmnet_{k}': v for k, v in da_ckpts.items()},
        ),
        target_labels_used=False,
    )
    atomic_json(ready_meta, meta)
    log(f'GPU stage complete: {dataset}, seed={seed}, {source}->{target}')
    return meta


def _train_new_track_phycal_task(
    directory_str: str,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    track: str,
    folds_path_str: str,
    cfg: dict,
    identity: str,
) -> tuple[str, int, str, str, str, dict]:
    """CPU worker: 5-fold PhyCalRankHead (all 4 heads) + View-Simplex EM + nested RPS + 6-level Pinball MLP."""
    directory = Path(directory_str)
    tr_dir = directory / track
    tr_dir.mkdir(parents=True, exist_ok=True)
    cal_npz = tr_dir / 'phycal_calibration.npz'
    cal_json = tr_dir / 'phycal_calibration.json'
    if cal_npz.exists() and cal_json.exists():
        meta = read_json(cal_json)
        if meta['identity'] == identity and file_hash(cal_npz) == meta['sha256']:
            return dataset, seed, source, target, track, meta

    src_bundle = load_npz(directory / 'source_bundles.npz')
    tgt_bundle = load_npz(directory / 'target_bundles.npz')
    cp_ids = src_bundle['ids']
    cp_y = src_bundle['labels'].astype(np.int64)
    n_base = len(cp_ids)
    n_views = len(CHANNEL_VIEWS)
    ai = tgt_bundle['a_indices']
    folds = _load_folds(Path(folds_path_str), int(cfg['n_folds']))

    full_src_c = src_bundle[f'{track}_content']
    full_src_p = src_bundle[f'{track}_phys']
    full_src_s = src_bundle[f'{track}_scores']
    full_src_r = src_bundle[f'{track}_ranks']
    classes = full_src_s.shape[-1]

    full_tgt_c = tgt_bundle[f'{track}_content']
    full_tgt_p = tgt_bundle[f'{track}_phys']
    full_a_nc = tgt_bundle[f'{track}_a_noisy_content']
    full_a_np = tgt_bundle[f'{track}_a_noisy_phys']

    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    di = DATASET_ORDER.index(dataset)
    s_idx = 0 if source in ('low', 'los') else 1
    t_idx = 0 if target in ('low', 'los') else 1
    tr_idx = NEW_TRACKS.index(track)
    base_seed = int(cfg['head_seed_offset']) + di * 100000 + int(seed) * 10000 + (s_idx * 2 + t_idx) * 1000 + tr_idx * 200

    out_arrays = dict(cp_ids=cp_ids, cp_labels=cp_y, query_ids=tgt_bundle['ids'])
    sx_diags = {}
    head_ckpts = {}

    for h_idx, head in enumerate(heads):
        spec = unified_head_spec(head)
        cols = np.asarray(spec['phys_cols'], dtype=np.int64)
        src_p = full_src_p[..., cols]
        tgt_p = full_tgt_p[..., cols]
        a_np = full_a_np[..., cols]

        oof_rp = np.empty((n_views, n_base, classes), dtype=np.float64)
        tgt_fold_preds = []
        ckpts_meta = {}
        for fold in folds:
            k = int(fold['fold'])
            fit_pos = np.searchsorted(cp_ids, fold['fit_ids'])
            sel_pos = np.searchsorted(cp_ids, fold['selection_ids'])
            oof_pos = np.searchsorted(cp_ids, fold['oof_ids'])
            fold_seed = base_seed + h_idx * 50 + k * 7
            ckpt = train_unified_fold_head(
                full_src_c[:, fit_pos], src_p[:, fit_pos], full_src_s[:, fit_pos], full_src_r[:, fit_pos],
                full_src_c[:, sel_pos], src_p[:, sel_pos], full_src_s[:, sel_pos], full_src_r[:, sel_pos],
                full_tgt_c[ai], tgt_p[ai], full_a_nc, a_np,
                cfg, tr_dir / 'heads' / head / f'fold_{k}', identity, fold_seed, head, device='cpu',
            )
            ckpts_meta[f'fold_{k}'] = dict(path=str(ckpt), sha256=file_hash(ckpt))
            oof_c_flat = full_src_c[:, oof_pos].reshape(-1, full_src_c.shape[-1])
            oof_p_flat = src_p[:, oof_pos].reshape(-1, src_p.shape[-1])
            oof_pred = predict_fold_rank_probs(ckpt, oof_c_flat, oof_p_flat, 'cpu')
            oof_rp[:, oof_pos] = oof_pred.reshape(n_views, len(oof_pos), classes)
            tgt_fold_preds.append(predict_fold_rank_probs(ckpt, full_tgt_c, tgt_p, 'cpu'))

        tgt_rp = np.mean(tgt_fold_preds, axis=0)
        head_ckpts[head] = ckpts_meta

        h_seed = base_seed + h_idx * 100 + 77
        w_sx, s_diag = fit_unified_simplex_weights(
            full_src_p, full_tgt_p[ai], head,
            snr_gate_threshold=float(cfg['snr_gate_threshold']),
            em_iters=int(cfg['em_iters']),
            seed=h_seed,
            device='cpu',
        )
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
        out_arrays[f'{head}_recal_oof_rp'] = recal_oof.astype(np.float64)
        out_arrays[f'{head}_recal_tgt_rp'] = recal_tgt.astype(np.float64)
        out_arrays[f'{head}_oof_snr_q'] = oof_sq.astype(np.float64)
        out_arrays[f'{head}_tgt_snr_q'] = tgt_sq.astype(np.float64)
        out_arrays[f'{head}_simplex_weights'] = w_sx.astype(np.float64)
        sx_diags[head] = s_diag

    atomic_npz(cal_npz, **out_arrays)
    meta = dict(
        identity=identity,
        dataset=dataset,
        seed=seed,
        source=source,
        target=target,
        track=track,
        sha256=file_hash(cal_npz),
        simplex_diagnostics=sx_diags,
        head_checkpoints=head_ckpts,
        target_labels_used=False,
    )
    atomic_json(cal_json, meta)
    return dataset, seed, source, target, track, meta


def seal_backbone_context(
    directory: Path,
    dataset: str,
    seed: int,
    source: str,
    target: str,
    batches: dict,
    cfg: dict,
    identity: str,
    ot_pool: ProcessPoolExecutor,
) -> None:
    if (directory / 'sealed.json').exists():
        seal = read_json(directory / 'sealed.json')
        assert seal['identity'] == identity
        for name, sha in seal['hashes'].items():
            assert file_hash(directory / name) == sha
        return

    gpu_meta = read_json(directory / 'gpu_stage.json')
    src_bundle = load_npz(directory / 'source_bundles.npz')
    tgt_bundle = load_npz(directory / 'target_bundles.npz')
    nuis = load_npz(directory / 'nuisance_embeddings.npz')

    cp_ids = src_bundle['ids']
    cp_y = src_bundle['labels'].astype(np.int64)
    query_ids = tgt_bundle['ids']
    heads = tuple(cfg['heads'])
    tracks = tuple(cfg['new_tracks'])
    cov_list = [float(c) for c in cfg['coverages']]
    piv_seed = int(cfg['pivotal_seed'])
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])
    ot_base_seed = int(cfg['ot']['seed'])
    di = DATASET_ORDER.index(dataset)

    files_to_hash: list[Path] = [
        directory / 'gpu_stage.json',
        directory / 'source_bundles.npz',
        directory / 'target_bundles.npz',
        directory / 'nuisance_embeddings.npz',
        directory / 'da_comparison_logits.npz',
    ]

    for tr_idx, track in enumerate(tracks):
        tr_dir = directory / track
        cal = load_npz(tr_dir / 'phycal_calibration.npz')
        cal_meta = read_json(tr_dir / 'phycal_calibration.json')
        assert file_hash(tr_dir / 'phycal_calibration.npz') == cal_meta['sha256']
        files_to_hash.extend([tr_dir / 'phycal_calibration.npz', tr_dir / 'phycal_calibration.json'])

        src_clean_logits = src_bundle[f'{track}_logits'][0]
        src_clean_scores = scores_from_logits(src_clean_logits)
        src_actual = src_clean_scores[np.arange(len(cp_y)), cp_y]
        tgt_logits = tgt_bundle[f'{track}_logits']
        tgt_scores_all = scores_from_logits(tgt_logits)
        sfcp_q = tgt_bundle['sfcp_mcldnn'] if track.startswith('mcldnn') else tgt_bundle['sfcp_cspm']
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
            ids, u = batch['ids'], batch['u']
            pos = np.searchsorted(query_ids, ids)
            np.testing.assert_array_equal(query_ids[pos], ids)
            u_sc = scores_from_logits(tgt_logits[pos[u]])
            ot_futures[batch_seed] = ot_pool.submit(
                _ot_worker, src_actual, u_sc, cfg['ot'],
                ot_base_seed + di * 100000 + int(batch_seed) + tr_idx * 10000 + int(seed) * 100,
            )

        for batch_seed, batch in batches.items():
            ids, u, t = batch['ids'], batch['u'], batch['t']
            pos = np.searchsorted(query_ids, ids)
            np.testing.assert_array_equal(query_ids[pos], ids)
            z = tgt_logits[pos]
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
        identity=identity, dataset=dataset, seed=seed, source=source, target=target,
        hashes={str(p.relative_to(directory)): file_hash(p) for p in files_to_hash},
        checkpoints=gpu_meta['checkpoints'],
        target_labels_used=False, target_U_T_used_for_training=False,
    ))
    log(f'Context sealed: {dataset}, seed={seed}, {source}->{target}')


def run(cfg: dict, predict_only: bool = False, smoke: bool = False) -> Path:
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
            all_ctx = list(backbone_contexts(root, cfg, smoke=smoke))
            src_bases: dict[tuple[str, int, str], dict] = {}
            batches_by_ds: dict[str, dict] = {}

            for ds_name in cfg['datasets']:
                ds_ctxs = [c for c in all_ctx if c[0] == ds_name]
                if not ds_ctxs:
                    continue
                roles, adaptation, batches, query, store, classes, length, prep_dir = prepare_dataset_inputs(ds_name, cfg, root)
                batches_by_ds[ds_name] = batches

                # Phase 1: Train/load source base per (dataset, seed, source).
                atomic_json(root / 'state.json', dict(status='gpu_source_models', dataset=ds_name))
                for seed in cfg['training_seeds']:
                    srcs_needed = sorted({c[2] for c in ds_ctxs if c[1] == int(seed)})
                    for source in srcs_needed:
                        src_bases[(ds_name, int(seed), source)] = prepare_source_base(
                            root / f'seed_{seed}' / ds_name / f'source_{source}',
                            ds_name, int(seed), source, roles[source], store, prep_dir,
                            classes, length, cfg, identity,
                        )

                # Phase 2: Per-context GPU adaptation + DA baselines + physical probe extraction.
                atomic_json(root / 'state.json', dict(status='gpu_adaptation_and_probes', dataset=ds_name, contexts=len(ds_ctxs)))
                for _, seed, source, target, directory in ds_ctxs:
                    prepare_context_gpu(
                        directory, ds_name, seed, source, target,
                        src_bases[(ds_name, seed, source)], roles[source],
                        adaptation[target], query[target], store, prep_dir,
                        classes, length, cfg, identity,
                    )
                del store

            # Phase 3: Parallel CPU 5-fold PhyCalRankHead + View-Simplex + nested RPS + Pinball MLP.
            atomic_json(root / 'state.json', dict(status='cpu_phycal_training', contexts=len(all_ctx)))
            tasks = []
            for ds_name, seed, source, target, directory in all_ctx:
                folds_p = src_bases[(ds_name, seed, source)]['files']['kfold_ids']['path']
                for track in cfg['new_tracks']:
                    tasks.append((str(directory), ds_name, seed, source, target, track, folds_p, cfg, identity))

            mp_ctx = mp.get_context('spawn')
            with ProcessPoolExecutor(max_workers=int(cfg['cpu_workers']), mp_context=mp_ctx, initializer=_cpu_worker_init) as pool:
                futs = [pool.submit(_train_new_track_phycal_task, *t) for t in tasks]
                done = 0
                for fut in as_completed(futs):
                    ds_d, s_d, src_d, tgt_d, tr_d, _ = fut.result()
                    done += 1
                    log(f'PhyCal CPU [{done}/{len(tasks)}]: {ds_d} seed={s_d} {src_d}->{tgt_d} ({tr_d})')

            # Phase 4: Parallel OT-CP + seal unlabeled predictions.
            atomic_json(root / 'state.json', dict(status='sealing_predictions', contexts=len(all_ctx)))
            with ProcessPoolExecutor(max_workers=int(cfg['cpu_workers']), mp_context=mp_ctx, initializer=_cpu_worker_init) as ot_pool:
                for ds_name, seed, source, target, directory in all_ctx:
                    seal_backbone_context(
                        directory, ds_name, seed, source, target,
                        batches_by_ds[ds_name][target], cfg, identity, ot_pool,
                    )

            seals = {str((d / 'sealed.json').relative_to(root)): file_hash(d / 'sealed.json') for *_, d in all_ctx}
            atomic_json(root / 'predictions_sealed.json', dict(
                identity=identity,
                hashes=seals,
                contexts=len(seals),
                new_tracks=list(cfg['new_tracks']),
                da_comparison_methods=list(cfg['da_comparison_methods']),
                heads=list(cfg['heads']),
                coverages=[float(c) for c in cfg['coverages']],
                target_labels_used=False,
            ))
            atomic_json(root / 'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))
            log(f'All {len(seals)} contexts globally sealed (zero target labels used).')

        if not predict_only:
            from scripts.evaluate_phycal_backbones import evaluate
            evaluate(root, cfg, smoke=smoke)
    return root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/phycal_backbones.yaml')
    parser.add_argument('--predict-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = configuration(args.config)
    with threadpool_limits(limits=int(cfg['threads'])):
        run(cfg, predict_only=args.predict_only, smoke=args.smoke)


if __name__ == '__main__':
    main()
