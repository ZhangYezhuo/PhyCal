"""Post-seal exhaustive replay, isolated target-label references (Target-LAC/APS/RAPS),
CSPMNet domain-adaptation accuracy comparison (PhyAdapt vs CDAN-m / DANN-m / MCC-m / CDAN-3ep / Adapt / Src),
and unified 7-track calibration evaluation (merging sealed ResNet18-Src/Adapt and CSPMNet-Src/PhyAdapt read-only)
for phycal_backbones_v1.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.phycal_backbones import backbone_contexts, configuration
from cpamc.phycal_baselines import aps_raps_scores
from cpamc.phycal_track import compute_track_batch_predictions, unified_head_spec
from cpamc.rank_calibration import rank_to_class
from cpamc.scores import conformal_quantile
from cpamc.uda_shift_baselines import decode_threshold, threshold_record
from cpamc.uda_cdan_sfcp import load_npz
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.utils import atomic_json, atomic_npz, file_hash, log, read_json
from scripts.report_tables import aggregate, write_csv


def _macro_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(int(num_classes)):
        tp = float(np.sum((preds == c) & (targets == c)))
        fp = float(np.sum((preds == c) & (targets != c)))
        fn = float(np.sum((preds != c) & (targets == c)))
        denom = 2.0 * tp + fp + fn
        if np.any(targets == c):
            f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def verify_predictions(root: Path, cfg: dict, smoke: bool = False) -> None:
    """Exhaustive post-seal deterministic replay of every threshold & prediction mask across all new tracks."""
    protocol = read_json(root / 'protocol.json')
    seal = read_json(root / 'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha, f'Implementation changed after sealing: {path}'

    tracks = tuple(cfg['new_tracks'])
    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    piv_seed = int(cfg['pivotal_seed'])
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])

    ctx_list = list(backbone_contexts(root, cfg, smoke=smoke))
    replay_count = 0

    for ds_name, seed, source, target, directory in ctx_list:
        local_p = directory / 'sealed.json'
        assert file_hash(local_p) == seal['hashes'][str(local_p.relative_to(root))]
        local = read_json(local_p)
        assert not local['target_labels_used']
        for name, sha in local['hashes'].items():
            assert file_hash(directory / name) == sha

        gpu_meta = read_json(directory / 'gpu_stage.json')
        src_bundle = load_npz(directory / 'source_bundles.npz')
        tgt_bundle = load_npz(directory / 'target_bundles.npz')
        nuis = load_npz(directory / 'nuisance_embeddings.npz')
        cp_ids = src_bundle['ids']
        cp_y = src_bundle['labels'].astype(np.int64)
        query_ids = tgt_bundle['ids']
        batches = [int(b) for b in cfg['datasets'][ds_name]['batches']]

        for track in tracks:
            tr_dir = directory / track
            cal = load_npz(tr_dir / 'phycal_calibration.npz')
            cal_meta = read_json(tr_dir / 'phycal_calibration.json')
            src_clean_logits = src_bundle[f'{track}_logits'][0]
            tgt_logits = tgt_bundle[f'{track}_logits']
            tgt_scores_all = scores_from_logits(tgt_logits)
            classes = tgt_logits.shape[1]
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

            for batch in batches:
                ppath = tr_dir / 'predictions' / f'{batch}.npz'
                pf = load_npz(ppath)
                pinfo = read_json(ppath.with_suffix('.json'))
                ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
                pos = np.searchsorted(query_ids, ids)
                np.testing.assert_array_equal(query_ids[pos], ids)

                u_cal_h = {h: tgt_cls[h][pos[u]] for h in heads}
                t_cal_h = {h: tgt_cls[h][pos[t]] for h in heads}
                u_sq_h = {h: tgt_sq_map[h][:, pos[u]] for h in heads}
                t_sq_h = {h: tgt_sq_map[h][:, pos[t]] for h in heads}

                exp_recs, exp_masks = compute_track_batch_predictions(
                    track, heads, src_clean_logits, cp_y, cp_ids, w_cp,
                    z[u], z[t], ids[u], ids[t], w_q[pos[t]],
                    pf['sfcp_ind_u'], pf['ot_weights'], pinfo['ot_diagnostics'],
                    gpu_meta['pseudocal'][track], gpu_meta['wcp_diags'][track],
                    u_cal_h, t_cal_h, u_sq_h, t_sq_h,
                    src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                    sx_w, sx_d, cov_list, piv_seed, aps_seed, raps_k, raps_reg,
                )
                assert pinfo['records'] == exp_recs, f'Record replay mismatch in {ppath}'
                stored_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                np.testing.assert_array_equal(stored_masks, exp_masks)
                replay_count += len(exp_recs)

    atomic_json(root / 'validation.json', dict(
        contexts=len(ctx_list),
        new_tracks=list(tracks),
        heads=list(heads),
        coverages=cov_list,
        prediction_and_threshold_replays=replay_count,
        target_labels_used_for_fitting=False,
    ))
    log(f'phycal_backbones_v1 replay verified: {replay_count} working points (0 errors)')


def build_isolated_references(root: Path, cfg: dict, smoke: bool = False) -> None:
    verify_predictions(root, cfg, smoke=smoke)
    if (root / 'references_sealed.json').exists():
        for name, sha in read_json(root / 'references_sealed.json')['hashes'].items():
            assert file_hash(root / name) == sha
        return

    tracks = tuple(cfg['new_tracks'])
    cov_list = [float(c) for c in cfg['coverages']]
    budget = int(cfg['reference_budget'])
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])

    labels_by_ds = {}
    for ds_name in cfg['datasets']:
        with np.load(Path(cfg['prepared_root']) / ds_name / 'metadata.npz') as mf:
            labels_by_ds[ds_name] = mf['labels']

    hashes, count = {}, 0
    for ds_name, seed, source, target, directory in backbone_contexts(root, cfg, smoke=smoke):
        labels = labels_by_ds[ds_name]
        batches = [int(b) for b in cfg['datasets'][ds_name]['batches']]
        for track in tracks:
            for batch in batches:
                pf = load_npz(directory / track / 'predictions' / f'{batch}.npz', ('ids', 'u', 't', 'logits'))
                ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
                assert len(u) == budget
                uy = labels[ids[u]]

                s_lac = scores_from_logits(z)
                s_aps = aps_raps_scores(z, ids, aps_seed, 'aps')
                s_raps = aps_raps_scores(z, ids, aps_seed, 'raps', raps_k=raps_k, raps_reg=raps_reg)

                u_lac, u_aps, u_raps = s_lac[u, uy], s_aps[u, uy], s_raps[u, uy]
                recs, masks = [], []
                for nom in cov_list:
                    for m_name, sp, u_act, t_sc, diag in (
                        ('target_lac', 'marginal', u_lac, s_lac[t], {}),
                        ('target_aps', 'aps', u_aps, s_aps[t], {}),
                        ('target_raps', 'raps', u_raps, s_raps[t], dict(k=raps_k, reg=raps_reg)),
                    ):
                        thr = conformal_quantile(u_act, 1.0 - nom)
                        rec = dict(
                            scorer=track, head='reference', method=m_name, score_space=sp,
                            nominal=float(nom), budget=budget, **threshold_record(thr), diagnostics=diag,
                        )
                        recs.append(rec)
                        masks.append(t_sc <= decode_threshold(rec))

                dest = directory / track / 'references' / f'{batch}.npz'
                atomic_npz(dest, ids=ids[t], packed_sets=np.packbits(np.stack(masks, axis=0), axis=2))
                atomic_json(dest.with_suffix('.json'), dict(records=recs, T_labels_used=False, isolated_post_seal=True))
                count += len(recs)
                for p in (dest, dest.with_suffix('.json')):
                    hashes[str(p.relative_to(root))] = file_hash(p)

    atomic_json(root / 'references_sealed.json', dict(
        hashes=hashes, working_points=count, T_labels_used=False, isolated_post_seal=True,
    ))
    atomic_json(root / 'state.json', dict(status='references_sealed', working_points=count))
    log(f'phycal_backbones_v1 isolated references sealed: {count} working points')


def _load_sealed_parent_rows_for_context(
    ds_name: str,
    seed: int,
    source: str,
    target: str,
    batches: list[int],
    labels: np.ndarray,
    snrs: np.ndarray,
    cfg: dict,
) -> list[dict]:
    """Strictly read-only extraction of per-batch evaluation rows for the 4 already-sealed tracks:
      - resnet18_adapt (sealed split_cdan)
      - resnet18_source (sealed original)
      - cspmnet_source (sealed cspmnet_source)
      - cspmnet_phy_cdan (sealed CSPMNet-PhyAdapt)
    """
    is_cross = int(source != target)
    scenario = f'{source}_to_{target}'
    track_rename = dict(
        split_cdan='resnet18_adapt',
        original='resnet18_source',
        cspmnet_source='cspmnet_source',
        cspmnet_phy_cdan='cspmnet_phy_cdan',
    )
    rows: list[dict] = []

    def _emit(parent_track: str, batch: int, rec: dict, msk: np.ndarray, head_label: str, top1: float, ty: np.ndarray, tsnr: np.ndarray, classes: int):
        m = calibration_metrics(msk, ty, float(rec['nominal']))
        cls_cov = [float(msk[ty == c, c].mean()) for c in range(classes) if np.any(ty == c)]
        snr_cov = [float(msk[tsnr == sv, ty[tsnr == sv]].mean()) for sv in sorted(np.unique(tsnr))]
        rows.append(dict(
            dataset=ds_name, source=source, target=target, scenario=scenario,
            is_cross=is_cross, training_seed=seed, batch_seed=batch,
            scorer=track_rename[parent_track], parent_track=parent_track,
            head=head_label, method=rec['method'],
            score_space=rec['score_space'], nominal=float(rec['nominal']),
            budget=int(rec['budget']), top1_accuracy=top1,
            worst_class_coverage=min(cls_cov),
            snr_spread_pp=100.0 * (max(snr_cov) - min(snr_cov)),
            demod_compute_saving_pct=100.0 * (1.0 - float(m['ass']) / float(classes)),
            **m,
        ))

    if ds_name == 'multipath_ota':
        ota_dir = Path(cfg['ota_root']) / f'seed_{seed}' / f'{source}_to_{target}'
        for p_tr in ('split_cdan', 'original', 'cspmnet_source', 'cspmnet_phy_cdan'):
            for b in batches:
                pf = load_npz(ota_dir / p_tr / 'predictions' / f'{b}.npz', ('ids', 't', 'logits', 'packed_sets'))
                pinfo = read_json(ota_dir / p_tr / 'predictions' / f'{b}.json')
                ids, t, z = pf['ids'], pf['t'], pf['logits']
                classes = z.shape[1]
                ty, tsnr = labels[ids[t]], snrs[ids[t]]
                top1 = float((z[t].argmax(axis=1) == ty).mean())
                masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(pinfo['records'], masks):
                    _emit(p_tr, b, rec, msk, rec['head'], top1, ty, tsnr, classes)

                rf = load_npz(ota_dir / p_tr / 'references' / f'{b}.npz')
                rinfo = read_json(ota_dir / p_tr / 'references' / f'{b}.json')
                rmasks = np.unpackbits(rf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(rinfo['records'], rmasks):
                    _emit(p_tr, b, rec, msk, 'reference', top1, ty, tsnr, classes)
        return rows

    rel = Path(f'seed_{seed}') / ds_name / source / target
    ma_dir = Path(cfg['multialpha_root']) / rel
    lite_dir = Path(cfg['lite_root']) / rel
    base_dir = Path(cfg['baselines_root']) / rel
    for p_tr in ('split_cdan', 'original', 'cspmnet_source', 'cspmnet_phy_cdan'):
        for b in batches:
            mpf = load_npz(ma_dir / p_tr / 'predictions' / f'{b}.npz', ('ids', 't', 'logits', 'packed_sets'))
            minfo = read_json(ma_dir / p_tr / 'predictions' / f'{b}.json')
            ids, t, z = mpf['ids'], mpf['t'], mpf['logits']
            classes = z.shape[1]
            ty, tsnr = labels[ids[t]], snrs[ids[t]]
            top1 = float((z[t].argmax(axis=1) == ty).mean())
            mmasks = np.unpackbits(mpf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            for rec, msk in zip(minfo['records'], mmasks):
                _emit(p_tr, b, rec, msk, rec['head'], top1, ty, tsnr, classes)

            lpf = load_npz(lite_dir / p_tr / 'predictions' / f'{b}.npz', ('packed_sets',))
            linfo = read_json(lite_dir / p_tr / 'predictions' / f'{b}.json')
            lmasks = np.unpackbits(lpf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            for rec, msk in zip(linfo['records'], lmasks):
                if rec['head'] in ('phy_analytic_lite', 'phy_zero_probe'):
                    _emit(p_tr, b, rec, msk, rec['head'], top1, ty, tsnr, classes)

            bpf = load_npz(base_dir / p_tr / 'predictions' / f'{b}.npz', ('packed_sets',))
            binfo = read_json(base_dir / p_tr / 'predictions' / f'{b}.json')
            bmasks = np.unpackbits(bpf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            for rec, msk in zip(binfo['records'], bmasks):
                _emit(p_tr, b, rec, msk, 'baseline', top1, ty, tsnr, classes)

            rpf = load_npz(base_dir / p_tr / 'references' / f'{b}.npz', ('packed_sets',))
            rinfo = read_json(base_dir / p_tr / 'references' / f'{b}.json')
            rmasks = np.unpackbits(rpf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            for rec, msk in zip(rinfo['records'], rmasks):
                _emit(p_tr, b, rec, msk, 'reference', top1, ty, tsnr, classes)
    return rows


def evaluate(root: Path, cfg: dict, smoke: bool = False) -> None:
    build_isolated_references(root, cfg, smoke=smoke)

    new_tracks = tuple(cfg['new_tracks'])
    heads = tuple(cfg['heads'])

    meta_by_ds = {}
    for ds_name in cfg['datasets']:
        prep_dir = Path(cfg['prepared_root']) / ds_name
        with np.load(prep_dir / 'metadata.npz') as mf:
            labels = mf['labels']
            snrs = mf['snr'] if 'snr' in mf else mf['snrs']
        man = read_json(prep_dir / 'manifest.json')
        meta_by_ds[ds_name] = (labels, snrs, man['classes'])

    new_rows, merged_rows, diag_rows, da_acc_rows = [], [], [], []
    ctx_list = list(backbone_contexts(root, cfg, smoke=smoke))

    for ds_name, seed, source, target, directory in ctx_list:
        labels, snrs, class_names = meta_by_ds[ds_name]
        classes = len(class_names)
        batches = [int(b) for b in cfg['datasets'][ds_name]['batches']]
        gpu_meta = read_json(directory / 'gpu_stage.json')
        src_bundle = load_npz(directory / 'source_bundles.npz')
        tgt_bundle = load_npz(directory / 'target_bundles.npz')
        nuis = load_npz(directory / 'nuisance_embeddings.npz')
        da_npz = load_npz(directory / 'da_comparison_logits.npz')
        cp_y = src_bundle['labels'].astype(np.int64)
        query_ids = tgt_bundle['ids']
        is_cross = int(source != target)
        scenario = f'{source}_to_{target}'

        # 1) Evaluate new calibration tracks (mcldnn_adapt, mcldnn_source, cspmnet_adapt).
        for track in new_tracks:
            src_top1 = float((src_bundle[f'{track}_logits'][0].argmax(axis=1) == cp_y).mean())
            cal_meta = read_json(directory / track / 'phycal_calibration.json')
            w_cp = nuis[f'{track}_w_cp']
            ess_wcp = float(w_cp.sum() ** 2 / max(float(np.square(w_cp).sum()), 1e-18))

            batch_accs = []
            for batch in batches:
                pf = load_npz(directory / track / 'predictions' / f'{batch}.npz', ('ids', 'u', 't', 'logits', 'packed_sets'))
                pinfo = read_json(directory / track / 'predictions' / f'{batch}.json')
                ids, t, z = pf['ids'], pf['t'], pf['logits']
                ty, tsnr = labels[ids[t]], snrs[ids[t]]
                top1 = float((z[t].argmax(axis=1) == ty).mean())
                batch_accs.append(top1)

                def _emit_row(rec: dict, msk: np.ndarray, head_label: str):
                    m = calibration_metrics(msk, ty, float(rec['nominal']))
                    cls_cov = [float(msk[ty == c, c].mean()) for c in range(classes) if np.any(ty == c)]
                    snr_cov = [float(msk[tsnr == sv, ty[tsnr == sv]].mean()) for sv in sorted(np.unique(tsnr))]
                    row = dict(
                        dataset=ds_name, source=source, target=target, scenario=scenario,
                        is_cross=is_cross, training_seed=seed, batch_seed=batch,
                        scorer=track, parent_track=track, head=head_label, method=rec['method'],
                        score_space=rec['score_space'], nominal=float(rec['nominal']),
                        budget=int(rec['budget']), top1_accuracy=top1,
                        worst_class_coverage=min(cls_cov),
                        snr_spread_pp=100.0 * (max(snr_cov) - min(snr_cov)),
                        demod_compute_saving_pct=100.0 * (1.0 - float(m['ass']) / float(classes)),
                        **m,
                    )
                    new_rows.append(row)
                    merged_rows.append(row)

                masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(pinfo['records'], masks):
                    _emit_row(rec, msk, rec['head'])

                rf = load_npz(directory / track / 'references' / f'{batch}.npz')
                rinfo = read_json(directory / track / 'references' / f'{batch}.json')
                rmasks = np.unpackbits(rf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(rinfo['records'], rmasks):
                    _emit_row(rec, msk, 'reference')

            for head in heads:
                sd = cal_meta['simplex_diagnostics'][head]
                diag_rows.append(dict(
                    dataset=ds_name, source=source, target=target, scenario=scenario,
                    is_cross=is_cross, training_seed=seed, scorer=track, head=head,
                    source_cp_top1=src_top1, target_T_top1=float(np.mean(batch_accs)),
                    delta_snr_sd=float(sd['delta_snr_sd']),
                    semigroup_projected_clean=bool(sd['semigroup_projected_clean']),
                    pi_clean=float(sd['view_weights'][0]),
                    pi_awgn=float(sum(sd['view_weights'][1:6])),
                    pi_fading=float(sum(sd['view_weights'][6:])) if len(sd['view_weights']) > 6 else 0.0,
                    ess_wcp=ess_wcp,
                    pseudocal_temperature=float(gpu_meta['pseudocal'][track]['temperature']),
                ))

        # 2) Merge sealed parent tracks read-only for unified 7-track reporting.
        merged_rows.extend(_load_sealed_parent_rows_for_context(
            ds_name, seed, source, target, batches, labels, snrs, cfg,
        ))

        # 3) Evaluate CSPMNet DA accuracy comparison across all target T batches.
        da_variants = (
            ('cspmnet_source', 'CSPMNet-Src'),
            ('cspmnet_cdan3', 'CSPMNet-CDAN-3ep'),
            ('cspmnet_adapt', 'CSPMNet-Adapt'),
            ('cspmnet_cdan_m', 'CSPMNet-CDAN-m'),
            ('cspmnet_dann_m', 'CSPMNet-DANN-m'),
            ('cspmnet_mcc_m', 'CSPMNet-MCC-m'),
            ('cspmnet_phy_cdan', 'CSPMNet-PhyAdapt'),
        )
        for batch in batches:
            pf = load_npz(directory / 'cspmnet_adapt' / 'predictions' / f'{batch}.npz', ('ids', 'u', 't'))
            ids, u, t = pf['ids'], pf['u'], pf['t']
            pos = np.searchsorted(query_ids, ids)
            np.testing.assert_array_equal(query_ids[pos], ids)
            uy = labels[ids[u]]
            ty = labels[ids[t]]

            phy_z = da_npz['cspmnet_phy_cdan_logits'][pos]
            phy_top1 = float((phy_z[t].argmax(axis=1) == ty).mean())

            for var_key, var_label in da_variants:
                vz = da_npz[f'{var_key}_logits'][pos]
                preds_t = vz[t].argmax(axis=1)
                top1 = float((preds_t == ty).mean())
                mf1 = _macro_f1(preds_t, ty, classes)
                # Also compute isolated Target-LAC 90% ASS to measure classifier efficiency frontier
                s_lac = scores_from_logits(vz)
                thr90 = conformal_quantile(s_lac[u, uy], 0.10)
                ass90 = float((s_lac[t] <= thr90).sum(axis=1).mean())
                da_acc_rows.append(dict(
                    dataset=ds_name, source=source, target=target, scenario=scenario,
                    is_cross=is_cross, training_seed=seed, batch_seed=batch,
                    da_variant=var_key, da_label=var_label,
                    top1_accuracy=top1,
                    top1_pct=100.0 * top1,
                    macro_f1=mf1,
                    macro_f1_pct=100.0 * mf1,
                    phyadapt_gain_pp=100.0 * (phy_top1 - top1),
                    target_lac_90_ass=ass90,
                ))

    reports = root / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    agg_metrics = (
        'coverage', 'ass', 'signed_error_pp', 'absolute_error_pp',
        'undercoverage_pp', 'empty_rate', 'singleton_rate',
        'top1_accuracy', 'worst_class_coverage', 'snr_spread_pp', 'demod_compute_saving_pct',
    )

    # New tracks summaries
    new_per_seed = aggregate(new_rows, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'training_seed', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    new_across = aggregate(new_per_seed, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    new_cross = aggregate([r for r in new_per_seed if int(r['is_cross']) == 1], ('dataset', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)

    # Merged 7-track summaries
    merged_per_seed = aggregate(merged_rows, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'training_seed', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    merged_across = aggregate(merged_per_seed, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    merged_cross_by_ds = aggregate([r for r in merged_per_seed if int(r['is_cross']) == 1], ('dataset', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    merged_all_by_ds = aggregate(merged_per_seed, ('dataset', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    merged_cross_global = aggregate([r for r in merged_per_seed if int(r['is_cross']) == 1], ('scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)

    # DA accuracy comparison summaries
    da_metrics = ('top1_accuracy', 'top1_pct', 'macro_f1', 'macro_f1_pct', 'phyadapt_gain_pp', 'target_lac_90_ass')
    da_per_seed = aggregate(da_acc_rows, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'training_seed', 'da_variant', 'da_label'), da_metrics)
    da_across = aggregate(da_per_seed, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'da_variant', 'da_label'), da_metrics)
    da_cross_by_ds = aggregate([r for r in da_per_seed if int(r['is_cross']) == 1], ('dataset', 'da_variant', 'da_label'), da_metrics)
    da_cross_global = aggregate([r for r in da_per_seed if int(r['is_cross']) == 1], ('da_variant', 'da_label'), da_metrics)

    write_csv(reports / 'new_tracks_per_seed.csv', new_per_seed)
    write_csv(reports / 'new_tracks_across_seeds.csv', new_across)
    write_csv(reports / 'new_tracks_cross_domain_by_dataset.csv', new_cross)
    write_csv(reports / 'merged_7tracks_across_seeds.csv', merged_across)
    write_csv(reports / 'merged_7tracks_cross_domain_by_dataset.csv', merged_cross_by_ds)
    write_csv(reports / 'merged_7tracks_all_scenarios_by_dataset.csv', merged_all_by_ds)
    write_csv(reports / 'merged_7tracks_cross_domain_global.csv', merged_cross_global)
    write_csv(reports / 'cspmnet_da_comparison_per_seed.csv', da_per_seed)
    write_csv(reports / 'cspmnet_da_comparison_across_seeds.csv', da_across)
    write_csv(reports / 'cspmnet_da_comparison_cross_domain_by_dataset.csv', da_cross_by_ds)
    write_csv(reports / 'cspmnet_da_comparison_cross_domain_global.csv', da_cross_global)
    write_csv(reports / 'diagnostics.csv', diag_rows)

    summary = dict(
        contexts=len(ctx_list),
        new_working_points=len(new_rows),
        merged_working_points=len(merged_rows),
        da_comparison_evaluations=len(da_acc_rows),
        cspmnet_da_cross_domain_by_dataset={
            f'{r["dataset"]}/{r["da_variant"]}': dict(
                label=r['da_label'],
                top1_pct=round(float(r['top1_pct']), 2),
                macro_f1_pct=round(float(r['macro_f1_pct']), 2),
                phyadapt_gain_pp=round(float(r['phyadapt_gain_pp']), 2),
                target_lac_90_ass=round(float(r['target_lac_90_ass']), 3),
            )
            for r in da_cross_by_ds
        },
        cspmnet_da_cross_domain_global={
            r['da_variant']: dict(
                label=r['da_label'],
                top1_pct=round(float(r['top1_pct']), 2),
                macro_f1_pct=round(float(r['macro_f1_pct']), 2),
                phyadapt_gain_pp=round(float(r['phyadapt_gain_pp']), 2),
                target_lac_90_ass=round(float(r['target_lac_90_ass']), 3),
            )
            for r in da_cross_global
        },
        merged_cross_90_by_dataset={
            f'{r["dataset"]}/{r["scorer"]}/{r["method"]}': dict(
                coverage=round(100.0 * float(r['coverage']), 2),
                mae_pp=round(float(r['absolute_error_pp']), 3),
                ass=round(float(r['ass']), 3),
                worst_class=round(100.0 * float(r['worst_class_coverage']), 2),
                snr_spread_pp=round(float(r['snr_spread_pp']), 2),
                demod_saving_pct=round(float(r['demod_compute_saving_pct']), 2),
                top1_accuracy=round(100.0 * float(r['top1_accuracy']), 2),
            )
            for r in merged_cross_by_ds if abs(float(r['nominal']) - 0.90) < 1e-6
        },
        merged_cross_99_by_dataset={
            f'{r["dataset"]}/{r["scorer"]}/{r["method"]}': dict(
                coverage=round(100.0 * float(r['coverage']), 2),
                mae_pp=round(float(r['absolute_error_pp']), 3),
                ass=round(float(r['ass']), 3),
                demod_saving_pct=round(float(r['demod_compute_saving_pct']), 2),
            )
            for r in merged_cross_by_ds if abs(float(r['nominal']) - 0.99) < 1e-6
        },
    )
    atomic_json(reports / 'phycal_backbones_v1_summary.json', summary)
    atomic_json(root / 'state.json', dict(
        status='complete',
        new_working_points=len(new_rows),
        merged_working_points=len(merged_rows),
        da_comparison_evaluations=len(da_acc_rows),
    ))
    log(f'phycal_backbones_v1 evaluation complete: {len(new_rows)} new + {len(merged_rows)} merged working points written to {reports}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/phycal_backbones.yaml')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = configuration(args.config)
    evaluate(Path(cfg['artifact_root']), cfg, smoke=args.smoke)


if __name__ == '__main__':
    main()
