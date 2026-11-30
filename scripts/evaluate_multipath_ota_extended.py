"""Post-seal exhaustive 0-error replay, isolated target-label references (Target-LAC/APS/RAPS),
standalone 10-batch Multipath OTA reports, and unified 3-benchmark (all 10 batches) 7-track
and CSPMNet UDA comparison reports for `phycal_multipath_ota_10b_v1`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.phycal_backbones import NEW_TRACKS
from cpamc.phycal_baselines import aps_raps_scores
from cpamc.multipath_ota_extended import ALL_7_TRACKS, configuration
from cpamc.multipath_ota import ota_contexts
from cpamc.phycal_track import (
    SIM2REAL_TRACKS as OTA_TRACKS,
    _cpu_worker_init,
    compute_track_batch_predictions,
    unified_head_spec,
)
from cpamc.rank_calibration import rank_to_class
from cpamc.scores import conformal_quantile
from cpamc.uda_shift_baselines import decode_threshold, threshold_record
from cpamc.uda_cdan_sfcp import load_npz
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.utils import atomic_json, atomic_npz, file_hash, log, read_json
from scripts.report_tables import aggregate, write_csv
from scripts.evaluate_phycal_backbones import _macro_f1


TRACK_RENAME = dict(
    split_cdan='resnet18_adapt',
    original='resnet18_source',
    cspmnet_source='cspmnet_source',
    cspmnet_phy_cdan='cspmnet_phy_cdan',
    mcldnn_adapt='mcldnn_adapt',
    mcldnn_source='mcldnn_source',
    cspmnet_adapt='cspmnet_adapt',
)


def _selected_contexts(root: Path, cfg: dict, smoke: bool = False):
    ctxs = list(ota_contexts(root, cfg))
    if smoke:
        ctxs = [c for c in ctxs if c[1] == 'los' and c[2] == 'multipath']
    return ctxs


def _replay_context_worker(args: tuple) -> int:
    root_str, seed, source, target, dir_str, cfg, expected_seal_hash = args
    root = Path(root_str)
    directory = Path(dir_str)
    local_p = directory / 'sealed.json'
    assert file_hash(local_p) == expected_seal_hash
    local = read_json(local_p)
    assert not local['target_labels_used']
    for name, sha in local['hashes'].items():
        assert file_hash(directory / name) == sha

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
    piv_seed = int(cfg['pivotal_seed'])
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])
    replay_count = 0

    for track in ALL_7_TRACKS:
        src_bundle = ota_src if track in OTA_TRACKS else bb_src
        cp_ids = src_bundle['ids'].astype(np.int64)
        cp_y = src_bundle['labels'].astype(np.int64)

        tr_dir = directory / track
        cal = load_npz(tr_dir / 'phycal_calibration_10b.npz')
        cal_meta = read_json(tr_dir / 'phycal_calibration_10b.json')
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

        for batch in cfg['seeds']:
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
            assert pinfo['records'] == exp_recs, f'Record replay mismatch: {ppath}'
            stored_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            np.testing.assert_array_equal(stored_masks, exp_masks)
            replay_count += len(exp_recs)

    return replay_count


def verify_predictions(root: Path, cfg: dict, smoke: bool = False) -> int:
    protocol = read_json(root / 'protocol.json')
    seal = read_json(root / 'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha, f'Implementation changed after sealing: {path}'

    ctx_list = _selected_contexts(root, cfg, smoke=smoke)
    tasks = [
        (str(root), seed, source, target, str(directory), cfg, seal['hashes'][str((directory / 'sealed.json').relative_to(root))])
        for seed, source, target, directory in ctx_list
    ]
    t0 = time.monotonic()
    total_replayed = 0
    mp_ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=int(cfg['cpu_workers']), mp_context=mp_ctx, initializer=_cpu_worker_init) as pool:
        futs = [pool.submit(_replay_context_worker, t) for t in tasks]
        for fut in as_completed(futs):
            total_replayed += int(fut.result())

    atomic_json(root / 'validation.json', dict(
        contexts=len(ctx_list),
        tracks=list(ALL_7_TRACKS),
        heads=list(cfg['heads']),
        seeds=[int(b) for b in cfg['seeds']],
        coverages=[float(c) for c in cfg['coverages']],
        prediction_and_threshold_replays=total_replayed,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        target_labels_used_for_fitting=False,
    ))
    log(f'10b exhaustive replay PASSED: {total_replayed} working points (0 errors) in {time.monotonic() - t0:.1f}s')
    return total_replayed


def build_isolated_references(root: Path, cfg: dict, smoke: bool = False) -> None:
    verify_predictions(root, cfg, smoke=smoke)
    if (root / 'references_sealed.json').exists():
        for name, sha in read_json(root / 'references_sealed.json')['hashes'].items():
            assert file_hash(root / name) == sha
        return

    cov_list = [float(c) for c in cfg['coverages']]
    budget = int(cfg['reference_budget'])
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])
    with np.load(Path(cfg['prepared_root']) / cfg['dataset'] / 'metadata.npz') as mf:
        labels = mf['labels']

    hashes, count = {}, 0
    for seed, source, target, directory in _selected_contexts(root, cfg, smoke=smoke):
        for track in ALL_7_TRACKS:
            for batch in cfg['seeds']:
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
    log(f'10b isolated references sealed: {count} working points')


def _read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def _coerce_numeric_row(row: dict, int_keys: tuple[str, ...], float_keys: tuple[str, ...]) -> dict:
    out = dict(row)
    for k in int_keys:
        if k in out:
            out[k] = int(out[k])
    for k in float_keys:
        if k in out:
            out[k] = float(out[k])
    return out


def evaluate(root: Path, cfg: dict, smoke: bool = False) -> None:
    build_isolated_references(root, cfg, smoke=smoke)

    prep_dir = Path(cfg['prepared_root']) / cfg['dataset']
    with np.load(prep_dir / 'metadata.npz') as mf:
        labels = mf['labels']
        snrs = mf['snr']
    classes = len(read_json(prep_dir / 'manifest.json')['classes'])

    ota_rows: list[dict] = []
    merged_ota_rows: list[dict] = []
    da_ota_rows: list[dict] = []
    ctx_list = _selected_contexts(root, cfg, smoke=smoke)

    for seed, source, target, directory in ctx_list:
        is_cross = int(source != target)
        scenario = f'{source}_to_{target}'
        tgt_bundle = load_npz(directory / 'target_bundles_10b.npz', ('ids',))
        query_ids = tgt_bundle['ids'].astype(np.int64)
        da_npz = load_npz(directory / 'da_comparison_logits_10b.npz')

        for track in ALL_7_TRACKS:
            for batch in cfg['seeds']:
                pf = load_npz(directory / track / 'predictions' / f'{batch}.npz', ('ids', 'u', 't', 'logits', 'packed_sets'))
                pinfo = read_json(directory / track / 'predictions' / f'{batch}.json')
                ids, t, z = pf['ids'], pf['t'], pf['logits']
                ty, tsnr = labels[ids[t]], snrs[ids[t]]
                top1 = float((z[t].argmax(axis=1) == ty).mean())

                def _emit(rec: dict, msk: np.ndarray, head_label: str):
                    m = calibration_metrics(msk, ty, float(rec['nominal']))
                    cls_cov = [float(msk[ty == c, c].mean()) for c in range(classes) if np.any(ty == c)]
                    snr_cov = [float(msk[tsnr == sv, ty[tsnr == sv]].mean()) for sv in sorted(np.unique(tsnr))]
                    row = dict(
                        dataset='multipath_ota', source=source, target=target, scenario=scenario,
                        is_cross=is_cross, training_seed=seed, batch_seed=int(batch),
                        scorer=TRACK_RENAME[track], parent_track=track,
                        head=head_label, method=rec['method'],
                        score_space=rec['score_space'], nominal=float(rec['nominal']),
                        budget=int(rec['budget']), top1_accuracy=top1,
                        worst_class_coverage=min(cls_cov),
                        snr_spread_pp=100.0 * (max(snr_cov) - min(snr_cov)),
                        demod_compute_saving_pct=100.0 * (1.0 - float(m['ass']) / float(classes)),
                        **m,
                    )
                    merged_ota_rows.append(row)
                    if track in OTA_TRACKS:
                        ota_row = dict(row, scorer=track)
                        ota_rows.append(ota_row)

                masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(pinfo['records'], masks):
                    _emit(rec, msk, rec['head'])

                rf = load_npz(directory / track / 'references' / f'{batch}.npz')
                rinfo = read_json(directory / track / 'references' / f'{batch}.json')
                rmasks = np.unpackbits(rf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(rinfo['records'], rmasks):
                    _emit(rec, msk, 'reference')

        # CSPMNet DA accuracy comparison across all 10 batches
        da_variants = (
            ('cspmnet_source', 'CSPMNet-Src'),
            ('cspmnet_cdan3', 'CSPMNet-CDAN-3ep'),
            ('cspmnet_adapt', 'CSPMNet-Adapt'),
            ('cspmnet_cdan_m', 'CSPMNet-CDAN-m'),
            ('cspmnet_dann_m', 'CSPMNet-DANN-m'),
            ('cspmnet_mcc_m', 'CSPMNet-MCC-m'),
            ('cspmnet_phy_cdan', 'CSPMNet-PhyAdapt'),
        )
        for batch in cfg['seeds']:
            pf = load_npz(directory / 'cspmnet_adapt' / 'predictions' / f'{batch}.npz', ('ids', 'u', 't'))
            ids, u, t = pf['ids'], pf['u'], pf['t']
            pos = np.searchsorted(query_ids, ids)
            np.testing.assert_array_equal(query_ids[pos], ids)
            uy, ty = labels[ids[u]], labels[ids[t]]
            phy_z = da_npz['cspmnet_phy_cdan_logits'][pos]
            phy_top1 = float((phy_z[t].argmax(axis=1) == ty).mean())
            for var_key, var_label in da_variants:
                vz = da_npz[f'{var_key}_logits'][pos]
                preds_t = vz[t].argmax(axis=1)
                top1 = float((preds_t == ty).mean())
                mf1 = _macro_f1(preds_t, ty, classes)
                s_lac = scores_from_logits(vz)
                thr90 = conformal_quantile(s_lac[u, uy], 0.10)
                ass90 = float((s_lac[t] <= thr90).sum(axis=1).mean())
                da_ota_rows.append(dict(
                    dataset='multipath_ota', source=source, target=target, scenario=scenario,
                    is_cross=is_cross, training_seed=seed, batch_seed=int(batch),
                    da_variant=var_key, da_label=var_label,
                    top1_accuracy=top1, top1_pct=100.0 * top1,
                    macro_f1=mf1, macro_f1_pct=100.0 * mf1,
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

    # 1) Standalone 10-batch Multipath OTA reports (4 core tracks, schema matches phycal_multipath_ota_v1)
    ota_per_seed = aggregate(ota_rows, ('source', 'target', 'scenario', 'is_cross', 'training_seed', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    ota_across = aggregate(ota_per_seed, ('source', 'target', 'scenario', 'is_cross', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    ota_cross = aggregate([r for r in ota_per_seed if int(r['is_cross']) == 1], ('scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    ota_all = aggregate(ota_per_seed, ('scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)

    write_csv(reports / 'per_seed.csv', ota_per_seed)
    write_csv(reports / 'across_seeds.csv', ota_across)
    write_csv(reports / 'cross_domain_summary.csv', ota_cross)
    write_csv(reports / 'all_scenarios_summary.csv', ota_all)

    # 2) Unified 3-benchmark (ALL 10 batches) 7-track & CSPMNet UDA reports
    # Strictly read-only reuse of RML22 & MIGOU-MOD (already 10 batches!) from sealed phycal_backbones_v1
    bb_rep = Path(cfg['backbones_5b_root']) / 'reports'
    ota_m_per_seed = aggregate(merged_ota_rows, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'training_seed', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    ota_m_across = aggregate(ota_m_per_seed, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    ota_m_cross_ds = aggregate([r for r in ota_m_per_seed if int(r['is_cross']) == 1], ('dataset', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    ota_m_all_ds = aggregate(ota_m_per_seed, ('dataset', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)

    if not smoke:
        old_merged_across = [r for r in _read_csv(bb_rep / 'merged_7tracks_across_seeds.csv') if r['dataset'] != 'multipath_ota']
        old_merged_cross_ds = [r for r in _read_csv(bb_rep / 'merged_7tracks_cross_domain_by_dataset.csv') if r['dataset'] != 'multipath_ota']
        old_merged_all_ds = [r for r in _read_csv(bb_rep / 'merged_7tracks_all_scenarios_by_dataset.csv') if r['dataset'] != 'multipath_ota']

        merged_across_all = old_merged_across + ota_m_across
        merged_cross_ds_all = old_merged_cross_ds + ota_m_cross_ds
        merged_all_ds_all = old_merged_all_ds + ota_m_all_ds

        write_csv(reports / 'merged_7tracks_across_seeds.csv', merged_across_all)
        write_csv(reports / 'merged_7tracks_cross_domain_by_dataset.csv', merged_cross_ds_all)
        write_csv(reports / 'merged_7tracks_all_scenarios_by_dataset.csv', merged_all_ds_all)

        # Unified 3-benchmark (all 10 batches) CSPMNet DA comparison
        da_metrics = ('top1_accuracy', 'top1_pct', 'macro_f1', 'macro_f1_pct', 'phyadapt_gain_pp', 'target_lac_90_ass')
        da_ota_per_seed = aggregate(da_ota_rows, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'training_seed', 'da_variant', 'da_label'), da_metrics)
        old_da_per_seed = [
            _coerce_numeric_row(r, ('is_cross', 'training_seed'), da_metrics)
            for r in _read_csv(bb_rep / 'cspmnet_da_comparison_per_seed.csv')
            if r['dataset'] != 'multipath_ota'
        ]
        da_per_seed_all = old_da_per_seed + da_ota_per_seed
        da_across_all = aggregate(da_per_seed_all, ('dataset', 'source', 'target', 'scenario', 'is_cross', 'da_variant', 'da_label'), da_metrics)
        da_cross_ds_all = aggregate([r for r in da_per_seed_all if int(r['is_cross']) == 1], ('dataset', 'da_variant', 'da_label'), da_metrics)
        da_cross_global_all = aggregate([r for r in da_per_seed_all if int(r['is_cross']) == 1], ('da_variant', 'da_label'), da_metrics)

        write_csv(reports / 'cspmnet_da_comparison_per_seed.csv', da_per_seed_all)
        write_csv(reports / 'cspmnet_da_comparison_across_seeds.csv', da_across_all)
        write_csv(reports / 'cspmnet_da_comparison_cross_domain_by_dataset.csv', da_cross_ds_all)
        write_csv(reports / 'cspmnet_da_comparison_cross_domain_global.csv', da_cross_global_all)

    atomic_json(root / 'state.json', dict(
        status='complete',
        contexts=len(ctx_list),
        tracks=len(ALL_7_TRACKS),
        batches_per_seed=len(cfg['seeds']),
        working_points=len(merged_ota_rows),
        da_evaluations=len(da_ota_rows),
    ))
    log(f'10b evaluation complete: {len(merged_ota_rows)} OTA working points + {len(da_ota_rows)} DA evals written to {reports}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/multipath_ota_extended.yaml')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = configuration(args.config)
    evaluate(Path(cfg['artifact_root']), cfg, smoke=args.smoke)


if __name__ == '__main__':
    main()
