"""Post-seal exhaustive replay, isolated target-label references (Target-LAC/APS/RAPS),
and comprehensive LoS <-> Multipath OTA evaluation for phycal_multipath_ota_v1.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.phycal_baselines import aps_raps_scores
from cpamc.multipath_ota import ota_contexts
from cpamc.phycal_track import compute_track_batch_predictions, unified_head_spec
from cpamc.rank_calibration import rank_to_class
from cpamc.scores import conformal_quantile
from cpamc.uda_shift_baselines import decode_threshold, threshold_record
from cpamc.uda_cdan_sfcp import load_npz
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.utils import atomic_json, atomic_npz, file_hash, log, read_json
from scripts.report_tables import aggregate, write_csv


def _selected_contexts(root: Path, cfg: dict, smoke: bool = False):
    ctxs = list(ota_contexts(root, cfg))
    if smoke:
        ctxs = [c for c in ctxs if c[1] == 'los' and c[2] == 'multipath']
    return ctxs


def verify_predictions(root: Path, cfg: dict, smoke: bool = False) -> None:
    """Exhaustive post-seal deterministic replay of every threshold & prediction mask."""
    protocol = read_json(root / 'protocol.json')
    seal = read_json(root / 'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha

    tracks = tuple(cfg['tracks'])
    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    piv_seed = int(cfg['pivotal_seed'])
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])

    ctx_list = _selected_contexts(root, cfg, smoke=smoke)
    replay_count = 0

    for seed, source, target, directory in ctx_list:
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
                assert pinfo['records'] == exp_recs, f'Multipath OTA record replay mismatch in {ppath}'
                stored_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                np.testing.assert_array_equal(stored_masks, exp_masks)
                replay_count += len(exp_recs)

    atomic_json(root / 'validation.json', dict(
        contexts=len(ctx_list), tracks=list(tracks), heads=list(heads),
        coverages=cov_list, prediction_and_threshold_replays=replay_count,
        target_labels_used_for_fitting=False,
    ))
    log(f'Multipath OTA replay verified: {replay_count} working points (0 errors)')


def build_isolated_references(root: Path, cfg: dict, smoke: bool = False) -> None:
    verify_predictions(root, cfg, smoke=smoke)
    if (root / 'references_sealed.json').exists():
        for name, sha in read_json(root / 'references_sealed.json')['hashes'].items():
            assert file_hash(root / name) == sha
        return

    tracks = tuple(cfg['tracks'])
    cov_list = [float(c) for c in cfg['coverages']]
    budget = int(cfg['reference_budget'])
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])

    with np.load(Path(cfg['prepared_dir']) / 'metadata.npz') as mf:
        labels = mf['labels']

    hashes, count = {}, 0
    for seed, source, target, directory in _selected_contexts(root, cfg, smoke=smoke):
        for track in tracks:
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
    log(f'Multipath OTA isolated references sealed: {count} working points')


def evaluate(root: Path, cfg: dict, smoke: bool = False) -> None:
    build_isolated_references(root, cfg, smoke=smoke)

    tracks = tuple(cfg['tracks'])
    heads = tuple(cfg['heads'])
    with np.load(Path(cfg['prepared_dir']) / 'metadata.npz') as mf:
        labels = mf['labels']
        snrs = mf['snr']
    man = read_json(Path(cfg['prepared_dir']) / 'manifest.json')
    class_names = man['classes']

    rows, diag_rows = [], []
    for seed, source, target, directory in _selected_contexts(root, cfg, smoke=smoke):
        gpu_meta = read_json(directory / 'gpu_stage.json')
        src_bundle = load_npz(directory / 'source_bundles.npz')
        cp_y = src_bundle['labels'].astype(np.int64)
        nuis = load_npz(directory / 'nuisance_embeddings.npz')
        is_cross = (source != target)

        for track in tracks:
            src_top1 = float((src_bundle[f'{track}_logits'][0].argmax(axis=1) == cp_y).mean())
            cal_meta = read_json(directory / track / 'phycal_calibration.json')
            w_cp = nuis[f'{track}_w_cp']
            ess_wcp = float(w_cp.sum() ** 2 / max(float(np.square(w_cp).sum()), 1e-18))

            batch_accs = []
            for batch in cfg['seeds']:
                pf = load_npz(directory / track / 'predictions' / f'{batch}.npz', ('ids', 'u', 't', 'logits', 'packed_sets'))
                pinfo = read_json(directory / track / 'predictions' / f'{batch}.json')
                ids, t, z = pf['ids'], pf['t'], pf['logits']
                classes = z.shape[1]
                ty = labels[ids[t]]
                tsnr = snrs[ids[t]]
                top1 = float((z[t].argmax(axis=1) == ty).mean())
                batch_accs.append(top1)

                def _emit_row(rec: dict, msk: np.ndarray, head_label: str):
                    m = calibration_metrics(msk, ty, float(rec['nominal']))
                    cls_cov = [float(msk[ty == c, c].mean()) for c in range(classes) if np.any(ty == c)]
                    snr_cov = [float(msk[tsnr == sv, ty[tsnr == sv]].mean()) for sv in sorted(np.unique(tsnr))]
                    rows.append(dict(
                        source=source, target=target, scenario=f'{source}_to_{target}',
                        is_cross=int(is_cross), training_seed=seed, batch_seed=batch,
                        scorer=track, head=head_label, method=rec['method'],
                        score_space=rec['score_space'], nominal=float(rec['nominal']),
                        budget=int(rec['budget']), top1_accuracy=top1,
                        worst_class_coverage=min(cls_cov),
                        snr_spread_pp=100.0 * (max(snr_cov) - min(snr_cov)),
                        demod_compute_saving_pct=100.0 * (1.0 - float(m['ass']) / float(classes)),
                        **m,
                    ))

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
                    source=source, target=target, scenario=f'{source}_to_{target}',
                    is_cross=int(is_cross), training_seed=seed, scorer=track, head=head,
                    source_cp_top1=src_top1, target_T_top1=float(np.mean(batch_accs)),
                    delta_snr_sd=float(sd['delta_snr_sd']),
                    semigroup_projected_clean=bool(sd['semigroup_projected_clean']),
                    pi_clean=float(sd['view_weights'][0]),
                    pi_awgn=float(sum(sd['view_weights'][1:6])),
                    pi_fading=float(sum(sd['view_weights'][6:])) if len(sd['view_weights']) > 6 else 0.0,
                    ess_wcp=ess_wcp,
                    pseudocal_temperature=float(gpu_meta['pseudocal'][track]['temperature']),
                ))

    reports = root / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    agg_metrics = (
        'coverage', 'ass', 'signed_error_pp', 'absolute_error_pp',
        'undercoverage_pp', 'empty_rate', 'singleton_rate',
        'top1_accuracy', 'worst_class_coverage', 'snr_spread_pp', 'demod_compute_saving_pct',
    )
    per_seed = aggregate(rows, ('source', 'target', 'scenario', 'is_cross', 'training_seed', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    across = aggregate(per_seed, ('source', 'target', 'scenario', 'is_cross', 'scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    cross_only = aggregate([r for r in per_seed if int(r['is_cross']) == 1], ('scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)
    all_scen = aggregate(per_seed, ('scorer', 'head', 'method', 'score_space', 'nominal', 'budget'), agg_metrics)

    write_csv(reports / 'per_seed.csv', per_seed)
    write_csv(reports / 'across_seeds.csv', across)
    write_csv(reports / 'cross_domain_summary.csv', cross_only)
    write_csv(reports / 'all_scenarios_summary.csv', all_scen)
    write_csv(reports / 'diagnostics.csv', diag_rows)

    summary = dict(
        contexts=len(_selected_contexts(root, cfg, smoke=smoke)),
        total_working_points=len(rows),
        classes=class_names,
        cross_90={
            f'{r["scorer"]}/{r["method"]}': dict(
                coverage=round(100.0 * float(r['coverage']), 2),
                mae_pp=round(float(r['absolute_error_pp']), 3),
                ass=round(float(r['ass']), 3),
                worst_class=round(100.0 * float(r['worst_class_coverage']), 2),
                snr_spread_pp=round(float(r['snr_spread_pp']), 2),
                demod_saving_pct=round(float(r['demod_compute_saving_pct']), 2),
                top1_accuracy=round(100.0 * float(r['top1_accuracy']), 2),
            )
            for r in cross_only if abs(float(r['nominal']) - 0.90) < 1e-6
        },
        by_scenario_90={
            f'{r["scenario"]}/{r["scorer"]}/{r["method"]}': dict(
                coverage=round(100.0 * float(r['coverage']), 2),
                mae_pp=round(float(r['absolute_error_pp']), 3),
                ass=round(float(r['ass']), 3),
                top1_accuracy=round(100.0 * float(r['top1_accuracy']), 2),
            )
            for r in across if abs(float(r['nominal']) - 0.90) < 1e-6
        },
        diagnostics=diag_rows,
    )
    atomic_json(reports / 'multipath_ota_summary.json', summary)
    atomic_json(root / 'state.json', dict(status='complete', working_points=len(rows)))
    log(f'Multipath OTA evaluation complete: {len(rows)} working points written to {reports}')


if __name__ == '__main__':
    from cpamc.multipath_ota import configuration
    cfg = configuration()
    evaluate(Path(cfg['artifact_root']), cfg)
