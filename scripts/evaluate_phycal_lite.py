"""Post-seal exhaustive replay & reporting for PhyCal-Lite complexity-accuracy Pareto ablation."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.phycal_conformal import pivotal_scores
from cpamc.phycal_lite import lite_calibration_records, lite_head_spec
from cpamc.view_mixture import snr_adaptive_scores
from cpamc.rank_calibration import rank_to_class
from cpamc.confidence_teachers import contexts
from cpamc.uda_shift_baselines import decode_threshold
from cpamc.uda_cdan_sfcp import load_npz
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.utils import atomic_json, file_hash, log, read_json
from scripts.report_tables import aggregate, write_csv


def _selected_contexts(root: Path, cfg: dict, smoke: bool = False):
    ctx_list = list(contexts(root, cfg))
    if smoke:
        ctx_list = [c for c in ctx_list if c[2] == 'high' and c[3] == 'low']
    return ctx_list


def verify_predictions(root: Path, cfg: dict, smoke: bool = False) -> None:
    protocol = read_json(root / 'protocol.json')
    seal = read_json(root / 'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha

    tracks = tuple(cfg['tracks'])
    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    piv_seed = int(cfg['pivotal_seed'])
    replay_count = 0

    for ds, seed, source, target, directory in _selected_contexts(root, cfg, smoke):
        local_path = directory / 'sealed.json'
        assert file_hash(local_path) == seal['hashes'][str(local_path.relative_to(root))]
        local = read_json(local_path)
        assert not local['target_labels_used']
        for name, sha in local['hashes'].items():
            assert file_hash(directory / name) == sha
        for path, sha in local['dependencies'].items():
            assert file_hash(Path(path)) == sha

        for track in tracks:
            tr_dir = directory / track
            cal = load_npz(tr_dir / 'source_calibration.npz')
            sx_diag = read_json(tr_dir / 'simplex_diagnostics.json')['diagnostics']
            cp_ids, cp_y = cal['ids'], cal['labels'].astype(np.int64)
            src_scores = cal['scores'].astype(np.float64)
            classes = src_scores.shape[-1]

            cal_oof_rp = {h: cal['cal_oof_rank_posteriors'][j] for j, h in enumerate(heads)}
            oof_snr_q = {h: cal['oof_snr_quantiles'][j] for j, h in enumerate(heads)}
            sx_w = {h: cal[f'simplex_weights_{h}'] for h in heads}

            src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq = {}, {}, {}, {}, {}
            for h in heads:
                allowed = lite_head_spec(h)['allowed_views']
                src_all_s[h] = np.concatenate([src_scores[v] for v in allowed], axis=0)
                src_all_y[h] = np.tile(cp_y, len(allowed))
                src_all_id[h] = np.tile(cp_ids, len(allowed))
                src_all_q[h] = np.concatenate([rank_to_class(cal_oof_rp[h][v], src_scores[v]) for v in allowed], axis=0)
                src_all_sq[h] = np.stack(
                    [np.concatenate([oof_snr_q[h][ci, v] for v in allowed], axis=0) for ci in range(len(cov_list))],
                    axis=0,
                )

            for batch in cfg['seeds']:
                ppath = tr_dir / 'predictions' / f'{batch}.npz'
                pf = load_npz(ppath)
                ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
                s = scores_from_logits(z)
                q_cal_cls = {h: rank_to_class(pf['cal_rank_posteriors'][j], s) for j, h in enumerate(heads)}
                q_snr_u = {h: pf['snr_quantiles'][j][:, u] for j, h in enumerate(heads)}
                q_snr_t = {h: pf['snr_quantiles'][j][:, t] for j, h in enumerate(heads)}

                exp_recs = lite_calibration_records(
                    track, s[u], ids[u],
                    {h: q_cal_cls[h][u] for h in heads},
                    q_snr_u,
                    src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                    sx_w, sx_diag, cov_list, piv_seed, heads=heads,
                )
                stored_recs = read_json(ppath.with_suffix('.json'))['records']
                assert stored_recs == exp_recs, f'PhyCal-Lite record replay mismatch in {ppath}'

                stored_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(stored_recs, stored_masks):
                    sp = rec['score_space']
                    if sp == 'pivotal':
                        exp = pivotal_scores(s[t], q_cal_cls[rec['head']][t], ids[t], piv_seed) <= decode_threshold(rec)
                    elif sp == 'snr_adaptive':
                        ci = cov_list.index(float(rec['nominal']))
                        exp = snr_adaptive_scores(s[t], q_snr_t[rec['head']][ci]) <= decode_threshold(rec)
                    else:
                        exp = s[t] <= decode_threshold(rec)
                    np.testing.assert_array_equal(msk, exp)
                    replay_count += 1

    atomic_json(root / 'validation.json', dict(
        contexts=len(_selected_contexts(root, cfg, smoke)),
        tracks=list(tracks),
        heads=list(heads),
        coverages=cov_list,
        prediction_and_threshold_replays=replay_count,
        target_labels_used_for_fitting=False,
    ))
    log(f'PhyCal-Lite replay verified: {replay_count} working points passed with 0 errors')


def evaluate(root: Path, cfg: dict, smoke: bool = False) -> None:
    verify_predictions(root, cfg, smoke=smoke)
    tracks = tuple(cfg['tracks'])
    heads = tuple(cfg['heads'])
    rows = []

    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root']) / dataset / 'metadata.npz') as mf:
            labels, conditions = mf['labels'], mf['snrs']

        for ds, seed, source, target, directory in _selected_contexts(root, cfg, smoke):
            if ds != dataset:
                continue
            common_ctx = dict(training_seed=seed, dataset=ds, direction=f'{source}_to_{target}')
            for track in tracks:
                tr_dir = directory / track
                for batch in cfg['seeds']:
                    ppath = tr_dir / 'predictions' / f'{batch}.npz'
                    pf = load_npz(ppath, ('ids', 't', 'logits', 'packed_sets'))
                    ids, t = pf['ids'], pf['t']
                    classes = pf['logits'].shape[1]
                    y = labels[ids[t]]
                    cond_t = conditions[ids[t]]
                    records = read_json(ppath.with_suffix('.json'))['records']
                    masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)

                    for rec, mask in zip(records, masks):
                        m = calibration_metrics(mask, y, rec['nominal'])
                        cond_covs = [float(mask[cond_t == val, y[cond_t == val]].mean()) for val in np.unique(cond_t)]
                        snr_spread = 100.0 * (max(cond_covs) - min(cond_covs)) if len(cond_covs) > 1 else 0.0
                        rows.append(dict(
                            **common_ctx, batch_seed=batch, track=track,
                            head=rec['head'], method=rec['method'], score_space=rec['score_space'],
                            nominal=rec['nominal'], budget=rec['budget'], **m,
                            worst_class_coverage=min(float(mask[y == k, k].mean()) for k in np.unique(y)),
                            snr_coverage_spread_pp=snr_spread,
                        ))

    reports = root / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    metric_cols = [
        'coverage', 'ass', 'signed_error_pp', 'absolute_error_pp', 'undercoverage_pp',
        'empty_rate', 'singleton_rate', 'worst_class_coverage', 'snr_coverage_spread_pp',
    ]
    per_seed = aggregate(rows, ['training_seed', 'dataset', 'direction', 'track', 'head', 'method', 'score_space', 'nominal', 'budget'], metric_cols)
    across = aggregate(per_seed, ['dataset', 'direction', 'track', 'head', 'method', 'score_space', 'nominal', 'budget'], metric_cols)
    write_csv(reports / 'per_seed.csv', per_seed)
    write_csv(reports / 'across_seeds.csv', across)

    cross_dirs = {'low_to_high', 'high_to_low'}
    summary = {}
    for tr in tracks:
        summary[tr] = {}
        for nom in [float(c) for c in cfg['coverages']]:
            nk = f'{int(round(nom * 100))}%'
            summary[tr][nk] = {}
            for h in heads:
                for suf in ('simplex_pbdr_marginal', 'snr_adaptive', 'simplex_pivotal'):
                    mname = f'{h}_{suf}'
                    sub = [r for r in across if r['track'] == tr and r['method'] == mname and abs(float(r['nominal']) - nom) < 1e-9]
                    if not sub:
                        continue
                    cross = [r for r in sub if r['direction'] in cross_dirs]
                    rml_hl = [r for r in sub if r['dataset'] == 'rml22' and r['direction'] == 'high_to_low']
                    mig_hl = [r for r in sub if r['dataset'] == 'migou_mod' and r['direction'] == 'high_to_low']
                    entry = dict(
                        mae_8scen=float(np.mean([float(r['absolute_error_pp']) for r in sub])),
                        ass_8scen=float(np.mean([float(r['ass']) for r in sub])),
                    )
                    if cross:
                        entry.update(
                            mae_4cross=float(np.mean([float(r['absolute_error_pp']) for r in cross])),
                            ass_4cross=float(np.mean([float(r['ass']) for r in cross])),
                            wc_4cross=float(np.mean([float(r['worst_class_coverage']) for r in cross])),
                        )
                    if rml_hl:
                        entry.update(
                            rml_hl_cov=float(rml_hl[0]['coverage']),
                            rml_hl_mae=float(rml_hl[0]['absolute_error_pp']),
                            rml_hl_ass=float(rml_hl[0]['ass']),
                            rml_hl_spread=float(rml_hl[0]['snr_coverage_spread_pp']),
                        )
                    if mig_hl:
                        entry.update(
                            mig_hl_cov=float(mig_hl[0]['coverage']),
                            mig_hl_mae=float(mig_hl[0]['absolute_error_pp']),
                        )
                    summary[tr][nk][mname] = entry

    atomic_json(reports / 'lite_summary.json', summary)
    atomic_json(root / 'state.json', dict(status='complete', contexts=len(_selected_contexts(root, cfg, smoke))))
    log(f'PhyCal-Lite evaluation complete: {root}')
