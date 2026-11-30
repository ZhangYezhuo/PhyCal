"""Post-seal verification, isolated Target-LAC (B=1024) multi-alpha reference
generation, and comprehensive reporting for phycal_multialpha_v1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.phycal_conformal import pivotal_scores
from cpamc.phycal_multi_coverage import (
    CSPM_TRACKS,
    multialpha_baseline_records,
)
from cpamc.view_mixture import snr_adaptive_scores, v11_calibration_records
from cpamc.rank_calibration import rank_to_class
from cpamc.scores import conformal_quantile
from cpamc.confidence_teachers import contexts
from cpamc.physical_probe_calibration import _assemble_source_views
from cpamc.view_mixture_calibration import _assemble_source_snr_q
from cpamc.uda_shift_baselines import decode_threshold, threshold_record
from cpamc.uda_cdan_sfcp import load_npz
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.utils import read_json, atomic_json, atomic_npz, file_hash, log
from scripts.report_tables import aggregate, write_csv


def _selected_contexts(root: Path, cfg: dict, smoke: bool = False):
    ctx_list = list(contexts(root, cfg))
    if smoke:
        ctx_list = [c for c in ctx_list if c[2] == 'high' and c[3] == 'low']
    return ctx_list


def verify_predictions(root: Path, cfg: dict, smoke: bool = False) -> None:
    """Exhaustive post-seal replay of all target thresholds & prediction masks."""
    protocol = read_json(root / 'protocol.json')
    seal = read_json(root / 'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha

    tracks = tuple(cfg['tracks'])
    heads = tuple(cfg['heads'])
    cov_list = [float(c) for c in cfg['coverages']]
    piv_seed = int(cfg['pivotal_seed'])
    replay_target = 0
    bitwise_overlap = 0

    for ds, seed, source, target, directory in _selected_contexts(root, cfg, smoke):
        local_path = directory / 'sealed.json'
        assert file_hash(local_path) == seal['hashes'][str(local_path.relative_to(root))]
        local = read_json(local_path)
        assert not local['target_labels_used']
        for name, sha in local['hashes'].items():
            assert file_hash(directory / name) == sha
        for path, sha in local['dependencies'].items():
            assert file_hash(Path(path)) == sha
        bitwise_overlap += int(local['bitwise_overlap_checks_passed'])

        for track in tracks:
            tr_dir = directory / track
            cal = load_npz(tr_dir / 'source_calibration.npz')
            sx_diag = read_json(tr_dir / 'simplex_diagnostics.json')['diagnostics']
            cp_ids, cp_y = cal['ids'], cal['labels']
            src_scores_all = cal['scores'].astype(np.float64)
            src_clean_logits = cal['clean_logits']
            classes = src_scores_all.shape[-1]

            raw_oof_rp = {h: cal['raw_oof_rank_posteriors'][j] for j, h in enumerate(heads)}
            cal_oof_rp = {h: cal['cal_oof_rank_posteriors'][j] for j, h in enumerate(heads)}
            oof_snr_q = {h: cal['oof_snr_quantiles'][j] for j, h in enumerate(heads)}
            sx_w = {h: cal[f'simplex_weights_{h}'] for h in heads}
            oof_raw_clean_q = {h: rank_to_class(raw_oof_rp[h][0], src_scores_all[0]) for h in heads}

            src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq = {}, {}, {}, {}, {}
            for h in heads:
                src_all_s[h], src_all_y[h], src_all_id[h], src_all_q[h] = _assemble_source_views(
                    src_scores_all, cp_y, cp_ids, cal_oof_rp, h,
                )
                src_all_sq[h] = _assemble_source_snr_q(oof_snr_q[h], h)

            for batch in cfg['seeds']:
                ppath = tr_dir / 'predictions' / f'{batch}.npz'
                pf = load_npz(ppath)
                ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
                s = scores_from_logits(z)
                sfcp_u = pf['sfcp_independent'][u]

                q_raw_cls = {h: rank_to_class(pf['raw_rank_posteriors'][j], s) for j, h in enumerate(heads)}
                q_cal_cls = {h: rank_to_class(pf['cal_rank_posteriors'][j], s) for j, h in enumerate(heads)}
                q_snr_u = {h: pf['snr_quantiles'][j][:, u] for j, h in enumerate(heads)}
                q_snr_t = {h: pf['snr_quantiles'][j][:, t] for j, h in enumerate(heads)}

                exp_base = multialpha_baseline_records(
                    track, src_clean_logits, src_scores_all[0], cp_y, cp_ids, z[u], s[u], sfcp_u, cov_list,
                )
                exp_phy, _ = v11_calibration_records(
                    track, s[u], ids[u],
                    {h: q_raw_cls[h][u] for h in heads},
                    {h: q_cal_cls[h][u] for h in heads},
                    q_snr_u,
                    src_scores_all[0], cp_y, cp_ids, oof_raw_clean_q,
                    src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                    sx_w, sx_diag, cov_list, piv_seed,
                    heads=heads,
                )
                exp_recs = exp_base + exp_phy
                stored_recs = read_json(ppath.with_suffix('.json'))['records']
                assert stored_recs == exp_recs, f'Record replay mismatch in {ppath}'

                stored_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(stored_recs, stored_masks):
                    sp = rec['score_space']
                    if sp == 'pivotal':
                        expected = pivotal_scores(s[t], q_cal_cls[rec['head']][t], ids[t], piv_seed) <= decode_threshold(rec)
                    elif sp == 'snr_adaptive':
                        ci = cov_list.index(float(rec['nominal']))
                        expected = snr_adaptive_scores(s[t], q_snr_t[rec['head']][ci]) <= decode_threshold(rec)
                    else:
                        expected = s[t] <= decode_threshold(rec)
                    np.testing.assert_array_equal(msk, expected)
                    replay_target += 1

    atomic_json(root / 'validation.json', dict(
        contexts=len(_selected_contexts(root, cfg, smoke)),
        tracks=list(tracks),
        coverages=cov_list,
        prediction_and_threshold_replays=replay_target,
        bitwise_overlap_checks_passed=bitwise_overlap,
        target_labels_used_for_fitting=False,
    ))
    log(f'Multi-alpha replay verified: {replay_target} working points, {bitwise_overlap} bitwise overlap checks passed')


def build_isolated_references(root: Path, cfg: dict, smoke: bool = False) -> None:
    """Post-seal isolated Target-LAC (B=1024) references across all selected nominal levels."""
    verify_predictions(root, cfg, smoke=smoke)
    if (root / 'references_sealed.json').exists():
        for name, sha in read_json(root / 'references_sealed.json')['hashes'].items():
            assert file_hash(root / name) == sha
        return

    tracks = tuple(cfg['tracks'])
    cov_list = [float(c) for c in cfg['coverages']]
    overlap_covs = [float(c) for c in cfg['overlap_coverages']]
    budget = int(cfg['reference_budget'])
    v11_root = Path(cfg['v11_root'])
    cspm_root = Path(cfg['cspm_root'])

    labels_cache = {}
    for ds in cfg['datasets']:
        with np.load(Path(cfg['prepared_root']) / ds / 'metadata.npz') as mf:
            labels_cache[ds] = mf['labels']

    hashes = {}
    count = 0
    ref_overlap_checks = 0

    for ds, seed, source, target, directory in _selected_contexts(root, cfg, smoke):
        labels = labels_cache[ds]
        rel = Path(f'seed_{seed}') / ds / source / target
        for track in tracks:
            parent_root = cspm_root if track in CSPM_TRACKS else v11_root
            for batch in cfg['seeds']:
                pf = load_npz(directory / track / 'predictions' / f'{batch}.npz', ('ids', 'u', 't', 'logits'))
                ids, u, t = pf['ids'], pf['u'], pf['t']
                assert len(u) == budget
                s = scores_from_logits(pf['logits'])
                classes = s.shape[1]
                uy = labels[ids[u]]
                u_actual = s[u, uy]

                recs, masks = [], []
                for nom in cov_list:
                    thr = conformal_quantile(u_actual, 1.0 - nom)
                    rec = dict(
                        scorer=track,
                        head='reference',
                        method='target_lac',
                        score_space='marginal',
                        nominal=float(nom),
                        budget=budget,
                        **threshold_record(thr),
                        diagnostics={},
                    )
                    recs.append(rec)
                    masks.append(s[t] <= decode_threshold(rec))

                # Bitwise equivalence check against sealed parent references at {0.80, 0.90, 0.95}.
                p_ref_path = parent_root / rel / track / 'references' / f'{batch}.npz'
                p_ref_f = load_npz(p_ref_path)
                p_ref_recs = read_json(p_ref_path.with_suffix('.json'))['records']
                p_ref_masks = np.unpackbits(p_ref_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(recs, masks):
                    if any(abs(rec['nominal'] - oc) < 1e-9 for oc in overlap_covs):
                        j = next(
                            j for j, pr in enumerate(p_ref_recs)
                            if pr['method'] == 'target_lac' and int(pr['budget']) == budget and abs(float(pr['nominal']) - rec['nominal']) < 1e-9
                        )
                        np.testing.assert_array_equal(msk, p_ref_masks[j])
                        ref_overlap_checks += 1

                dest = directory / track / 'references' / f'{batch}.npz'
                atomic_npz(dest, ids=ids[t], packed_sets=np.packbits(np.stack(masks, axis=0), axis=2))
                atomic_json(dest.with_suffix('.json'), dict(records=recs, T_labels_used=False, isolated_post_seal=True))
                count += len(recs)
                for p in (dest, dest.with_suffix('.json')):
                    hashes[str(p.relative_to(root))] = file_hash(p)

    atomic_json(root / 'references_sealed.json', dict(
        hashes=hashes,
        working_points=count,
        ref_overlap_bitwise_checks=ref_overlap_checks,
        T_labels_used=False,
        isolated_post_seal=True,
    ))
    atomic_json(root / 'state.json', dict(status='references_sealed', working_points=count))
    log(f'Multi-alpha isolated references sealed: {count} working points ({ref_overlap_checks} bitwise overlap checks passed)')


def evaluate(root: Path, cfg: dict, smoke: bool = False) -> None:
    build_isolated_references(root, cfg, smoke=smoke)

    tracks = tuple(cfg['tracks'])
    rows = []
    conditional = []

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
                    pf = load_npz(ppath, ('ids', 'u', 't', 'logits', 'packed_sets'))
                    ids, t = pf['ids'], pf['t']
                    classes = pf['logits'].shape[1]
                    y = labels[ids[t]]
                    cond_t = conditions[ids[t]]

                    records = read_json(ppath.with_suffix('.json'))['records']
                    masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)

                    ref_p = tr_dir / 'references' / f'{batch}.npz'
                    ref_f = load_npz(ref_p)
                    np.testing.assert_array_equal(ref_f['ids'], ids[t])
                    records = records + read_json(ref_p.with_suffix('.json'))['records']
                    masks = np.concatenate((masks, np.unpackbits(ref_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)), axis=0)

                    common = dict(**common_ctx, batch_seed=batch)
                    for rec, mask in zip(records, masks):
                        m = calibration_metrics(mask, y, rec['nominal'])
                        sizes = mask.sum(1)

                        cond_covs, cond_abs = [], []
                        for kind, values in (('class', y), ('condition', cond_t)):
                            for val in np.unique(values):
                                sel = values == val
                                cm = calibration_metrics(mask[sel], y[sel], rec['nominal'])
                                conditional.append(dict(
                                    **common,
                                    track=track,
                                    scorer=rec['scorer'],
                                    method=rec['method'],
                                    score_space=rec['score_space'],
                                    nominal=rec['nominal'],
                                    budget=rec['budget'],
                                    group=kind,
                                    value=int(val),
                                    **cm,
                                ))
                                if kind == 'condition':
                                    cond_covs.append(cm['coverage'])
                                    cond_abs.append(cm['absolute_error_pp'])

                        snr_spread_pp = 100.0 * (max(cond_covs) - min(cond_covs)) if len(cond_covs) > 1 else 0.0
                        worst_snr_abs_pp = max(cond_abs) if cond_abs else m['absolute_error_pp']
                        mean_snr_abs_pp = float(np.mean(cond_abs)) if cond_abs else m['absolute_error_pp']

                        rows.append(dict(
                            **common,
                            track=track,
                            scorer=rec['scorer'],
                            method=rec['method'],
                            score_space=rec['score_space'],
                            nominal=rec['nominal'],
                            budget=rec['budget'],
                            **m,
                            worst_class_coverage=min(float(mask[y == k, k].mean()) for k in np.unique(y)),
                            full_set_rate=float((sizes == classes).mean()),
                            snr_coverage_spread_pp=snr_spread_pp,
                            worst_snr_abs_error_pp=worst_snr_abs_pp,
                            mean_snr_abs_error_pp=mean_snr_abs_pp,
                        ))

    reports = root / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    metric_cols = [
        'coverage', 'ass', 'signed_error_pp', 'absolute_error_pp', 'undercoverage_pp',
        'empty_rate', 'singleton_rate', 'worst_class_coverage', 'full_set_rate',
        'snr_coverage_spread_pp', 'worst_snr_abs_error_pp', 'mean_snr_abs_error_pp',
    ]
    per_seed = aggregate(
        rows,
        ['training_seed', 'dataset', 'direction', 'track', 'scorer', 'method', 'score_space', 'nominal', 'budget'],
        metric_cols,
    )
    across = aggregate(
        per_seed,
        ['dataset', 'direction', 'track', 'scorer', 'method', 'score_space', 'nominal', 'budget'],
        metric_cols,
    )
    cond_seed = aggregate(
        conditional,
        ['training_seed', 'dataset', 'direction', 'track', 'scorer', 'method', 'score_space', 'nominal', 'budget', 'group', 'value'],
        ['coverage', 'ass', 'absolute_error_pp', 'signed_error_pp'],
    )
    cond_across = aggregate(
        cond_seed,
        ['dataset', 'direction', 'track', 'scorer', 'method', 'score_space', 'nominal', 'budget', 'group', 'value'],
        ['coverage', 'ass', 'absolute_error_pp', 'signed_error_pp'],
    )

    write_csv(reports / 'per_seed.csv', per_seed)
    write_csv(reports / 'across_seeds.csv', across)
    write_csv(reports / 'conditional_summary.csv', cond_across)

    # Compact summary JSON across all tracks and nominal levels.
    cross_dirs = {'low_to_high', 'high_to_low'}
    summary = {}
    for tr in tracks:
        summary[tr] = {}
        for nom in [float(c) for c in cfg['coverages']]:
            nom_key = f'{int(round(nom * 100))}%'
            summary[tr][nom_key] = {}
            for method, b in (
                ('source_lac', 0),
                ('raw_soft', 0),
                ('qtc', 0),
                ('sfcp_independent', 0),
                ('phy_full_source_res', 0),
                ('phy_full_simplex_pbdr_marginal', 0),
                ('phy_full_snr_adaptive', 0),
                ('phy_full_simplex_pivotal', 0),
                ('target_lac', int(cfg['reference_budget'])),
            ):
                sub_all = [
                    r for r in across
                    if r['track'] == tr and r['method'] == method
                    and abs(float(r['nominal']) - nom) < 1e-6 and int(r['budget']) == b
                ]
                if not sub_all:
                    continue
                sub_cr = [r for r in sub_all if r['direction'] in cross_dirs]
                sub_hl = [r for r in sub_all if r['dataset'] == 'rml22' and r['direction'] == 'high_to_low']
                entry = dict(
                    mae_8scen=float(np.mean([float(r['absolute_error_pp']) for r in sub_all])),
                    ass_8scen=float(np.mean([float(r['ass']) for r in sub_all])),
                )
                if sub_cr:
                    entry['mae_4cross'] = float(np.mean([float(r['absolute_error_pp']) for r in sub_cr]))
                    entry['ass_4cross'] = float(np.mean([float(r['ass']) for r in sub_cr]))
                    entry['cov_4cross'] = float(np.mean([float(r['coverage']) for r in sub_cr]))
                    entry['wc_4cross'] = float(np.mean([float(r['worst_class_coverage']) for r in sub_cr]))
                if sub_hl:
                    entry['rml_hl_cov'] = float(sub_hl[0]['coverage'])
                    entry['rml_hl_mae'] = float(sub_hl[0]['absolute_error_pp'])
                    entry['rml_hl_ass'] = float(sub_hl[0]['ass'])
                    entry['rml_hl_spread'] = float(sub_hl[0]['snr_coverage_spread_pp'])
                summary[tr][nom_key][f'{method}_B{b}'] = entry

    atomic_json(reports / 'multialpha_summary.json', summary)
    atomic_json(root / 'state.json', dict(status='complete', contexts=len(_selected_contexts(root, cfg, smoke)), smoke=smoke))
    log(f'Multi-alpha evaluation complete in {root}')
