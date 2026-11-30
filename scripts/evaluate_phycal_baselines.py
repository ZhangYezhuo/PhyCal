"""Post-seal exhaustive replay, isolated target-label references (Target-LAC, Target-APS, Target-RAPS),
unified master comparison table merging sealed PhyCal-CP multi-alpha results, and downstream
multi-hypothesis blind demodulation compute-reduction reporting.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.phycal_baselines import aps_raps_scores, compute_batch_baselines
from cpamc.scores import conformal_quantile
from cpamc.confidence_teachers import contexts
from cpamc.uda_shift_baselines import decode_threshold, threshold_record
from cpamc.uda_cdan_sfcp import load_npz
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.utils import atomic_json, atomic_npz, file_hash, log, read_json
from scripts.report_tables import aggregate, write_csv


def _selected_contexts(root: Path, cfg: dict, smoke: bool = False):
    ctx_list = list(contexts(root, cfg))
    if smoke:
        ctx_list = [c for c in ctx_list if c[2] == 'high' and c[3] == 'low']
    return ctx_list


def verify_predictions(root: Path, cfg: dict, smoke: bool = False) -> None:
    """Exhaustive post-seal replay of every baseline threshold & prediction mask."""
    protocol = read_json(root / 'protocol.json')
    seal = read_json(root / 'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha

    tracks = tuple(cfg['tracks'])
    cov_list = [float(c) for c in cfg['coverages']]
    aps_seed = int(cfg['aps_seed'])
    raps_k = int(cfg['raps_k'])
    raps_reg = float(cfg['raps_reg'])
    replay_count = 0
    qtc_checks = 0

    for ds, seed, source, target, directory in _selected_contexts(root, cfg, smoke):
        local_path = directory / 'sealed.json'
        assert file_hash(local_path) == seal['hashes'][str(local_path.relative_to(root))]
        local = read_json(local_path)
        assert not local['target_labels_used']
        for name, sha in local['hashes'].items():
            assert file_hash(directory / name) == sha
        for path, sha in local['dependencies'].items():
            assert file_hash(Path(path)) == sha
        qtc_checks += int(local['qtc_bitwise_checks_passed'])

        for track in tracks:
            tr_dir = directory / track
            nuis = load_npz(tr_dir / 'nuisance.npz')
            nuis_meta = read_json(tr_dir / 'nuisance.json')
            cp_ids = nuis['cp_ids']
            cp_y = nuis['cp_labels'].astype(np.int64)
            src_logits = nuis['src_clean_logits'].astype(np.float64)
            query_ids = nuis['query_ids']
            w_cp = nuis['w_cp']
            w_q = nuis['w_query']
            classes = src_logits.shape[1]

            for batch in cfg['seeds']:
                ppath = tr_dir / 'predictions' / f'{batch}.npz'
                pf = load_npz(ppath)
                pinfo = read_json(ppath.with_suffix('.json'))
                ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
                pos = np.searchsorted(query_ids, ids)
                np.testing.assert_array_equal(query_ids[pos], ids)

                exp_recs, exp_masks = compute_batch_baselines(
                    track, src_logits, cp_y, cp_ids, w_cp,
                    z[u], z[t], ids[t], w_q[pos[t]],
                    pf['ot_weights'], pinfo['ot_diagnostics'],
                    nuis_meta['pseudocal'], nuis_meta['wcp_diag'],
                    cov_list, aps_seed, raps_k, raps_reg,
                )
                assert pinfo['records'] == exp_recs, f'Baseline record replay mismatch in {ppath}'
                stored_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                np.testing.assert_array_equal(stored_masks, exp_masks)
                replay_count += len(exp_recs)

    atomic_json(root / 'validation.json', dict(
        contexts=len(_selected_contexts(root, cfg, smoke)),
        tracks=list(tracks),
        coverages=cov_list,
        prediction_and_threshold_replays=replay_count,
        qtc_bitwise_checks_passed=qtc_checks,
        target_labels_used_for_fitting=False,
    ))
    log(f'Baselines replay verified: {replay_count} working points, {qtc_checks} QTC bitwise checks passed')


def build_isolated_references(root: Path, cfg: dict, smoke: bool = False) -> None:
    """Post-seal isolated Target-LAC, Target-APS, and Target-RAPS (B=1024) references."""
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
    ma_root = Path(cfg['multialpha_root'])

    labels_cache = {}
    for ds in cfg['datasets']:
        with np.load(Path(cfg['prepared_root']) / ds / 'metadata.npz') as mf:
            labels_cache[ds] = mf['labels']

    hashes = {}
    count = 0
    lac_bitwise = 0

    for ds, seed, source, target, directory in _selected_contexts(root, cfg, smoke):
        labels = labels_cache[ds]
        rel = Path(f'seed_{seed}') / ds / source / target
        for track in tracks:
            for batch in cfg['seeds']:
                pf = load_npz(directory / track / 'predictions' / f'{batch}.npz', ('ids', 'u', 't', 'logits'))
                ids, u, t, z = pf['ids'], pf['u'], pf['t'], pf['logits']
                assert len(u) == budget
                classes = z.shape[1]
                uy = labels[ids[u]]

                s_lac = scores_from_logits(z)
                s_aps = aps_raps_scores(z, ids, aps_seed, 'aps')
                s_raps = aps_raps_scores(z, ids, aps_seed, 'raps', raps_k=raps_k, raps_reg=raps_reg)

                u_lac = s_lac[u, uy]
                u_aps = s_aps[u, uy]
                u_raps = s_raps[u, uy]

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

                # Bitwise equivalence check of target_lac against sealed phycal_multialpha_v1!
                ma_ref_p = ma_root / rel / track / 'references' / f'{batch}.npz'
                ma_ref_f = load_npz(ma_ref_p)
                ma_ref_recs = read_json(ma_ref_p.with_suffix('.json'))['records']
                ma_ref_masks = np.unpackbits(ma_ref_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(recs, masks):
                    if rec['method'] == 'target_lac':
                        j = next(j for j, pr in enumerate(ma_ref_recs) if abs(float(pr['nominal']) - rec['nominal']) < 1e-9)
                        np.testing.assert_array_equal(msk, ma_ref_masks[j])
                        lac_bitwise += 1

                dest = directory / track / 'references' / f'{batch}.npz'
                atomic_npz(dest, ids=ids[t], packed_sets=np.packbits(np.stack(masks, axis=0), axis=2))
                atomic_json(dest.with_suffix('.json'), dict(records=recs, T_labels_used=False, isolated_post_seal=True))
                count += len(recs)
                for p in (dest, dest.with_suffix('.json')):
                    hashes[str(p.relative_to(root))] = file_hash(p)

    atomic_json(root / 'references_sealed.json', dict(
        hashes=hashes,
        working_points=count,
        target_lac_bitwise_checks=lac_bitwise,
        T_labels_used=False,
        isolated_post_seal=True,
    ))
    atomic_json(root / 'state.json', dict(status='references_sealed', working_points=count))
    log(f'Baselines isolated references sealed: {count} working points ({lac_bitwise} Target-LAC bitwise checks passed)')


def _load_csv_rows(path: Path) -> list[dict]:
    with path.open('r', newline='') as f:
        return list(csv.DictReader(f))


def evaluate(root: Path, cfg: dict, smoke: bool = False) -> None:
    build_isolated_references(root, cfg, smoke=smoke)

    tracks = tuple(cfg['tracks'])
    rows = []
    conditional = []
    wcp_diag_rows = []

    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root']) / dataset / 'metadata.npz') as mf:
            labels, conditions = mf['labels'], mf['snrs']

        for ds, seed, source, target, directory in _selected_contexts(root, cfg, smoke):
            if ds != dataset:
                continue
            common_ctx = dict(training_seed=seed, dataset=ds, direction=f'{source}_to_{target}')

            for track in tracks:
                tr_dir = directory / track
                nuis_meta = read_json(tr_dir / 'nuisance.json')
                wcp_diag_rows.append(dict(
                    **common_ctx, track=track,
                    ess_wcp=float(nuis_meta['ess_wcp']),
                    domain_train_acc=float(nuis_meta['wcp_diag']['domain_train_acc']),
                    pseudocal_temp=float(nuis_meta['pseudocal']['temperature']) if nuis_meta['pseudocal'].get('available') else np.nan,
                ))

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
                        demod_compute_saving_pct = 100.0 * (1.0 - float(m['ass']) / float(classes))
                        demod_outage_pct = 100.0 * (1.0 - float(m['coverage']))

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
                            demod_compute_saving_pct=demod_compute_saving_pct,
                            demod_outage_pct=demod_outage_pct,
                            wcp_inf_rate=float(rec.get('diagnostics', {}).get('infinite_threshold_rate', 0.0)),
                        ))

    reports = root / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    metric_cols = [
        'coverage', 'ass', 'signed_error_pp', 'absolute_error_pp', 'undercoverage_pp',
        'empty_rate', 'singleton_rate', 'worst_class_coverage', 'full_set_rate',
        'snr_coverage_spread_pp', 'worst_snr_abs_error_pp', 'mean_snr_abs_error_pp',
        'demod_compute_saving_pct', 'demod_outage_pct', 'wcp_inf_rate',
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
    write_csv(reports / 'nuisance_diagnostics.csv', wcp_diag_rows)

    # Merge sealed phycal_multialpha_v1 rows for unified side-by-side master summary (full run only).
    combined_across = list(across)
    if not smoke:
        ma_across_path = Path(cfg['multialpha_root']) / 'reports' / 'across_seeds.csv'
        keep_ma = {
            ('source_lac', 0),
            ('raw_soft', 0),
            ('sfcp_independent', 0),
            ('phy_full_source_res', 0),
            ('phy_full_simplex_pbdr_marginal', 0),
            ('phy_full_snr_adaptive', 0),
            ('phy_full_simplex_pivotal', 0),
        }
        for r in _load_csv_rows(ma_across_path):
            key = (r['method'], int(float(r['budget'])))
            if key not in keep_ma:
                continue
            converted = {
                'dataset': r['dataset'],
                'direction': r['direction'],
                'track': r['track'],
                'scorer': r['scorer'],
                'method': r['method'],
                'score_space': r['score_space'],
                'nominal': float(r['nominal']),
                'budget': int(float(r['budget'])),
                'coverage': float(r['coverage']),
                'ass': float(r['ass']),
                'signed_error_pp': float(r['signed_error_pp']),
                'absolute_error_pp': float(r['absolute_error_pp']),
                'undercoverage_pp': float(r['undercoverage_pp']),
                'empty_rate': float(r['empty_rate']),
                'singleton_rate': float(r['singleton_rate']),
                'worst_class_coverage': float(r['worst_class_coverage']),
                'full_set_rate': float(r['full_set_rate']),
                'snr_coverage_spread_pp': float(r['snr_coverage_spread_pp']),
                'worst_snr_abs_error_pp': float(r['worst_snr_abs_error_pp']),
                'mean_snr_abs_error_pp': float(r['mean_snr_abs_error_pp']),
                'demod_compute_saving_pct': 100.0 * (1.0 - float(r['ass']) / 11.0),
                'demod_outage_pct': 100.0 * (1.0 - float(r['coverage'])),
                'wcp_inf_rate': 0.0,
            }
            combined_across.append(converted)

    all_methods = (
        ('source_lac', 0),
        ('source_aps', 0),
        ('source_raps', 0),
        ('raw_soft', 0),
        ('wcp', 0),
        ('dr_raw', 0),
        ('ecp', 0),
        ('qtc', 0),
        ('ot_cp', 0),
        ('pseudocal_soft', 0),
        ('pseudocal_topp', 0),
        ('sfcp_independent', 0),
        ('phy_full_source_res', 0),
        ('phy_full_simplex_pbdr_marginal', 0),
        ('phy_full_snr_adaptive', 0),
        ('phy_full_simplex_pivotal', 0),
        ('target_lac', int(cfg['reference_budget'])),
        ('target_aps', int(cfg['reference_budget'])),
        ('target_raps', int(cfg['reference_budget'])),
    )

    cross_dirs = {'low_to_high', 'high_to_low'}
    summary = {}
    for tr in tracks:
        summary[tr] = {}
        for nom in [float(c) for c in cfg['coverages']]:
            nk = f'{int(round(nom * 100))}%'
            summary[tr][nk] = {}
            for method, b in all_methods:
                sub = [
                    r for r in combined_across
                    if r['track'] == tr and r['method'] == method and int(r['budget']) == b and abs(float(r['nominal']) - nom) < 1e-9
                ]
                if not sub:
                    continue
                cross = [r for r in sub if r['direction'] in cross_dirs]
                rml_hl = [r for r in sub if r['dataset'] == 'rml22' and r['direction'] == 'high_to_low']
                mig_hl = [r for r in sub if r['dataset'] == 'migou_mod' and r['direction'] == 'high_to_low']
                mig_lh = [r for r in sub if r['dataset'] == 'migou_mod' and r['direction'] == 'low_to_high']
                entry = dict(
                    mae_8scen=float(np.mean([float(r['absolute_error_pp']) for r in sub])),
                    ass_8scen=float(np.mean([float(r['ass']) for r in sub])),
                    demod_saving_8scen=float(np.mean([float(r['demod_compute_saving_pct']) for r in sub])),
                )
                if cross:
                    entry.update(
                        mae_4cross=float(np.mean([float(r['absolute_error_pp']) for r in cross])),
                        ass_4cross=float(np.mean([float(r['ass']) for r in cross])),
                        cov_4cross=float(np.mean([float(r['coverage']) for r in cross])),
                        wc_4cross=float(np.mean([float(r['worst_class_coverage']) for r in cross])),
                        full_set_4cross=float(np.mean([float(r['full_set_rate']) for r in cross])),
                        demod_saving_4cross=float(np.mean([float(r['demod_compute_saving_pct']) for r in cross])),
                        wcp_inf_4cross=float(np.mean([float(r['wcp_inf_rate']) for r in cross])),
                    )
                if rml_hl:
                    r0 = rml_hl[0]
                    entry.update(
                        rml_hl_cov=float(r0['coverage']),
                        rml_hl_mae=float(r0['absolute_error_pp']),
                        rml_hl_ass=float(r0['ass']),
                        rml_hl_spread=float(r0['snr_coverage_spread_pp']),
                        rml_hl_full_set=float(r0['full_set_rate']),
                        rml_hl_demod_saving=float(r0['demod_compute_saving_pct']),
                    )
                if mig_hl:
                    r0 = mig_hl[0]
                    entry.update(
                        mig_hl_cov=float(r0['coverage']),
                        mig_hl_mae=float(r0['absolute_error_pp']),
                        mig_hl_wc=float(r0['worst_class_coverage']),
                    )
                if mig_lh:
                    r0 = mig_lh[0]
                    entry.update(
                        mig_lh_cov=float(r0['coverage']),
                        mig_lh_mae=float(r0['absolute_error_pp']),
                    )
                summary[tr][nk][f'{method}_B{b}'] = entry

    # WCP ESS & PseudoCal summary across tracks & cross-domain directions.
    diag_summary = {}
    for tr in tracks:
        sub_d = [r for r in wcp_diag_rows if r['track'] == tr]
        cross_d = [r for r in sub_d if r['direction'] in cross_dirs]
        rml_hl_d = [r for r in sub_d if r['dataset'] == 'rml22' and r['direction'] == 'high_to_low']
        mig_hl_d = [r for r in sub_d if r['dataset'] == 'migou_mod' and r['direction'] == 'high_to_low']
        diag_summary[tr] = dict(
            wcp_ess_8scen=float(np.mean([r['ess_wcp'] for r in sub_d])) if sub_d else 0.0,
            wcp_ess_4cross=float(np.mean([r['ess_wcp'] for r in cross_d])) if cross_d else 0.0,
            wcp_ess_rml_hl=float(np.mean([r['ess_wcp'] for r in rml_hl_d])) if rml_hl_d else 0.0,
            wcp_ess_mig_hl=float(np.mean([r['ess_wcp'] for r in mig_hl_d])) if mig_hl_d else 0.0,
            domain_acc_4cross=float(np.mean([r['domain_train_acc'] for r in cross_d])) if cross_d else 0.0,
            pseudocal_temp_4cross=float(np.nanmean([r['pseudocal_temp'] for r in cross_d])) if cross_d else 1.0,
        )

    atomic_json(reports / 'baselines_summary.json', dict(metrics=summary, diagnostics=diag_summary))
    atomic_json(root / 'state.json', dict(status='complete', contexts=len(_selected_contexts(root, cfg, smoke))))
    log(f'Baselines evaluation complete: {root}')
