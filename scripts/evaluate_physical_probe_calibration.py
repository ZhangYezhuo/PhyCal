"""Post-seal verification, isolated reference reuse, marginal + SNR-conditional
evaluation, and PB-DR residual-bridge diagnostics for closed-set v10 (PhyCal-CP).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import softmax

from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.matched_topn import original_ranks
from cpamc.frontier_evaluation import upper_envelope, equal_budget_gain
from cpamc.phycal_conformal import (
    HEADS,
    head_spec,
    pivotal_scores,
    phycal_calibration_records,
)
from cpamc.rank_calibration import rank_to_class
from cpamc.scores import conformal_quantile
from cpamc.confidence_teachers import contexts
from cpamc.physical_probe_calibration import SCORERS, _assemble_source_views
from cpamc.source_training import classifier_curves
from cpamc.uda_shift_baselines import decode_threshold, threshold_record
from cpamc.uda_cdan_sfcp import load_npz, parent_evidence, take
from cpamc.unlabeled_cdf import SourceReference, scores_from_logits, cdf_mass, estimate_cdf
from cpamc.utils import read_json, atomic_json, atomic_npz, file_hash, log
from cpamc.wireless_probes import CHANNEL_VIEWS
from scripts.report_tables import aggregate, write_csv


def _load_folds(fold_path: Path, n_folds: int) -> list[dict]:
    data = load_npz(fold_path)
    return [
        dict(
            fold=k,
            fit_ids=data[f'fold_{k}_fit_ids'],
            selection_ids=data[f'fold_{k}_selection_ids'],
            oof_ids=data[f'fold_{k}_oof_ids'],
        )
        for k in range(n_folds)
    ]


def verify_predictions(root: Path, cfg: dict) -> None:
    """Exhaustive post-seal replay of all target sets, thresholds, OOF source audits, and legacy baselines."""
    protocol = read_json(root / 'protocol.json')
    seal = read_json(root / 'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha

    replay_target = 0
    replay_audit = 0
    legacy_equal = 0
    v9_root = Path(cfg['previous_root'])
    v4_root = Path(cfg['baseline_root'])
    piv_seed = int(cfg['pivotal_seed'])

    for ds, seed, source, target, directory in contexts(root, cfg):
        localpath = directory / 'sealed.json'
        assert file_hash(localpath) == seal['hashes'][str(localpath.relative_to(root))]
        local = read_json(localpath)
        for name, sha in local['hashes'].items():
            assert file_hash(directory / name) == sha
        for path, sha in local['dependencies'].items():
            assert file_hash(Path(path)) == sha
        assert not local['target_labels_used'] and not local['audit_labels_used_for_fitting']
        legacy_equal += int(local['legacy_working_points_bitwise_equal'])

        folds = _load_folds(directory.parent / 'kfold_ids.npz', int(cfg['n_folds']))
        all_oof = np.concatenate([f['oof_ids'] for f in folds])
        assert len(np.unique(all_oof)) == len(all_oof)

        rel = Path(f'seed_{seed}') / ds / source / target
        for scorer in SCORERS:
            sc_dir = directory / scorer
            cal = load_npz(sc_dir / 'source_calibration.npz')
            pb_diag = read_json(sc_dir / 'pbdr_diagnostics.json')['diagnostics']
            cp_ids = cal['ids']
            cp_y = cal['labels']
            src_scores_all = cal['scores'].astype(np.float64)
            oof_rp = {h: cal['oof_rank_posteriors'][j] for j, h in enumerate(HEADS)}
            pb_w = {h: cal[f'pbdr_weights_{h}'] for h in HEADS}
            oof_clean_q = {h: rank_to_class(oof_rp[h][0], src_scores_all[0]) for h in HEADS}
            src_all_s, src_all_y, src_all_id, src_all_q = {}, {}, {}, {}
            for h in HEADS:
                src_all_s[h], src_all_y[h], src_all_id[h], src_all_q[h] = _assemble_source_views(
                    src_scores_all, cp_y, cp_ids, oof_rp, h,
                )

            # Check fold training metadata boundaries.
            for h in HEADS:
                for f in folds:
                    tm = read_json(sc_dir / 'heads' / h / f'fold_{f["fold"]}' / 'training.json')
                    assert tm['status'] == 'complete' and not tm['target_labels_used'] and not tm['target_U_T_inputs_used']

            # Replay OOF source audit masks.
            audit_f = load_npz(sc_dir / 'source_oof_audit.npz')
            audit_recs = read_json(sc_dir / 'source_oof_audit.json')['records']
            classes = src_scores_all.shape[-1]
            audit_masks = np.unpackbits(audit_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            for rec, msk, mlen in zip(audit_recs, audit_masks, audit_f['mask_lens']):
                fold_k = folds[rec['fold']]
                q_pos = np.searchsorted(cp_ids, fold_k['oof_ids'])
                sv = src_scores_all[rec['view'], q_pos]
                if rec['score_space'] == 'pivotal':
                    qv = rank_to_class(oof_rp[rec['head']][rec['view'], q_pos], sv)
                    expected = pivotal_scores(sv, qv, cp_ids[q_pos], piv_seed + 1000 * rec['view']) <= decode_threshold(rec)
                else:
                    expected = sv <= decode_threshold(rec)
                np.testing.assert_array_equal(msk[:int(mlen)], expected)
                replay_audit += 1

            # Replay all target batch thresholds & sets + bitwise legacy equivalence.
            for batch in cfg['seeds']:
                ppath = sc_dir / 'predictions' / f'{batch}.npz'
                pf = load_npz(ppath)
                ids, u, t = pf['ids'], pf['u'], pf['t']
                scores = scores_from_logits(pf['logits'])
                q_cls = {h: rank_to_class(pf['rank_posteriors'][j], scores) for j, h in enumerate(HEADS)}
                expected_extra, _ = phycal_calibration_records(
                    scorer, scores[u], ids[u], {h: q_cls[h][u] for h in HEADS},
                    src_scores_all[0], cp_y, cp_ids, oof_clean_q,
                    src_all_s, src_all_y, src_all_id, src_all_q,
                    pb_w, pb_diag, cfg['coverages'], piv_seed,
                )
                stored_recs = read_json(ppath.with_suffix('.json'))['records']
                n_leg = len(stored_recs) - len(expected_extra)
                assert stored_recs[n_leg:] == expected_extra
                stored_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)

                # Verify legacy masks against sealed v9 / v4 files.
                if scorer == 'split_cdan':
                    old_p = v9_root / rel / 'predictions' / f'{batch}.npz'
                    old_f = load_npz(old_p)
                    old_recs = read_json(old_p.with_suffix('.json'))['records']
                    old_masks = np.unpackbits(old_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                    for idx_r in range(n_leg):
                        rec = stored_recs[idx_r]
                        j = next(
                            j for j, r in enumerate(old_recs)
                            if r['scorer'] == rec['scorer'] and r['method'] == rec['method'] and r['nominal'] == rec['nominal']
                        )
                        np.testing.assert_array_equal(stored_masks[idx_r], old_masks[j])
                else:
                    old_p = v4_root / f'seed_{seed}' / ds / source / 'original' / target / 'predictions' / f'{batch}.npz'
                    old_f = load_npz(old_p)
                    old_recs = read_json(old_p.with_suffix('.json'))['records']
                    old_masks = np.unpackbits(old_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                    for idx_r in range(n_leg):
                        rec = stored_recs[idx_r]
                        j = next(
                            j for j, r in enumerate(old_recs)
                            if r['method'] == rec['method'] and r['nominal'] == rec['nominal']
                        )
                        np.testing.assert_array_equal(stored_masks[idx_r], old_masks[j])

                # Replay all new working point masks on T.
                for idx_r in range(n_leg, len(stored_recs)):
                    rec = stored_recs[idx_r]
                    if rec['score_space'] == 'pivotal':
                        expected = pivotal_scores(scores[t], q_cls[rec['head']][t], ids[t], piv_seed) <= decode_threshold(rec)
                    else:
                        expected = scores[t] <= decode_threshold(rec)
                    np.testing.assert_array_equal(stored_masks[idx_r], expected)
                    replay_target += 1

    atomic_json(root / 'validation.json', dict(
        contexts=len(list(contexts(root, cfg))),
        scorers=list(SCORERS),
        prediction_and_threshold_replays=replay_target,
        source_oof_audit_replays=replay_audit,
        legacy_working_points_bitwise_equal=legacy_equal,
        original_scores_and_roles_unchanged=True,
        target_labels_used_for_fitting=False,
        audit_labels_used_for_fitting=False,
    ))


def verify_and_references(root: Path, cfg: dict) -> None:
    verify_predictions(root, cfg)
    if (root / 'references_sealed.json').exists():
        for name, sha in read_json(root / 'references_sealed.json')['hashes'].items():
            assert file_hash(root / name) == sha
        return

    v9_root = Path(cfg['previous_root'])
    v4_root = Path(cfg['baseline_root'])
    v9_ref_seal = read_json(v9_root / 'references_sealed.json')['hashes']
    v4_ref_seal = read_json(v4_root / 'references_sealed.json')['hashes']
    hashes = {}
    count = 0

    for ds, seed, source, target, directory in contexts(root, cfg):
        rel = Path(f'seed_{seed}') / ds / source / target
        for scorer in SCORERS:
            for batch in cfg['seeds']:
                if scorer == 'split_cdan':
                    old_path = v9_root / rel / 'references' / f'{batch}.npz'
                    for p in (old_path, old_path.with_suffix('.json')):
                        assert file_hash(p) == v9_ref_seal[str(p.relative_to(v9_root))]
                    f = load_npz(old_path)
                    recs = [dict(score_space='marginal', head='reference', **r) for r in read_json(old_path.with_suffix('.json'))['records']]
                else:
                    old_path = v4_root / f'seed_{seed}' / ds / source / 'original' / target / 'references' / f'{batch}.npz'
                    for p in (old_path, old_path.with_suffix('.json')):
                        assert file_hash(p) == v4_ref_seal[str(p.relative_to(v4_root))]
                    f = load_npz(old_path)
                    recs = [dict(scorer='original', score_space='marginal', head='reference', **r) for r in read_json(old_path.with_suffix('.json'))['records']]
                dest = directory / scorer / 'references' / f'{batch}.npz'
                atomic_npz(dest, ids=f['ids'], packed_sets=f['packed_sets'])
                atomic_json(dest.with_suffix('.json'), dict(records=recs, T_labels_used=False, reused_same_score=True))
                count += len(recs)
                for p in (dest, dest.with_suffix('.json')):
                    hashes[str(p.relative_to(root))] = file_hash(p)

    atomic_json(root / 'references_sealed.json', dict(
        hashes=hashes,
        working_points=count,
        reused_same_scoring_function=True,
        reused_after_global_prediction_seal=True,
        T_labels_used=False,
    ))
    atomic_json(root / 'state.json', dict(status='references_sealed', working_points=count))
    log(f'Closed-set v10 predictions verified; {count} same-score references reused across both scorers')


def source_oof_audit(root: Path, cfg: dict) -> list[dict]:
    """Evaluate honest non-circular 1024-frame OOF source audit across all folds."""
    assert (root / 'predictions_sealed.json').exists()
    rows = []
    for ds, seed, source, target, directory in contexts(root, cfg):
        folds = _load_folds(directory.parent / 'kfold_ids.npz', int(cfg['n_folds']))
        for scorer in SCORERS:
            sc_dir = directory / scorer
            cal = load_npz(sc_dir / 'source_calibration.npz')
            cp_ids, cp_y = cal['ids'], cal['labels']
            classes = cal['scores'].shape[-1]
            audit_f = load_npz(sc_dir / 'source_oof_audit.npz')
            audit_recs = read_json(sc_dir / 'source_oof_audit.json')['records']
            audit_masks = np.unpackbits(audit_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)

            # Aggregate per (view, method, nominal) across all K folds -> full 1024 OOF frames!
            grouped_masks = {}
            grouped_y = {}
            for rec, msk, mlen in zip(audit_recs, audit_masks, audit_f['mask_lens']):
                key = (rec['view'], rec['view_name'], rec['method'], rec['score_space'], rec['nominal'])
                q_pos = np.searchsorted(cp_ids, folds[rec['fold']]['oof_ids'])
                grouped_masks.setdefault(key, []).append(msk[:int(mlen)])
                grouped_y.setdefault(key, []).append(cp_y[q_pos])

            for (v, vname, method, space, nominal), m_list in grouped_masks.items():
                full_m = np.concatenate(m_list, axis=0)
                full_y = np.concatenate(grouped_y[(v, vname, method, space, nominal)], axis=0)
                assert len(full_y) == len(cp_ids)
                rows.append(dict(
                    training_seed=seed,
                    dataset=ds,
                    direction=f'{source}_to_{target}',
                    scorer=scorer,
                    view=v,
                    view_name=vname,
                    method=method,
                    score_space=space,
                    nominal=nominal,
                    oof_base_frames=len(full_y),
                    **calibration_metrics(full_m, full_y, nominal),
                ))

    out = root / 'reports'
    out.mkdir(exist_ok=True)
    write_csv(out / 'source_oof_audit_per_seed.csv', rows)
    write_csv(
        out / 'source_oof_audit_across_seeds.csv',
        aggregate(rows, ['dataset', 'direction', 'scorer', 'view_name', 'method', 'nominal'],
                  ['coverage', 'ass', 'absolute_error_pp', 'signed_error_pp']),
    )
    return rows


def evaluate(root: Path, cfg: dict) -> None:
    verify_and_references(root, cfg)
    audit_rows = source_oof_audit(root, cfg)

    rows = []
    conditional = []
    cond_summary = []
    bridge_rows = []
    pbdr_rows = []
    panels = {}
    piv_seed = int(cfg['pivotal_seed'])

    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root']) / dataset / 'metadata.npz') as mf:
            labels, conditions = mf['labels'], mf['snrs']

        for ds, seed, source, target, directory in contexts(root, cfg):
            if ds != dataset:
                continue
            rel = Path(f'seed_{seed}') / ds / source / target
            v9_dir = Path(cfg['previous_root']) / rel
            orig_ev, _ = parent_evidence(Path(cfg['parent_root']) / f'seed_{seed}' / ds / source / 'original' / target)
            common_ctx = dict(training_seed=seed, dataset=ds, direction=f'{source}_to_{target}')

            for scorer in SCORERS:
                sc_dir = directory / scorer
                cal = load_npz(sc_dir / 'source_calibration.npz')
                pb_diag = read_json(sc_dir / 'pbdr_diagnostics.json')['diagnostics']
                cp_ids, cp_y = cal['ids'], cal['labels']
                src_scores_all = cal['scores'].astype(np.float64)
                oof_rp = {h: cal['oof_rank_posteriors'][j] for j, h in enumerate(HEADS)}
                pb_w = {h: cal[f'pbdr_weights_{h}'] for h in HEADS}
                oof_clean_q = {h: rank_to_class(oof_rp[h][0], src_scores_all[0]) for h in HEADS}
                src_all_s, src_all_y, src_all_id, src_all_q = {}, {}, {}, {}
                for h in HEADS:
                    src_all_s[h], src_all_y[h], src_all_id[h], src_all_q[h] = _assemble_source_views(
                        src_scores_all, cp_y, cp_ids, oof_rp, h,
                    )
                    pbdr_rows.append(dict(
                        **common_ctx,
                        scorer=scorer,
                        head=h,
                        tau=pb_diag[h]['tau'],
                        ess_base=pb_diag[h]['ess_base'],
                        ess_base_untempered=pb_diag[h]['ess_base_untempered'],
                        domain_auc_proxy=pb_diag[h]['domain_auc_proxy'],
                        **{f'w_view_{v}': pb_diag[h]['view_weights'][v] if v < len(pb_diag[h]['view_weights']) else 0.0
                           for v in range(len(CHANNEL_VIEWS))},
                    ))

                for batch in cfg['seeds']:
                    ppath = sc_dir / 'predictions' / f'{batch}.npz'
                    pf = load_npz(ppath)
                    ids, u, t = pf['ids'], pf['u'], pf['t']
                    y, uy = labels[ids[t]], labels[ids[u]]
                    cond_t = conditions[ids[t]]
                    scores = scores_from_logits(pf['logits'])
                    classes = scores.shape[1]
                    p_sc = softmax(pf['logits'].astype(float), axis=1)
                    op = softmax(take(orig_ev, ids[t], 'logits').astype(float), axis=1)

                    curves_sc = classifier_curves(p_sc[t], y)
                    env_sc = upper_envelope(curves_sc['fixed_topk'], curves_sc['probability_threshold'])
                    oc = classifier_curves(op, y)
                    orig_curve = upper_envelope(oc['fixed_topk'], oc['probability_threshold'])
                    ranks_sc = original_ranks(p_sc[t])
                    ranks_orig = original_ranks(op)

                    if scorer == 'split_cdan':
                        v9_f = load_npz(v9_dir / 'predictions' / f'{batch}.npz', ('student_logits', 'independent_logits'))
                        sp = softmax(v9_f['student_logits'].astype(float), axis=1)
                        sc_student = classifier_curves(sp[t], y)
                        env_student = upper_envelope(sc_student['fixed_topk'], sc_student['probability_threshold'])
                        ranks_student = original_ranks(sp[t])
                    else:
                        env_student = orig_curve
                        ranks_student = ranks_orig

                    q_cls = {h: rank_to_class(pf['rank_posteriors'][j], scores) for j, h in enumerate(HEADS)}

                    # Residual bridge decomposition on U for each head (marginal PB-DR vs clean OOF vs raw).
                    u_actual = scores[u, uy]
                    for h in HEADS:
                        qu = q_cls[h][u]
                        w_pb = pb_w[h]
                        pb_ref = SourceReference(src_all_id[h], src_all_s[h], src_all_y[h], w_pb * float(len(src_all_s[h])))
                        est_pb = estimate_cdf(scores[u], qu, pb_ref, src_all_q[h], True)
                        clean_ref = SourceReference(cp_ids, src_scores_all[0], cp_y, np.ones(len(cp_ids)))
                        est_cl = estimate_cdf(scores[u], qu, clean_ref, oof_clean_q[h], True)
                        for nominal in cfg['coverages']:
                            oracle = conformal_quantile(u_actual, 1.0 - nominal)
                            truth_u = float(np.mean(u_actual <= oracle))
                            raw_u = float(np.mean((qu * (scores[u] <= oracle)).sum(1)))
                            need = truth_u - raw_u
                            pb_proj = float(est_pb['projected'][np.searchsorted(est_pb['grid'], oracle, side='right') - 1])
                            cl_proj = float(est_cl['projected'][np.searchsorted(est_cl['grid'], oracle, side='right') - 1])
                            pb_res = float(est_pb['residual'][np.searchsorted(est_pb['grid'], oracle, side='right') - 1])
                            cl_res = float(est_cl['residual'][np.searchsorted(est_cl['grid'], oracle, side='right') - 1])
                            bridge_rows.append(dict(
                                **common_ctx,
                                batch_seed=batch,
                                scorer=scorer,
                                head=h,
                                nominal=nominal,
                                raw_cdf_error_pp=100.0 * (raw_u - truth_u),
                                target_needed_pp=100.0 * need,
                                clean_source_residual_pp=100.0 * cl_res,
                                pbdr_residual_pp=100.0 * pb_res,
                                clean_corrected_error_pp=100.0 * (cl_proj - truth_u),
                                pbdr_corrected_error_pp=100.0 * (pb_proj - truth_u),
                            ))

                    # Evaluate all unlabeled predictions + isolated target-labeled LAC references.
                    records = read_json(ppath.with_suffix('.json'))['records']
                    masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                    ref_f = load_npz(sc_dir / 'references' / f'{batch}.npz')
                    np.testing.assert_array_equal(ref_f['ids'], ids[t])
                    records = records + read_json(sc_dir / 'references' / f'{batch}.json')['records']
                    masks = np.concatenate((masks, np.unpackbits(ref_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)), axis=0)

                    common = dict(**common_ctx, batch_seed=batch)
                    for rec, mask in zip(records, masks):
                        rec_scorer = rec['scorer']
                        m = calibration_metrics(mask, y, rec['nominal'])
                        sizes = mask.sum(1)
                        # Check own probability curve gain strictly for current-scorer marginal -log p methods.
                        if rec_scorer == scorer:
                            own_gain = equal_budget_gain(curves_sc['probability_threshold'], m['ass'], m['coverage'])['coverage_lift_pp']
                            if rec.get('score_space', 'marginal') == 'marginal':
                                assert abs(own_gain) < 1e-6, f'Marginal calibration changed fixed score curve: {rec}'
                            own_topn_gain = 100.0 * (m['coverage'] - float((ranks_sc[np.arange(len(y)), y] < sizes).mean()))
                        else:
                            own_gain = equal_budget_gain(sc_student['probability_threshold'], m['ass'], m['coverage'])['coverage_lift_pp']
                            own_topn_gain = 100.0 * (m['coverage'] - float((ranks_student[np.arange(len(y)), y] < sizes).mean()))

                        # Compute per-condition (SNR) coverage metrics for conditional spread summary.
                        cond_covs = []
                        cond_abs = []
                        for kind, values in (('class', y), ('condition', cond_t)):
                            for val in np.unique(values):
                                sel = values == val
                                cm = calibration_metrics(mask[sel], y[sel], rec['nominal'])
                                conditional.append(dict(
                                    **common,
                                    eval_track=scorer,
                                    scorer=rec_scorer,
                                    method=rec['method'],
                                    score_space=rec.get('score_space', 'marginal'),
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
                            eval_track=scorer,
                            scorer=rec_scorer,
                            method=rec['method'],
                            score_space=rec.get('score_space', 'marginal'),
                            nominal=rec['nominal'],
                            budget=rec['budget'],
                            **m,
                            worst_class_coverage=min(float(mask[y == k, k].mean()) for k in np.unique(y)),
                            full_set_rate=float((sizes == classes).mean()),
                            snr_coverage_spread_pp=snr_spread_pp,
                            worst_snr_abs_error_pp=worst_snr_abs_pp,
                            mean_snr_abs_error_pp=mean_snr_abs_pp,
                            original_curve_gain_pp=equal_budget_gain(orig_curve, m['ass'], m['coverage'])['coverage_lift_pp'],
                            student_curve_gain_pp=equal_budget_gain(env_student, m['ass'], m['coverage'])['coverage_lift_pp'],
                            own_probability_curve_gain_pp=own_gain,
                            matched_original_topn_gain_pp=100.0 * (m['coverage'] - float((ranks_orig[np.arange(len(y)), y] < sizes).mean())),
                            matched_own_topn_gain_pp=own_topn_gain,
                        ))

                        if scorer == 'split_cdan' and seed == 42 and batch == 100 and rec['nominal'] == 0.9:
                            if rec['method'] in ('sfcp_independent', 'six_split_residual', cfg['primary_marginal_method'], cfg['primary_conditional_method']) or (rec['method'] == 'target_lac' and rec['budget'] == 1024):
                                panels.setdefault((ds, f'{source}_to_{target}'), {})[f'{rec_scorer}/{rec["method"]}'] = (m['ass'], m['coverage'])
                    if scorer == 'split_cdan' and seed == 42 and batch == 100:
                        panels[(ds, f'{source}_to_{target}')].update(adapted_curve=env_sc, student_curve=env_student)

            log(f'Closed-set v10 evaluated: {ds}, seed={seed}, {source}->{target}')

    out = root / 'reports'
    out.mkdir(exist_ok=True)
    write_csv(out / 'per_batch.csv', rows)
    write_csv(out / 'conditional.csv', conditional)
    write_csv(out / 'pbdr_diagnostics_per_seed.csv', pbdr_rows)
    write_csv(out / 'residual_bridge_per_batch.csv', bridge_rows)

    keys = ['training_seed', 'dataset', 'direction', 'eval_track', 'scorer', 'method', 'score_space', 'nominal', 'budget']
    metrics = [
        'coverage', 'ass', 'signed_error_pp', 'absolute_error_pp', 'undercoverage_pp',
        'empty_rate', 'singleton_rate', 'worst_class_coverage', 'full_set_rate',
        'snr_coverage_spread_pp', 'worst_snr_abs_error_pp', 'mean_snr_abs_error_pp',
        'original_curve_gain_pp', 'student_curve_gain_pp', 'own_probability_curve_gain_pp',
        'matched_original_topn_gain_pp', 'matched_own_topn_gain_pp',
    ]
    per_seed = aggregate(rows, keys, metrics)
    summary = aggregate(per_seed, keys[1:], metrics)
    write_csv(out / 'per_seed.csv', per_seed)
    write_csv(out / 'across_seeds.csv', summary)

    # Aggregate conditional SNR/class table across batches & seeds.
    ck = ['training_seed', 'dataset', 'direction', 'eval_track', 'scorer', 'method', 'nominal', 'budget', 'group', 'value']
    cm = ['coverage', 'ass', 'signed_error_pp', 'absolute_error_pp']
    cond_across = aggregate(aggregate(conditional, ck, cm), ck[1:], cm)
    write_csv(out / 'conditional_summary.csv', cond_across)

    # Aggregate PB-DR diagnostics & residual bridge.
    pb_metrics = ['tau', 'ess_base', 'ess_base_untempered', 'domain_auc_proxy'] + [f'w_view_{v}' for v in range(len(CHANNEL_VIEWS))]
    write_csv(out / 'pbdr_diagnostics.csv', aggregate(pbdr_rows, ['dataset', 'direction', 'scorer', 'head'], pb_metrics))
    bk = ['training_seed', 'dataset', 'direction', 'scorer', 'head', 'nominal']
    bm = ['raw_cdf_error_pp', 'target_needed_pp', 'clean_source_residual_pp', 'pbdr_residual_pp', 'clean_corrected_error_pp', 'pbdr_corrected_error_pp']
    write_csv(out / 'residual_bridge_across_seeds.csv', aggregate(aggregate(bridge_rows, bk, bm), bk[1:], bm))

    # Build human-readable Markdown report.
    lines = [
        '# 闭集 v10（PhyCal-CP）：无线物理探针、5折交叉拟合 PB-DR 与 SNR 枢轴条件共形',
        '',
        f'- 边际主方法：`{cfg["primary_marginal_method"]}`；SNR 条件主方法：`{cfg["primary_conditional_method"]}`。',
        '- 双评分器统一执行：`split_cdan`（适配评分器主对比）与 `original`（冻结原始源 ResNet18 纯 Post-hoc 校准）。',
        '- 目标标签与目标真实 SNR 未进入任何训练、选模、密度比或阈值步骤；MIGOU 为距离/信道/SNR 伴随变化。',
        '',
        '## 1. 主对比表（90% nominal，split_cdan 评分器轨道）',
        '',
        '|数据|方向|评分器|方法|coverage|边际MAE(pp)|ASS|最差类|SNR极差(pp)|最差SNR MAE(pp)|',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    show_methods = {
        'sfcp_independent', 'six_split_residual',
        'cf_v5feat_source_res', 'cf_v5feat_pbdr_marginal',
        'cf_tail_mono_pbdr_marginal', 'phy_analytic_pbdr_marginal',
        'phy_full_raw', 'phy_full_source_res',
        'phy_full_pbdr_marginal', 'phy_full_pbdr_pivotal',
    }
    for r in summary:
        if r['eval_track'] == 'split_cdan' and r['nominal'] == 0.9:
            if (r['method'] in show_methods and r['budget'] == 0) or (r['method'] == 'target_lac' and r['budget'] == 1024):
                lines.append(
                    f'|{r["dataset"]}|{r["direction"]}|{r["scorer"]}|{r["method"]}|'
                    f'{100 * r["coverage"]:.2f}%|{r["absolute_error_pp"]:.2f}|{r["ass"]:.3f}|'
                    f'{100 * r["worst_class_coverage"]:.2f}%|{r["snr_coverage_spread_pp"]:.2f}|{r["worst_snr_abs_error_pp"]:.2f}|'
                )

    lines += [
        '',
        '## 2. 纯 Post-hoc 冻结原始源模型表（90% nominal，original ResNet18 轨道）',
        '',
        '|数据|方向|方法|coverage|边际MAE(pp)|ASS|最差类|SNR极差(pp)|最差SNR MAE(pp)|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    show_orig = {
        'source_lac', 'raw_soft', 'dr_raw', 'qtc', 'sfcp_shared_features', 'sfcp_independent',
        'cf_v5feat_pbdr_marginal', 'phy_analytic_pbdr_marginal',
        'phy_full_source_res', 'phy_full_pbdr_marginal', 'phy_full_pbdr_pivotal',
    }
    for r in summary:
        if r['eval_track'] == 'original' and r['nominal'] == 0.9:
            if (r['method'] in show_orig and r['budget'] == 0) or (r['method'] == 'target_lac' and r['budget'] == 1024):
                lines.append(
                    f'|{r["dataset"]}|{r["direction"]}|{r["method"]}|'
                    f'{100 * r["coverage"]:.2f}%|{r["absolute_error_pp"]:.2f}|{r["ass"]:.3f}|'
                    f'{100 * r["worst_class_coverage"]:.2f}%|{r["snr_coverage_spread_pp"]:.2f}|{r["worst_snr_abs_error_pp"]:.2f}|'
                )
    (out / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')

    # Generate diagnostic figures.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if panels:
        n_panels = len(panels)
        ncols = min(4, n_panels)
        nrows = int(np.ceil(n_panels / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.0 * nrows), sharey=True, squeeze=False)
        for ax, ((ds, direction), panel) in zip(axes.flat, panels.items()):
            for name, value in panel.items():
                if name.endswith('_curve'):
                    ax.plot(value['ass'], 100 * value['coverage'], label=name, alpha=0.7)
                else:
                    ax.scatter(value[0], 100 * value[1], label=name, s=38)
            ax.axhline(90, color='grey', ls='--')
            ax.set_title(f'{ds} {direction}')
            ax.set_xlabel('ASS')
            ax.set_ylim(0, 101)
            ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=6)
        for r_ax in axes[:, 0]:
            r_ax.set_ylabel('Coverage (%)')
        fig.tight_layout()
        fig.savefig(out / 'coverage_ASS_8_panels.png', dpi=160)
        plt.close(fig)

    # RML22 SNR-conditional coverage comparison figure (marginal vs pivotal).
    rml_dirs = [d for d in ('low_to_high', 'high_to_low', 'low_to_low', 'high_to_high')
                if any(r['dataset'] == 'rml22' and r['direction'] == d for r in cond_across)]
    if rml_dirs:
        fig, axes = plt.subplots(1, len(rml_dirs), figsize=(4.5 * len(rml_dirs), 4.0), sharey=True, squeeze=False)
        plot_methods = [
            ('six_split_residual', 'v9 marginal', '--o'),
            ('phy_full_pbdr_marginal', 'v10 PB-DR marginal', '-s'),
            ('phy_full_pbdr_pivotal', 'v10 PB-DR pivotal', '-^'),
            ('target_lac', 'Target LAC (1024)', ':d'),
        ]
        for ax, direction in zip(axes[0], rml_dirs):
            for mname, label, style in plot_methods:
                sub = [
                    r for r in cond_across
                    if r['dataset'] == 'rml22' and r['direction'] == direction
                    and r['eval_track'] == 'split_cdan' and r['scorer'] == 'split_cdan'
                    and r['method'] == mname and r['nominal'] == 0.9 and r['group'] == 'condition'
                    and (r['budget'] == 1024 if mname == 'target_lac' else r['budget'] == 0)
                ]
                sub.sort(key=lambda r: r['value'])
                if sub:
                    ax.plot([r['value'] for r in sub], [100 * r['coverage'] for r in sub], style, label=label)
            ax.axhline(90.0, color='grey', ls='--')
            ax.set_title(f'RML22 {direction}')
            ax.set_xlabel('SNR (dB)')
            ax.set_ylim(55, 102)
            ax.grid(alpha=0.25)
        axes[0, 0].set_ylabel('Conditional Coverage (%)')
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / 'snr_conditional_coverage.png', dpi=160)
        plt.close(fig)

    atomic_json(root / 'state.json', dict(
        status='complete',
        contexts=len(list(contexts(root, cfg))),
        scorers=list(SCORERS),
        unlabeled_working_points=sum(r['budget'] == 0 for r in rows),
        reference_working_points=sum(r['budget'] > 0 for r in rows),
        source_oof_audit_rows=len(audit_rows),
        primary_marginal_method=cfg['primary_marginal_method'],
        primary_conditional_method=cfg['primary_conditional_method'],
    ))
    log(f'Closed-set v10 PhyCal-CP evaluation complete: {out}')
