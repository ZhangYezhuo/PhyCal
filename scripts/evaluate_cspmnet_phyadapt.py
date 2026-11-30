"""Post-seal verification, isolated CSPMNet target_lac references, marginal +
SNR-conditional evaluation, and cross-backbone (CSPMNet vs sealed ResNet18)
matched-ASS frontier comparison for Phase 4 (cspmnet_phycal_v1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import softmax

from cpamc.calibration_label_ablation import nested_label_subsets, calibrate_frozen_scores, calibration_metrics
from cpamc.cspmnet_phyadapt import CSPM_SCORERS, CSPM_HEADS, cspm_baseline_records
from cpamc.matched_topn import original_ranks
from cpamc.frontier_evaluation import upper_envelope, equal_budget_gain
from cpamc.phycal_conformal import pivotal_scores
from cpamc.view_mixture import snr_adaptive_scores, v11_calibration_records
from cpamc.rank_calibration import rank_to_class
from cpamc.scores import conformal_quantile
from cpamc.confidence_teachers import contexts
from cpamc.physical_probe_calibration import _assemble_source_views
from cpamc.view_mixture_calibration import _load_folds, _assemble_source_snr_q
from cpamc.source_training import classifier_curves
from cpamc.uda_shift_baselines import decode_threshold, threshold_record
from cpamc.uda_cdan_sfcp import load_npz, parent_evidence, take
from cpamc.unlabeled_cdf import SourceReference, scores_from_logits, estimate_cdf
from cpamc.utils import read_json, atomic_json, atomic_npz, file_hash, log
from cpamc.wireless_probes import CHANNEL_VIEWS
from scripts.report_tables import aggregate, write_csv


def verify_predictions(root: Path, cfg: dict) -> None:
    """Exhaustive post-seal replay of all CSPMNet baselines, v11 sets/thresholds, and OOF source audits."""
    protocol = read_json(root / 'protocol.json')
    seal = read_json(root / 'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha

    replay_target = 0
    replay_audit = 0
    piv_seed = int(cfg['pivotal_seed'])
    cov_list = [float(c) for c in cfg['coverages']]

    for ds, seed, source, target, directory in contexts(root, cfg):
        localpath = directory / 'sealed.json'
        assert file_hash(localpath) == seal['hashes'][str(localpath.relative_to(root))]
        local = read_json(localpath)
        for name, sha in local['hashes'].items():
            assert file_hash(directory / name) == sha
        for path, sha in local['dependencies'].items():
            assert file_hash(Path(path)) == sha
        assert not local['target_labels_used'] and not local['audit_labels_used_for_fitting']

        folds = _load_folds(directory.parent / 'kfold_ids.npz', int(cfg['n_folds']))
        all_oof = np.concatenate([f['oof_ids'] for f in folds])
        assert len(np.unique(all_oof)) == len(all_oof)

        for scorer in CSPM_SCORERS:
            sc_dir = directory / scorer
            cal = load_npz(sc_dir / 'source_calibration.npz')
            sx_diag = read_json(sc_dir / 'simplex_diagnostics.json')['diagnostics']
            cp_ids, cp_y = cal['ids'], cal['labels']
            src_scores_all = cal['scores'].astype(np.float64)
            classes = src_scores_all.shape[-1]
            raw_oof_rp = {h: cal['raw_oof_rank_posteriors'][j] for j, h in enumerate(CSPM_HEADS)}
            cal_oof_rp = {h: cal['cal_oof_rank_posteriors'][j] for j, h in enumerate(CSPM_HEADS)}
            oof_snr_q = {h: cal['oof_snr_quantiles'][j] for j, h in enumerate(CSPM_HEADS)}
            sx_w = {h: cal[f'simplex_weights_{h}'] for h in CSPM_HEADS}
            oof_raw_clean_q = {h: rank_to_class(raw_oof_rp[h][0], src_scores_all[0]) for h in CSPM_HEADS}

            src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq = {}, {}, {}, {}, {}
            for h in CSPM_HEADS:
                src_all_s[h], src_all_y[h], src_all_id[h], src_all_q[h] = _assemble_source_views(
                    src_scores_all, cp_y, cp_ids, cal_oof_rp, h,
                )
                src_all_sq[h] = _assemble_source_snr_q(oof_snr_q[h], h)

            # Replay OOF source audit masks.
            audit_f = load_npz(sc_dir / 'source_oof_audit.npz')
            audit_recs = read_json(sc_dir / 'source_oof_audit.json')['records']
            audit_masks = np.unpackbits(audit_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            for rec, msk, mlen in zip(audit_recs, audit_masks, audit_f['mask_lens']):
                fold_k = folds[rec['fold']]
                q_pos = np.searchsorted(cp_ids, fold_k['oof_ids'])
                sv = src_scores_all[rec['view'], q_pos]
                sp = rec['score_space']
                if sp == 'pivotal':
                    qv = rank_to_class(cal_oof_rp[rec['head']][rec['view'], q_pos], sv)
                    expected = pivotal_scores(sv, qv, cp_ids[q_pos], piv_seed + 1000 * rec['view']) <= decode_threshold(rec)
                elif sp == 'snr_adaptive':
                    ci = cov_list.index(float(rec['nominal']))
                    expected = snr_adaptive_scores(sv, oof_snr_q[rec['head']][ci, rec['view'], q_pos]) <= decode_threshold(rec)
                else:
                    expected = sv <= decode_threshold(rec)
                np.testing.assert_array_equal(msk[:int(mlen)], expected)
                replay_audit += 1

            # Replay all target batch thresholds & prediction sets.
            for batch in cfg['seeds']:
                ppath = sc_dir / 'predictions' / f'{batch}.npz'
                pf = load_npz(ppath)
                ids, u, t = pf['ids'], pf['u'], pf['t']
                z = pf['logits']
                scores = scores_from_logits(z)
                q_raw_cls = {h: rank_to_class(pf['raw_rank_posteriors'][j], scores) for j, h in enumerate(CSPM_HEADS)}
                q_cal_cls = {h: rank_to_class(pf['cal_rank_posteriors'][j], scores) for j, h in enumerate(CSPM_HEADS)}
                q_snr_u = {h: pf['snr_quantiles'][j][:, u] for j, h in enumerate(CSPM_HEADS)}
                q_snr_t = {h: pf['snr_quantiles'][j][:, t] for j, h in enumerate(CSPM_HEADS)}

                exp_base = cspm_baseline_records(
                    scorer, src_scores_all[0], cp_y, cp_ids, z[u], scores[u], pf['sfcp_independent'][u], cov_list,
                )
                exp_v11, _ = v11_calibration_records(
                    scorer, scores[u], ids[u],
                    {h: q_raw_cls[h][u] for h in CSPM_HEADS},
                    {h: q_cal_cls[h][u] for h in CSPM_HEADS},
                    q_snr_u,
                    src_scores_all[0], cp_y, cp_ids, oof_raw_clean_q,
                    src_all_s, src_all_y, src_all_id, src_all_q, src_all_sq,
                    sx_w, sx_diag, cov_list, piv_seed,
                    heads=CSPM_HEADS,
                )
                stored_recs = read_json(ppath.with_suffix('.json'))['records']
                assert stored_recs == exp_base + exp_v11
                stored_masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                for rec, msk in zip(stored_recs, stored_masks):
                    sp = rec['score_space']
                    if sp == 'pivotal':
                        expected = pivotal_scores(scores[t], q_cal_cls[rec['head']][t], ids[t], piv_seed) <= decode_threshold(rec)
                    elif sp == 'snr_adaptive':
                        ci = cov_list.index(float(rec['nominal']))
                        expected = snr_adaptive_scores(scores[t], q_snr_t[rec['head']][ci]) <= decode_threshold(rec)
                    else:
                        expected = scores[t] <= decode_threshold(rec)
                    np.testing.assert_array_equal(msk, expected)
                    replay_target += 1

    atomic_json(root / 'validation.json', dict(
        contexts=len(list(contexts(root, cfg))),
        scorers=list(CSPM_SCORERS),
        heads=list(CSPM_HEADS),
        prediction_and_threshold_replays=replay_target,
        source_oof_audit_replays=replay_audit,
        original_roles_and_waveforms_unchanged=True,
        target_labels_used_for_fitting=False,
        audit_labels_used_for_fitting=False,
    ))


def build_references(root: Path, cfg: dict) -> None:
    """Compute isolated target_lac references on frozen CSPMNet scores strictly AFTER global seal."""
    verify_predictions(root, cfg)
    if (root / 'references_sealed.json').exists():
        for name, sha in read_json(root / 'references_sealed.json')['hashes'].items():
            assert file_hash(root / name) == sha
        return

    budgets = [int(b) for b in cfg.get('reference_budgets', [64, 128, 256, 512, 1024])]
    cov_list = [float(c) for c in cfg['coverages']]
    hashes = {}
    count = 0

    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root']) / dataset / 'metadata.npz') as mf:
            labels = mf['labels']
        for ds, seed, source, target, directory in contexts(root, cfg):
            if ds != dataset:
                continue
            for scorer in CSPM_SCORERS:
                for batch in cfg['seeds']:
                    pf = load_npz(directory / scorer / 'predictions' / f'{batch}.npz', ('ids', 'u', 't', 'logits'))
                    ids, u, t = pf['ids'], pf['u'], pf['t']
                    scores = scores_from_logits(pf['logits'])
                    u_y = labels[ids[u]]
                    subsets = nested_label_subsets(ids[u], budgets, int(batch) + 2026)
                    recs, masks = [], []
                    for b in budgets:
                        ix = subsets[b]
                        for nominal in cov_list:
                            msk, thr = calibrate_frozen_scores(scores[u], scores[t], u_y, ix, nominal)
                            recs.append(dict(
                                scorer=scorer,
                                head='reference',
                                method='target_lac',
                                score_space='marginal',
                                nominal=nominal,
                                budget=int(b),
                                **threshold_record(thr),
                                diagnostics={},
                            ))
                            masks.append(msk)
                    dest = directory / scorer / 'references' / f'{batch}.npz'
                    atomic_npz(dest, ids=ids[t], packed_sets=np.packbits(np.stack(masks, axis=0), axis=2))
                    atomic_json(dest.with_suffix('.json'), dict(records=recs, T_labels_used=False, computed_after_global_seal=True))
                    count += len(recs)
                    for p in (dest, dest.with_suffix('.json')):
                        hashes[str(p.relative_to(root))] = file_hash(p)

    atomic_json(root / 'references_sealed.json', dict(
        hashes=hashes,
        working_points=count,
        computed_after_global_prediction_seal=True,
        T_labels_used=False,
    ))
    atomic_json(root / 'state.json', dict(status='references_sealed', working_points=count))
    log(f'Phase 4 CSPMNet predictions verified; {count} isolated target_lac references sealed')


def source_oof_audit(root: Path, cfg: dict) -> list[dict]:
    assert (root / 'predictions_sealed.json').exists()
    rows = []
    for ds, seed, source, target, directory in contexts(root, cfg):
        folds = _load_folds(directory.parent / 'kfold_ids.npz', int(cfg['n_folds']))
        for scorer in CSPM_SCORERS:
            sc_dir = directory / scorer
            cal = load_npz(sc_dir / 'source_calibration.npz')
            cp_ids, cp_y = cal['ids'], cal['labels']
            classes = cal['scores'].shape[-1]
            audit_f = load_npz(sc_dir / 'source_oof_audit.npz')
            audit_recs = read_json(sc_dir / 'source_oof_audit.json')['records']
            audit_masks = np.unpackbits(audit_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
            grouped_m, grouped_y = {}, {}
            for rec, msk, mlen in zip(audit_recs, audit_masks, audit_f['mask_lens']):
                key = (rec['view'], rec['view_name'], rec['method'], rec['score_space'], rec['nominal'])
                q_pos = np.searchsorted(cp_ids, folds[rec['fold']]['oof_ids'])
                grouped_m.setdefault(key, []).append(msk[:int(mlen)])
                grouped_y.setdefault(key, []).append(cp_y[q_pos])
            for (v, vname, method, space, nominal), m_list in grouped_m.items():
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
    build_references(root, cfg)
    audit_rows = source_oof_audit(root, cfg)

    rows = []
    conditional = []
    bridge_rows = []
    simplex_rows = []
    acc_rows = []
    panels = {}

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

            # Preload cspmnet_source predictions per batch for cspmnet_source curve reference.
            cspm_src_preds = {
                b: load_npz(directory / 'cspmnet_source' / 'predictions' / f'{b}.npz', ('ids', 't', 'logits'))
                for b in cfg['seeds']
            }

            for scorer in CSPM_SCORERS:
                sc_dir = directory / scorer
                cal = load_npz(sc_dir / 'source_calibration.npz')
                sx_diag = read_json(sc_dir / 'simplex_diagnostics.json')['diagnostics']
                cp_ids, cp_y = cal['ids'], cal['labels']
                src_scores_all = cal['scores'].astype(np.float64)
                raw_oof_rp = {h: cal['raw_oof_rank_posteriors'][j] for j, h in enumerate(CSPM_HEADS)}
                cal_oof_rp = {h: cal['cal_oof_rank_posteriors'][j] for j, h in enumerate(CSPM_HEADS)}
                sx_w = {h: cal[f'simplex_weights_{h}'] for h in CSPM_HEADS}
                oof_raw_clean_q = {h: rank_to_class(raw_oof_rp[h][0], src_scores_all[0]) for h in CSPM_HEADS}

                src_all_s, src_all_y, src_all_id, src_all_q = {}, {}, {}, {}
                for h in CSPM_HEADS:
                    src_all_s[h], src_all_y[h], src_all_id[h], src_all_q[h] = _assemble_source_views(
                        src_scores_all, cp_y, cp_ids, cal_oof_rp, h,
                    )
                    d = sx_diag[h]
                    simplex_rows.append(dict(
                        **common_ctx,
                        scorer=scorer,
                        head=h,
                        delta_snr_sd=d['delta_snr_sd'],
                        semigroup_projected_clean=int(d['semigroup_projected_clean']),
                        view_clf_train_acc=d['view_clf_train_acc'],
                        clean_self_check_pi0=d['clean_self_check_pi0'],
                        ess_base=d['ess_base'],
                        ess_views=d['ess_views'],
                        **{f'pi_view_{v}': d['view_weights'][v] if v < len(d['view_weights']) else 0.0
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

                    # Reference curves: own CSPMNet, cspmnet_source, sealed ResNet18 original, sealed ResNet18 split_cdan.
                    curves_sc = classifier_curves(p_sc[t], y)
                    env_sc = upper_envelope(curves_sc['fixed_topk'], curves_sc['probability_threshold'])
                    ranks_sc = original_ranks(p_sc[t])

                    cs_f = cspm_src_preds[batch]
                    np.testing.assert_array_equal(cs_f['ids'], ids)
                    p_csrc = softmax(cs_f['logits'].astype(float), axis=1)
                    csrc_c = classifier_curves(p_csrc[t], y)
                    env_csrc = upper_envelope(csrc_c['fixed_topk'], csrc_c['probability_threshold'])

                    p_rorig = softmax(take(orig_ev, ids[t], 'logits').astype(float), axis=1)
                    rorig_c = classifier_curves(p_rorig, y)
                    env_rorig = upper_envelope(rorig_c['fixed_topk'], rorig_c['probability_threshold'])
                    ranks_rorig = original_ranks(p_rorig)

                    v9_f = load_npz(v9_dir / 'predictions' / f'{batch}.npz', ('ids', 't', 'logits'))
                    np.testing.assert_array_equal(v9_f['ids'], ids)
                    p_rsplit = softmax(v9_f['logits'].astype(float), axis=1)
                    rsplit_c = classifier_curves(p_rsplit[t], y)
                    env_rsplit = upper_envelope(rsplit_c['fixed_topk'], rsplit_c['probability_threshold'])
                    ranks_rsplit = original_ranks(p_rsplit[t])

                    acc_rows.append(dict(
                        **common_ctx,
                        batch_seed=batch,
                        scorer=scorer,
                        top1_accuracy=float((p_sc[t].argmax(1) == y).mean()),
                        resnet_orig_top1_accuracy=float((p_rorig.argmax(1) == y).mean()),
                        resnet_split_top1_accuracy=float((p_rsplit[t].argmax(1) == y).mean()),
                        mean_nll=float(scores[t, y].mean()),
                    ))

                    # Residual bridge on U.
                    q_raw_cls = {h: rank_to_class(pf['raw_rank_posteriors'][j], scores) for j, h in enumerate(CSPM_HEADS)}
                    q_cal_cls = {h: rank_to_class(pf['cal_rank_posteriors'][j], scores) for j, h in enumerate(CSPM_HEADS)}
                    u_actual = scores[u, uy]
                    for h in CSPM_HEADS:
                        qu_raw, qu_cal = q_raw_cls[h][u], q_cal_cls[h][u]
                        sx_ref = SourceReference(src_all_id[h], src_all_s[h], src_all_y[h], sx_w[h] * float(len(src_all_s[h])))
                        est_sx = estimate_cdf(scores[u], qu_cal, sx_ref, src_all_q[h], True)
                        clean_ref = SourceReference(cp_ids, src_scores_all[0], cp_y, np.ones(len(cp_ids)))
                        est_cl = estimate_cdf(scores[u], qu_raw, clean_ref, oof_raw_clean_q[h], True)
                        for nominal in cfg['coverages']:
                            oracle = conformal_quantile(u_actual, 1.0 - nominal)
                            truth_u = float(np.mean(u_actual <= oracle))
                            raw_cal_u = float(np.mean((qu_cal * (scores[u] <= oracle)).sum(1)))
                            sx_proj = float(est_sx['projected'][np.searchsorted(est_sx['grid'], oracle, side='right') - 1])
                            cl_proj = float(est_cl['projected'][np.searchsorted(est_cl['grid'], oracle, side='right') - 1])
                            sx_res = float(est_sx['residual'][np.searchsorted(est_sx['grid'], oracle, side='right') - 1])
                            cl_res = float(est_cl['residual'][np.searchsorted(est_cl['grid'], oracle, side='right') - 1])
                            bridge_rows.append(dict(
                                **common_ctx,
                                batch_seed=batch,
                                scorer=scorer,
                                head=h,
                                nominal=nominal,
                                recal_raw_cdf_error_pp=100.0 * (raw_cal_u - truth_u),
                                target_needed_pp=100.0 * (truth_u - raw_cal_u),
                                clean_residual_pp=100.0 * cl_res,
                                simplex_residual_pp=100.0 * sx_res,
                                clean_corrected_error_pp=100.0 * (cl_proj - truth_u),
                                simplex_corrected_error_pp=100.0 * (sx_proj - truth_u),
                            ))

                    records = read_json(ppath.with_suffix('.json'))['records']
                    masks = np.unpackbits(pf['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                    ref_f = load_npz(sc_dir / 'references' / f'{batch}.npz')
                    np.testing.assert_array_equal(ref_f['ids'], ids[t])
                    records = records + read_json(sc_dir / 'references' / f'{batch}.json')['records']
                    masks = np.concatenate((masks, np.unpackbits(ref_f['packed_sets'], axis=2)[:, :, :classes].astype(bool)), axis=0)

                    common = dict(**common_ctx, batch_seed=batch)
                    for rec, mask in zip(records, masks):
                        m = calibration_metrics(mask, y, rec['nominal'])
                        sizes = mask.sum(1)
                        own_gain = equal_budget_gain(curves_sc['probability_threshold'], m['ass'], m['coverage'])['coverage_lift_pp']
                        if rec.get('score_space', 'marginal') == 'marginal':
                            assert abs(own_gain) < 1e-6, f'Marginal calibration changed fixed score curve: {rec}'
                        cond_covs, cond_abs = [], []
                        for kind, values in (('class', y), ('condition', cond_t)):
                            for val in np.unique(values):
                                sel = values == val
                                cm = calibration_metrics(mask[sel], y[sel], rec['nominal'])
                                conditional.append(dict(
                                    **common,
                                    scorer=scorer,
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

                        rows.append(dict(
                            **common,
                            scorer=scorer,
                            method=rec['method'],
                            score_space=rec.get('score_space', 'marginal'),
                            nominal=rec['nominal'],
                            budget=rec['budget'],
                            **m,
                            worst_class_coverage=min(float(mask[y == k, k].mean()) for k in np.unique(y)),
                            full_set_rate=float((sizes == classes).mean()),
                            snr_coverage_spread_pp=100.0 * (max(cond_covs) - min(cond_covs)) if len(cond_covs) > 1 else 0.0,
                            worst_snr_abs_error_pp=max(cond_abs) if cond_abs else m['absolute_error_pp'],
                            mean_snr_abs_error_pp=float(np.mean(cond_abs)) if cond_abs else m['absolute_error_pp'],
                            own_probability_curve_gain_pp=own_gain,
                            cspmnet_source_curve_gain_pp=equal_budget_gain(env_csrc, m['ass'], m['coverage'])['coverage_lift_pp'],
                            resnet_orig_curve_gain_pp=equal_budget_gain(env_rorig, m['ass'], m['coverage'])['coverage_lift_pp'],
                            resnet_split_curve_gain_pp=equal_budget_gain(env_rsplit, m['ass'], m['coverage'])['coverage_lift_pp'],
                            matched_own_topn_gain_pp=100.0 * (m['coverage'] - float((ranks_sc[np.arange(len(y)), y] < sizes).mean())),
                            matched_resnet_orig_topn_gain_pp=100.0 * (m['coverage'] - float((ranks_rorig[np.arange(len(y)), y] < sizes).mean())),
                            matched_resnet_split_topn_gain_pp=100.0 * (m['coverage'] - float((ranks_rsplit[np.arange(len(y)), y] < sizes).mean())),
                        ))

                        if seed == 42 and batch == 100 and rec['nominal'] == 0.9:
                            p_dict = panels.setdefault((ds, f'{source}_to_{target}'), {})
                            if scorer == 'cspmnet_phy_cdan' and rec['method'] in (
                                'sfcp_independent', cfg['primary_marginal_method'], cfg['primary_conditional_method'],
                            ):
                                p_dict[f'CSPM_phy/{rec["method"]}'] = (m['ass'], m['coverage'])
                            elif scorer == 'cspmnet_source' and rec['method'] == cfg['primary_marginal_method']:
                                p_dict['CSPM_src/phy_simplex'] = (m['ass'], m['coverage'])
                    if seed == 42 and batch == 100:
                        p_dict = panels.setdefault((ds, f'{source}_to_{target}'), {})
                        p_dict[f'{scorer}_curve'] = env_sc
                        p_dict['resnet_orig_curve'] = env_rorig
                        p_dict['resnet_split_curve'] = env_rsplit

            log(f'Phase 4 CSPMNet evaluated: {ds}, seed={seed}, {source}->{target}')

    out = root / 'reports'
    out.mkdir(exist_ok=True)
    write_csv(out / 'per_batch.csv', rows)
    write_csv(out / 'conditional.csv', conditional)
    write_csv(out / 'simplex_diagnostics_per_seed.csv', simplex_rows)
    write_csv(out / 'residual_bridge_per_batch.csv', bridge_rows)
    write_csv(out / 'backbone_accuracy_per_batch.csv', acc_rows)

    keys = ['training_seed', 'dataset', 'direction', 'scorer', 'method', 'score_space', 'nominal', 'budget']
    metrics = [
        'coverage', 'ass', 'signed_error_pp', 'absolute_error_pp', 'undercoverage_pp',
        'empty_rate', 'singleton_rate', 'worst_class_coverage', 'full_set_rate',
        'snr_coverage_spread_pp', 'worst_snr_abs_error_pp', 'mean_snr_abs_error_pp',
        'own_probability_curve_gain_pp', 'cspmnet_source_curve_gain_pp',
        'resnet_orig_curve_gain_pp', 'resnet_split_curve_gain_pp',
        'matched_own_topn_gain_pp', 'matched_resnet_orig_topn_gain_pp', 'matched_resnet_split_topn_gain_pp',
    ]
    per_seed = aggregate(rows, keys, metrics)
    summary = aggregate(per_seed, keys[1:], metrics)
    write_csv(out / 'per_seed.csv', per_seed)
    write_csv(out / 'across_seeds.csv', summary)

    ak = ['training_seed', 'dataset', 'direction', 'scorer']
    am = ['top1_accuracy', 'resnet_orig_top1_accuracy', 'resnet_split_top1_accuracy', 'mean_nll']
    write_csv(out / 'backbone_accuracy_across_seeds.csv', aggregate(aggregate(acc_rows, ak, am), ak[1:], am))

    ck = ['training_seed', 'dataset', 'direction', 'scorer', 'method', 'nominal', 'budget', 'group', 'value']
    cm = ['coverage', 'ass', 'signed_error_pp', 'absolute_error_pp']
    cond_across = aggregate(aggregate(conditional, ck, cm), ck[1:], cm)
    write_csv(out / 'conditional_summary.csv', cond_across)

    sx_metrics = ['delta_snr_sd', 'semigroup_projected_clean', 'view_clf_train_acc', 'clean_self_check_pi0', 'ess_base', 'ess_views'] + [
        f'pi_view_{v}' for v in range(len(CHANNEL_VIEWS))
    ]
    write_csv(out / 'simplex_diagnostics.csv', aggregate(simplex_rows, ['dataset', 'direction', 'scorer', 'head'], sx_metrics))

    bk = ['training_seed', 'dataset', 'direction', 'scorer', 'head', 'nominal']
    bm = [
        'recal_raw_cdf_error_pp', 'target_needed_pp',
        'clean_residual_pp', 'simplex_residual_pp',
        'clean_corrected_error_pp', 'simplex_corrected_error_pp',
    ]
    write_csv(out / 'residual_bridge_across_seeds.csv', aggregate(aggregate(bridge_rows, bk, bm), bk[1:], bm))

    # Build human-readable Markdown report.
    lines = [
        '# Phase 4（cspmnet_phycal_v1）：CSPMNet 第二骨干跨架构验证与无线物理感知重训 + PhyCal-CP v11 校准',
        '',
        f'- 预声明主评分器：`{cfg["primary_scorer"]}`；主边际方法：`{cfg["primary_marginal_method"]}`；主 SNR 条件方法：`{cfg["primary_conditional_method"]}`；实例条件分支：`{cfg["secondary_pivotal_method"]}`。',
        '- `CSPMNet.py` 与 `cpamc/models.py` 原始架构保持不变；只读校验并复用 `v4` 划分/原波形与 `v10` 评分器无关盲点去噪器。',
        '- 严格区分（1）校准准确度（边际 MAE、逐 SNR 极差、最差类）与（2）跨骨干同 ASS 曲线增益（相对 `ResNet18 original` 与 `ResNet18 split_cdan`）。',
        '',
        '## 1. 物理感知重训 + CDAN 主轨道（90% nominal，cspmnet_phy_cdan）',
        '',
        '|数据|方向|方法|coverage|边际MAE(pp)|ASS|最差类|SNR极差(pp)|相对ResNet-orig同ASS(pp)|相对ResNet-split同ASS(pp)|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    show = {
        'source_lac', 'raw_soft', 'sfcp_independent',
        'cf_v5feat_simplex_pbdr_marginal', 'phy_full_source_res',
        'phy_full_simplex_pbdr_marginal', 'phy_full_snr_adaptive', 'phy_full_simplex_pivotal',
    }
    for sc_title, sc_name in (
        (None, 'cspmnet_phy_cdan'),
        ('## 2. 纯 Post-hoc 冻结源域第二骨干轨道（90% nominal，cspmnet_source）', 'cspmnet_source'),
    ):
        if sc_title:
            lines += [
                '',
                sc_title,
                '',
                '|数据|方向|方法|coverage|边际MAE(pp)|ASS|最差类|SNR极差(pp)|相对ResNet-orig同ASS(pp)|相对ResNet-split同ASS(pp)|',
                '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
            ]
        for r in summary:
            if r['scorer'] == sc_name and r['nominal'] == 0.9:
                if (r['method'] in show and r['budget'] == 0) or (r['method'] == 'target_lac' and r['budget'] == 1024):
                    lines.append(
                        f'|{r["dataset"]}|{r["direction"]}|{r["method"]}|'
                        f'{100 * r["coverage"]:.2f}%|{r["absolute_error_pp"]:.2f}|{r["ass"]:.3f}|'
                        f'{100 * r["worst_class_coverage"]:.2f}%|{r["snr_coverage_spread_pp"]:.2f}|'
                        f'{r["resnet_orig_curve_gain_pp"]:+.2f}|{r["resnet_split_curve_gain_pp"]:+.2f}|'
                    )
    (out / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')

    # Figures.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if panels:
        n_panels = len(panels)
        ncols = min(4, n_panels)
        nrows = int(np.ceil(n_panels / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.1 * nrows), sharey=True, squeeze=False)
        curve_styles = {
            'resnet_orig_curve': ('ResNet18 original', ':', 'tab:gray'),
            'resnet_split_curve': ('ResNet18 split_cdan', '--', 'tab:blue'),
            'cspmnet_source_curve': ('CSPMNet source', '-.', 'tab:orange'),
            'cspmnet_phy_cdan_curve': ('CSPMNet phy_cdan', '-', 'tab:red'),
        }
        for ax, ((ds, direction), panel) in zip(axes.flat, panels.items()):
            for cname, (lbl, ls, col) in curve_styles.items():
                if cname in panel:
                    ax.plot(panel[cname]['ass'], 100 * panel[cname]['coverage'], ls=ls, color=col, lw=1.7, label=lbl)
            for name, value in panel.items():
                if not name.endswith('_curve'):
                    ax.scatter(value[0], 100 * value[1], label=name, s=36, zorder=5)
            ax.axhline(90.0, color='grey', ls=':', alpha=0.6)
            ax.set_title(f'{ds} {direction}')
            ax.set_xlabel('ASS')
            ax.set_ylim(0, 101)
            ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=6.5)
        for r_ax in axes[:, 0]:
            r_ax.set_ylabel('Coverage (%)')
        fig.tight_layout()
        fig.savefig(out / 'cross_backbone_pareto_8_panels.png', dpi=160)
        plt.close(fig)

    rml_dirs = [d for d in ('low_to_high', 'high_to_low', 'low_to_low', 'high_to_high')
                if any(r['dataset'] == 'rml22' and r['direction'] == d for r in cond_across)]
    if rml_dirs:
        fig, axes = plt.subplots(1, len(rml_dirs), figsize=(4.6 * len(rml_dirs), 4.0), sharey=True, squeeze=False)
        plot_methods = [
            ('sfcp_independent', 'SFCP-ind', '--o'),
            ('phy_full_simplex_pbdr_marginal', 'PhyCal Simplex marginal', '-s'),
            ('phy_full_snr_adaptive', 'PhyCal SNR-Adaptive', '-D'),
            ('phy_full_simplex_pivotal', 'PhyCal Simplex pivotal', '-^'),
            ('target_lac', 'Target LAC (1024)', ':x'),
        ]
        for ax, direction in zip(axes[0], rml_dirs):
            for mname, label, style in plot_methods:
                sub = [
                    r for r in cond_across
                    if r['dataset'] == 'rml22' and r['direction'] == direction
                    and r['scorer'] == 'cspmnet_phy_cdan'
                    and r['method'] == mname and r['nominal'] == 0.9 and r['group'] == 'condition'
                    and (r['budget'] == 1024 if mname == 'target_lac' else r['budget'] == 0)
                ]
                sub.sort(key=lambda r: r['value'])
                if sub:
                    ax.plot([r['value'] for r in sub], [100 * r['coverage'] for r in sub], style, label=label)
            ax.axhline(90.0, color='grey', ls='--')
            ax.set_title(f'RML22 {direction} (CSPMNet phy_cdan)')
            ax.set_xlabel('SNR (dB)')
            ax.set_ylim(55, 102)
            ax.grid(alpha=0.25)
        axes[0, 0].set_ylabel('Conditional Coverage (%)')
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / 'cspmnet_snr_conditional_coverage.png', dpi=160)
        plt.close(fig)

    atomic_json(root / 'state.json', dict(
        status='complete',
        contexts=len(list(contexts(root, cfg))),
        scorers=list(CSPM_SCORERS),
        heads=list(CSPM_HEADS),
        unlabeled_working_points=sum(r['budget'] == 0 for r in rows),
        reference_working_points=sum(r['budget'] > 0 for r in rows),
        source_oof_audit_rows=len(audit_rows),
        primary_scorer=cfg['primary_scorer'],
        primary_marginal_method=cfg['primary_marginal_method'],
        primary_conditional_method=cfg['primary_conditional_method'],
        secondary_pivotal_method=cfg['secondary_pivotal_method'],
    ))
    log(f'Phase 4 CSPMNet PhyCal-CP evaluation complete: {out}')
