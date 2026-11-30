"""Post-seal evaluation for A-only quality-aware teacher adaptation."""
from pathlib import Path

import numpy as np
from scipy.special import softmax

from cpamc.confidence_adapters import contexts, load_npz, take
from cpamc.quality_adaptation import POSTERIORS as HEADS, HEADS as TRAINED_HEADS
from cpamc.noise_calibration import calibration_records
from cpamc.uda_factorial import source_labels
from cpamc.uda_shift_baselines import decode_threshold
from cpamc.uda_cdan_sfcp import parent_evidence
from cpamc.unlabeled_cdf import scores_from_logits, cdf_mass
from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.source_training import classifier_curves
from cpamc.frontier_evaluation import upper_envelope, equal_budget_gain
from cpamc.matched_topn import original_ranks
from cpamc.scores import conformal_quantile
from cpamc.utils import read_json, atomic_json, file_hash, log
from scripts.report_tables import aggregate, write_csv


def curve(probabilities, y):
    curves = classifier_curves(probabilities, y)
    return upper_envelope(curves['fixed_topk'], curves['probability_threshold'])


def verify_and_references(root, cfg):
    protocol = read_json(root/'protocol.json')
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha
    seal = read_json(root/'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    baseline = Path(cfg['baseline_root'])
    parent_refs = read_json(baseline/'references_sealed.json')['hashes']
    references = {}; contexts_checked = 0; batches_checked = 0; replay_count = 0; legacy_count = 0
    for dataset, seed, source, target, directory in contexts(root, cfg):
        old = baseline/f'seed_{seed}'/dataset/source/'cdan'/target
        assert file_hash(directory/'sealed.json') == seal['hashes'][str((directory/'sealed.json').relative_to(root))]
        local = read_json(directory/'sealed.json')
        for name, sha in local['hashes'].items():
            assert file_hash(directory/name) == sha
        for name, info in local['head_checkpoints'].items():
            assert file_hash(Path(info['path'])) == info['sha256']
            training = read_json(directory/'heads'/name/'training.json')
            assert training['status'] == 'complete' and training['epochs'] == cfg['head_epochs']
            assert training['selected_epoch'] > cfg['warmup_epochs']
            assert training['target_labels_used'] is False and training['target_U_T_inputs_used'] is False
            assert training['target_A_inputs_used'] == (name != 'split_source')
        for path, sha in local['dependencies'].items():
            assert file_hash(Path(path)) == sha
        a_ids = load_npz(Path(cfg['parent_root'])/dataset/'adaptation'/f'{target}.npz')['ids']
        from cpamc.array_utils import array_hash
        assert array_hash(a_ids) == local['A_ids_sha256']
        assert file_hash(Path(local['student_checkpoint'])) == local['student_sha256']
        legacy_count += local['baseline_working_points_bitwise_equal']
        ref = load_npz(old/'source_reference.npz')
        sy = source_labels(Path(cfg['prepared_root'])/dataset, ref['source_ids'])
        ss = scores_from_logits(ref['source_logits']); actual = ss[np.arange(len(sy)), sy]
        for batch in cfg['seeds']:
            p = directory/'predictions'/f'{batch}.npz'; f = load_npz(p)
            assigned = load_npz(Path(cfg['parent_root'])/dataset/'batches'/target/f'{batch}.npz', ('ids', 'u', 't'))
            for key in ('ids', 'u', 't'):
                np.testing.assert_array_equal(f[key], assigned[key])
            oldf = load_npz(old/'predictions'/f'{batch}.npz', ('logits',))
            np.testing.assert_array_equal(f['logits'], oldf['logits'])
            u, t = f['u'], f['t']; scores = scores_from_logits(f['logits'])
            qs = {'student':softmax(f['logits'][u].astype(float), axis=1),
                  **{h:f['posteriors'][i, u] for i,h in enumerate(HEADS)}}
            records = calibration_records(scores[u], qs, actual, f['sfcp_labels'][u], cfg['coverages'])
            assert records == read_json(p.with_suffix('.json'))['records']
            masks = np.unpackbits(f['packed_sets'], axis=2)[:, :, :scores.shape[1]].astype(bool)
            for rec, mask in zip(records, masks):
                np.testing.assert_array_equal(mask, scores[t] <= decode_threshold(rec)); replay_count += 1
            for suffix in ('npz', 'json'):
                rp = old/'references'/f'{batch}.{suffix}'
                expected = parent_refs[str(rp.relative_to(baseline))]
                assert file_hash(rp) == expected
                references[str(rp.resolve())] = expected
            batches_checked += 1
        contexts_checked += 1
    atomic_json(root/'validation.json', dict(contexts=contexts_checked, batches=batches_checked,
        prediction_and_threshold_replays=replay_count, legacy_working_points_bitwise_equal=legacy_count,
        original_roles_and_student_logits_unchanged=True, new_target_labels_used_for_fitting=False))
    atomic_json(root/'references_sealed.json', dict(hashes=references, reused_from_same_CDAN_and_U_T=True,
        baseline_reference_seal_sha256=file_hash(baseline/'references_sealed.json'),
        reused_after_all_new_predictions_sealed=True, T_labels_used=False))
    atomic_json(root/'state.json', dict(status='references_sealed', contexts=contexts_checked))
    log(f'Closed-set v6 verified {batches_checked} batches and {replay_count} sets; same-student references sealed')


def evaluate(root, cfg):
    verify_and_references(root, cfg)
    # Target labels are first accessed by this new experiment after global sealing.
    rows = []; conditional = []; mechanism = []; quality = []; panels = {}
    baseline = Path(cfg['baseline_root'])
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:
            yall = f['labels']; conditions = f['snrs']
        for ds, seed, source, target, directory in contexts(root, cfg):
            if ds != dataset:
                continue
            oldbase = baseline/f'seed_{seed}'/dataset/source
            old = oldbase/'cdan'/target
            original, _ = parent_evidence(Path(cfg['parent_root'])/f'seed_{seed}'/dataset/source/'original'/target)
            source_ref = load_npz(old/'source_reference.npz')
            ss = scores_from_logits(source_ref['source_logits']); sy = yall[source_ref['source_ids']]
            source_actual = ss[np.arange(len(sy)), sy]
            for batch in cfg['seeds']:
                p = directory/'predictions'/f'{batch}.npz'; f = load_npz(p)
                ids, u, t, z = f['ids'], f['u'], f['t'], f['logits']; classes = z.shape[1]
                oldpred = load_npz(old/'predictions'/f'{batch}.npz', ('teacher_logits',))
                student = softmax(z.astype(float), axis=1)
                qs = {h:f['posteriors'][i] for i,h in enumerate(HEADS)}
                y = yall[ids[t]]; uy = yall[ids[u]]; scores = scores_from_logits(z)
                student_curves = classifier_curves(student[t], y)
                curves = {'student':upper_envelope(student_curves['fixed_topk'], student_curves['probability_threshold']),
                          'old_teacher':curve(softmax(oldpred['teacher_logits'][t].astype(float), axis=1), y)}
                curves.update({h:curve(q[t], y) for h,q in qs.items()})
                own = curves['student']; sameinfo = upper_envelope(*curves.values())
                op = softmax(take(original, ids[t], 'logits').astype(float), axis=1)
                oc = curve(op, y); orank = original_ranks(op); srank = original_ranks(student[t])
                common = dict(training_seed=seed, dataset=dataset, direction=source+'_to_'+target, batch_seed=batch)
                for name, q in dict(student=student, **qs).items():
                    actual_p = np.maximum(q[t][np.arange(len(t)), y], 1e-300)
                    quality.append(dict(**common, classifier=name, accuracy=float((q[t].argmax(1)==y).mean()),
                        nll=float(-np.log(actual_p).mean()),
                        brier=float(np.square(q[t]-np.eye(classes)[y]).sum(1).mean())))
                masks = np.unpackbits(f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                records = read_json(p.with_suffix('.json'))['records']
                refs = load_npz(old/'references'/f'{batch}.npz')
                np.testing.assert_array_equal(refs['ids'], ids[t])
                masks = np.concatenate((masks, np.unpackbits(refs['packed_sets'], axis=2)[:, :, :classes].astype(bool)))
                records += read_json(old/'references'/f'{batch}.json')['records']
                us = scores[u]; actual = us[np.arange(len(u)), uy]
                grid = np.unique(np.r_[us.ravel(), source_actual])
                truth = cdf_mass(actual, np.ones(len(u)), grid, len(u))
                cdfs = {'source_lac':cdf_mass(source_actual, np.ones(len(source_actual)), grid, len(source_actual))}
                cdfs['sfcp_independent'] = cdf_mass(us[np.arange(len(u)), f['sfcp_labels'][u]], np.ones(len(u)), grid, len(u))
                uqs = {'student':student[u], **{h:q[u] for h,q in qs.items()}}
                for name, q in uqs.items():
                    cdfs[name+'_soft'] = cdf_mass(us, q, grid, len(u))
                    if name != 'student':
                        cdfs[name+'_hard'] = cdf_mass(us[np.arange(len(u)), q.argmax(1)], np.ones(len(u)), grid, len(u))
                for rec, mask in zip(records, masks):
                    m = calibration_metrics(mask, y, rec['nominal']); sizes = mask.sum(1)
                    class_cov = [float(mask[y==k, k].mean()) for k in np.unique(y)]
                    own_gain = equal_budget_gain(own, m['ass'], m['coverage'])['coverage_lift_pp']
                    probability_gain = equal_budget_gain(student_curves['probability_threshold'], m['ass'], m['coverage'])['coverage_lift_pp']
                    assert abs(probability_gain) < 1e-7, 'Threshold calibration changed its own scoring curve'
                    rows.append(dict(**common, method=rec['method'], nominal=rec['nominal'], budget=rec['budget'], **m,
                        worst_class_coverage=min(class_cov), full_set_rate=float((sizes==classes).mean()),
                        original_curve_gain_pp=equal_budget_gain(oc, m['ass'], m['coverage'])['coverage_lift_pp'],
                        same_information_curve_gain_pp=equal_budget_gain(sameinfo, m['ass'], m['coverage'])['coverage_lift_pp'],
                        student_envelope_gain_pp=own_gain, own_probability_curve_gain_pp=probability_gain,
                        matched_original_topn_gain_pp=100*(m['coverage']-float((orank[np.arange(len(y)), y]<sizes).mean())),
                        matched_student_topn_gain_pp=100*(m['coverage']-float((srank[np.arange(len(y)), y]<sizes).mean()))))
                    for kind, values in [('class', y), ('condition', conditions[ids[t]])]:
                        for value in np.unique(values):
                            selected = values == value
                            conditional.append(dict(**common, method=rec['method'], nominal=rec['nominal'], budget=rec['budget'],
                                group=kind, value=int(value), **calibration_metrics(mask[selected], y[selected], rec['nominal'])))
                    if rec['method'] in cdfs:
                        threshold = decode_threshold(rec); oracle = conformal_quantile(actual, 1-rec['nominal'])
                        fhat = cdfs[rec['method']]
                        mechanism.append(dict(**common, method=rec['method'], nominal=rec['nominal'],
                            cdf_ks=float(np.max(np.abs(fhat-truth))),
                            cdf_error_at_oracle=float(fhat[np.searchsorted(grid, oracle, side='right')-1]-np.mean(actual<=oracle)),
                            true_U_coverage_at_threshold=float(np.mean(actual<=threshold)),
                            threshold_bias=float(threshold-oracle) if np.isfinite(threshold) and np.isfinite(oracle) else None))
                    if seed == 42 and batch == 100 and rec['nominal'] == .9 and (rec['method'] in ('source_lac', 'sfcp_independent', 'split_cdan_cdf_soft', 'v5_quality_cdf_soft') or rec['method']=='target_lac' and rec['budget']==1024):
                        panels.setdefault((dataset, source+'_to_'+target), {})[rec['method']] = (m['ass'], m['coverage'])
                if seed == 42 and batch == 100:
                    panels[(dataset, source+'_to_'+target)]['student_curve'] = own
                    panels[(dataset, source+'_to_'+target)]['same_information_curve'] = sameinfo
            log(f'Closed-set v6 evaluated {dataset}, seed={seed}, {source}->{target}')
    out = root/'reports'; out.mkdir(exist_ok=True)
    write_csv(out/'per_batch.csv', rows); write_csv(out/'conditional.csv', conditional)
    write_csv(out/'mechanism_per_batch.csv', mechanism); write_csv(out/'classifier_per_batch.csv', quality)
    keys = ['training_seed', 'dataset', 'direction', 'method', 'nominal', 'budget']
    metrics = ['coverage', 'ass', 'signed_error_pp', 'absolute_error_pp', 'undercoverage_pp', 'empty_rate',
        'singleton_rate', 'worst_class_coverage', 'full_set_rate', 'original_curve_gain_pp',
        'same_information_curve_gain_pp', 'student_envelope_gain_pp', 'own_probability_curve_gain_pp',
        'matched_original_topn_gain_pp', 'matched_student_topn_gain_pp']
    per_seed = aggregate(rows, keys, metrics)
    summary = aggregate(per_seed, keys[1:], metrics)
    write_csv(out/'per_seed.csv', per_seed); write_csv(out/'across_seeds.csv', summary)
    mkeys = ['training_seed', 'dataset', 'direction', 'method', 'nominal']
    mm = ['cdf_ks', 'cdf_error_at_oracle', 'true_U_coverage_at_threshold']
    ms = aggregate(mechanism, mkeys, mm)
    write_csv(out/'mechanism_across_seeds.csv', aggregate(ms, mkeys[1:], mm))
    qkeys = ['training_seed', 'dataset', 'direction', 'classifier']
    qm = ['accuracy', 'nll', 'brier']
    write_csv(out/'classifier_across_seeds.csv', aggregate(aggregate(quality, qkeys, qm), qkeys[1:], qm))
    lookup = {(r['training_seed'], r['dataset'], r['direction'], r['batch_seed'], r['nominal'], r['method']):r
              for r in rows if r['budget']==0}
    pairs = []
    for key, r in lookup.items():
        if r['method'] != cfg['primary_method']:
            continue
        for comparator in ('split_source_soft', 'joint_cdan_soft', 'split_cdan_soft', 'v5_quality_cdf_soft', 'sfcp_independent'):
            before = lookup[(*key[:-1], comparator)]
            pairs.append(dict(training_seed=key[0], dataset=key[1], direction=key[2], batch_seed=key[3], nominal=key[4], comparator=comparator,
                coverage_delta_pp=100*(r['coverage']-before['coverage']), absolute_error_delta_pp=r['absolute_error_pp']-before['absolute_error_pp'],
                ass_delta=r['ass']-before['ass']))
    write_csv(out/'paired_primary.csv', pairs)
    lines = ['# 质量分支与目标A条件域适配：第二轮结果', '', '主方法固定为split_cdan_cdf_soft；表为先批次后训练种子平均。全部11类已知。',
        'MIGOU为距离/信道/SNR伴随变化。仅A参与教师适配，U用于校准，评价为既定原始T。', '',
        '|数据|方向|方法|coverage|逐批绝对偏差pp|ASS|最差类coverage|', '|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        if r['nominal']==.9 and (r['method'] in ('source_lac', 'sfcp_independent', 'split_source_soft', 'joint_cdan_soft', 'split_cdan_soft', 'split_cdan_cdf_soft', 'v5_quality_cdf_soft') or r['method']=='target_lac' and r['budget']==1024):
            lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["method"]}|{r["coverage"]*100:.2f}%|{r["absolute_error_pp"]:.2f}|{r["ass"]:.3f}|{r["worst_class_coverage"]*100:.2f}%|')
    lines += ['', '逐种子见per_seed.csv；完整80/90/95%、硬/软对照、逐类/条件与配对差值均保留。',
              '新校准方法保持CDAN评分排序；曲线增益与覆盖准确性分开评价。同信息包络包含四个新教师和v5主教师。',
              '结果是既有测试对象上的探索性机制研究；源验证选择限于warmup之后，未使用目标标签。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharey=True)
    for ax, ((dataset, direction), panel) in zip(axes.flat, panels.items()):
        for name, value in panel.items():
            if name.endswith('_curve'):
                ax.plot(value['ass'], value['coverage']*100, label=name, alpha=.7)
            else:
                ax.scatter(value[0], value[1]*100, label=name, s=35)
        ax.axhline(90, color='grey', ls='--'); ax.set_title(dataset+' '+direction)
        ax.set_xlabel('ASS'); ax.set_ylim(0, 101); ax.grid(alpha=.2)
    axes[0, 0].set_ylabel('Coverage (%)'); axes[1, 0].set_ylabel('Coverage (%)')
    axes[0, 0].legend(fontsize=6); fig.tight_layout(); fig.savefig(out/'coverage_ASS_8_panels.png', dpi=160); plt.close(fig)
    atomic_json(root/'state.json', dict(status='complete', contexts=len(list(contexts(root,cfg))),
        unlabeled_working_points=sum(r['budget']==0 for r in rows), reference_working_points=sum(r['budget']>0 for r in rows),
        trained_teacher_heads=len(list(contexts(root,cfg)))*len(TRAINED_HEADS), primary_method=cfg['primary_method']))
    log('Closed-set v6 complete; reports written to '+str(out))
