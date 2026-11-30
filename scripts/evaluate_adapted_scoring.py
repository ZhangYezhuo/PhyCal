"""Post-seal references and evaluation for adapted AMC scoring functions."""
from pathlib import Path

import numpy as np
from scipy.special import softmax

from cpamc.adapted_scoring import SCORERS, calibrate, contexts, load_npz
from cpamc.uda_factorial import source_labels
from cpamc.uda_shift_baselines import decode_threshold, threshold_record
from cpamc.uda_cdan_sfcp import parent_evidence, take
from cpamc.unlabeled_cdf import scores_from_logits, cdf_mass
from cpamc.calibration_label_ablation import calibration_metrics, nested_label_subsets
from cpamc.source_training import classifier_curves
from cpamc.frontier_evaluation import upper_envelope, equal_budget_gain
from cpamc.matched_topn import original_ranks
from cpamc.scores import conformal_quantile
from cpamc.utils import read_json, atomic_json, atomic_npz, file_hash, log
from scripts.report_tables import aggregate, write_csv


def reference_records(logits, ids, u, t, uy, budgets, coverages, seed):
    """Target U labels only; final T labels are not an argument."""
    subsets = nested_label_subsets(ids[u], budgets, seed)
    records = []; masks = []
    for j, scorer in enumerate(SCORERS):
        scores = scores_from_logits(logits[j]); actual = scores[u, uy]
        for budget, sub in subsets.items():
            for nominal in coverages:
                threshold = conformal_quantile(actual[sub], 1-nominal)
                records.append(dict(scorer=scorer, method='target_lac', nominal=nominal,
                                    budget=budget, **threshold_record(threshold)))
                masks.append(scores[t] <= threshold)
    return records, np.stack(masks)


def verify_and_references(root, cfg):
    protocol = read_json(root/'protocol.json'); seal = read_json(root/'predictions_sealed.json')
    assert seal['identity'] == protocol['identity']
    for path, sha in protocol['implementation'].items():
        assert file_hash(Path(path)) == sha
    count = 0; legacy = 0
    for dataset, seed, source, target, directory in contexts(root, cfg):
        assert file_hash(directory/'sealed.json') == seal['hashes'][str((directory/'sealed.json').relative_to(root))]
        local = read_json(directory/'sealed.json')
        for path, sha in local['hashes'].items():
            assert file_hash(directory/path) == sha
        assert file_hash(Path(local['parent_context'])) == local['parent_context_sha256']
        for info in local['parent_checkpoints'].values():
            assert file_hash(Path(info['path'])) == info['sha256']
        source_ref = load_npz(directory/'source_reference.npz')
        sy = source_labels(Path(cfg['prepared_root'])/dataset, source_ref['ids'])
        legacy += local['legacy_working_points_bitwise_equal']
        for batch in cfg['seeds']:
            path = directory/'predictions'/f'{batch}.npz'; f = load_npz(path)
            assigned = load_npz(Path(cfg['baseline_root'])/dataset/'batches'/target/f'{batch}.npz', ('ids', 'u', 't'))
            for key in ('ids', 'u', 't'):
                np.testing.assert_array_equal(f[key], assigned[key])
            u, t = f['u'], f['t']; replay = []; masks = []
            for j, scorer in enumerate(SCORERS):
                rr = calibrate(source_ref['logits'][j], sy, f['logits'][j,u], f['sfcp_labels'][u],
                    f['independent_logits'][u], f['logits'][0,u], cfg['coverages'])
                replay.extend(dict(scorer=scorer, **r) for r in rr)
                scores = scores_from_logits(f['logits'][j,t])
                masks.extend(scores <= decode_threshold(r) for r in rr)
            assert replay == read_json(path.with_suffix('.json'))['records']
            stored = np.unpackbits(f['packed_sets'], axis=2)[:, :, :f['logits'].shape[-1]].astype(bool)
            np.testing.assert_array_equal(np.stack(masks), stored); count += len(masks)
    atomic_json(root/'validation.json', dict(prediction_and_threshold_replays=count,
        legacy_working_points_bitwise_equal=legacy, original_roles_preserved=True,
        target_labels_used_for_fitting=False, additional_training=False))
    if (root/'references_sealed.json').exists():
        for name, sha in read_json(root/'references_sealed.json')['hashes'].items():
            assert file_hash(root/name) == sha
        return
    # No target labels are read until the entire unlabeled experiment has been sealed and verified.
    parent = Path(cfg['baseline_root']); old_refs = read_json(parent/'references_sealed.json')['hashes']
    hashes = {}; checked = 0
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:
            labels = f['labels']
        for ds, seed, source, target, directory in contexts(root, cfg):
            if ds != dataset:
                continue
            old = parent/f'seed_{seed}'/dataset/source/'cdan'/target
            for batch in cfg['seeds']:
                f = load_npz(directory/'predictions'/f'{batch}.npz')
                ids, u, t = f['ids'], f['u'], f['t']
                records, masks = reference_records(f['logits'], ids, u, t, labels[ids[u]],
                    cfg['label_budgets'], cfg['coverages'], cfg['seed']+batch)
                oldpath = old/'references'/f'{batch}.npz'
                for p in (oldpath, oldpath.with_suffix('.json')):
                    assert file_hash(p) == old_refs[str(p.relative_to(parent))]
                oldf = load_npz(oldpath); oldrecords = read_json(oldpath.with_suffix('.json'))['records']
                np.testing.assert_array_equal(oldf['ids'], ids[t])
                oldm = np.unpackbits(oldf['packed_sets'], axis=2)[:, :, :f['logits'].shape[-1]].astype(bool)
                for rec, mask in zip(records, masks):
                    if rec['scorer'] == 'student':
                        j = next(j for j,r in enumerate(oldrecords) if r['nominal']==rec['nominal'] and r['budget']==rec['budget'])
                        np.testing.assert_array_equal(mask, oldm[j]); checked += 1
                dest = directory/'references'/f'{batch}.npz'
                atomic_npz(dest, ids=ids[t], packed_sets=np.packbits(masks, axis=2))
                atomic_json(dest.with_suffix('.json'), dict(records=records, T_labels_used=False))
                for p in (dest, dest.with_suffix('.json')):
                    hashes[str(p.relative_to(root))] = file_hash(p)
    atomic_json(root/'references_sealed.json', dict(hashes=hashes, reused_student_working_points_bitwise_equal=checked,
        labels_used_only_after_global_prediction_seal=True, T_labels_used=False))
    atomic_json(root/'state.json', dict(status='references_sealed', reference_files=len(hashes)))
    log(f'Closed-set v7: {count} unlabeled replays; {checked} old student references exactly equal')


def evaluate(root, cfg):
    verify_and_references(root, cfg)
    rows = []; conditional = []; mechanism = []; classifiers = []; panels = {}
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:
            labels, conditions = f['labels'], f['snrs']
        for ds, seed, source, target, directory in contexts(root, cfg):
            if ds != dataset:
                continue
            original, _ = parent_evidence(Path(cfg['parent_root'])/f'seed_{seed}'/dataset/source/'original'/target)
            source_ref = load_npz(directory/'source_reference.npz'); sy = labels[source_ref['ids']]
            for batch in cfg['seeds']:
                path = directory/'predictions'/f'{batch}.npz'; f = load_npz(path)
                ids, u, t = f['ids'], f['u'], f['t']; y, uy = labels[ids[t]], labels[ids[u]]
                classes = f['logits'].shape[-1]; p = softmax(f['logits'].astype(float), axis=2)
                independent = softmax(f['independent_logits'].astype(float), axis=1)
                original_p = softmax(take(original, ids[t], 'logits').astype(float), axis=1)
                oc = classifier_curves(original_p, y); original_curve = upper_envelope(oc['fixed_topk'], oc['probability_threshold'])
                cs = [classifier_curves(prob[t], y) for prob in p]
                envelopes = [upper_envelope(c['fixed_topk'], c['probability_threshold']) for c in cs]
                tc = classifier_curves(independent[t], y)
                sameinfo = upper_envelope(*envelopes, tc['fixed_topk'], tc['probability_threshold'])
                ranks = [original_ranks(prob[t]) for prob in p]; orank = original_ranks(original_p)
                common = dict(training_seed=seed, dataset=dataset, direction=source+'_to_'+target, batch_seed=batch)
                for j, scorer in enumerate(SCORERS):
                    classifiers.append(dict(**common, scorer=scorer, accuracy=float((p[j,t].argmax(1)==y).mean()),
                        nll=float(scores_from_logits(f['logits'][j,t])[np.arange(len(t)), y].mean()),
                        brier=float(np.square(p[j,t]-np.eye(classes)[y]).sum(1).mean())))
                recs = read_json(path.with_suffix('.json'))['records']
                masks = np.unpackbits(f['packed_sets'], axis=2)[:, :, :classes].astype(bool)
                refs = load_npz(directory/'references'/f'{batch}.npz')
                np.testing.assert_array_equal(refs['ids'], ids[t])
                recs += read_json(directory/'references'/f'{batch}.json')['records']
                masks = np.concatenate((masks, np.unpackbits(refs['packed_sets'], axis=2)[:, :, :classes].astype(bool)))
                diagnostics = {}
                for j, scorer in enumerate(SCORERS):
                    us = scores_from_logits(f['logits'][j,u]); actual = us[np.arange(len(u)), uy]
                    ss = scores_from_logits(source_ref['logits'][j]); sa = ss[np.arange(len(sy)), sy]
                    grid = np.unique(np.r_[us.ravel(), sa])
                    truth = cdf_mass(actual, np.ones(len(u)), grid, len(u))
                    cdfs = dict(source_lac=cdf_mass(sa, np.ones(len(sa)), grid, len(sa)),
                        sfcp_independent=cdf_mass(us[np.arange(len(u)), f['sfcp_labels'][u]], np.ones(len(u)), grid, len(u)),
                        self_hard=cdf_mass(us.min(1), np.ones(len(u)), grid, len(u)))
                    for name, prob in [('independent_soft', independent[u]), ('cdan_soft', p[0,u]), ('self_soft', p[j,u])]:
                        cdfs[name] = cdf_mass(us, prob, grid, len(u))
                    diagnostics[scorer] = (actual, grid, truth, cdfs)
                for rec, mask in zip(recs, masks):
                    scorer = rec['scorer']; j = SCORERS.index(scorer)
                    m = calibration_metrics(mask, y, rec['nominal']); sizes = mask.sum(1)
                    probability_gain = equal_budget_gain(cs[j]['probability_threshold'], m['ass'], m['coverage'])['coverage_lift_pp']
                    assert abs(probability_gain) < 1e-7, 'Calibration moved off its fixed probability-threshold curve'
                    row = dict(**common, scorer=scorer, method=rec['method'], nominal=rec['nominal'], budget=rec['budget'], **m,
                        worst_class_coverage=min(float(mask[y==k, k].mean()) for k in np.unique(y)),
                        full_set_rate=float((sizes==classes).mean()),
                        original_curve_gain_pp=equal_budget_gain(original_curve, m['ass'], m['coverage'])['coverage_lift_pp'],
                        student_curve_gain_pp=equal_budget_gain(envelopes[0], m['ass'], m['coverage'])['coverage_lift_pp'],
                        same_information_curve_gain_pp=equal_budget_gain(sameinfo, m['ass'], m['coverage'])['coverage_lift_pp'],
                        own_probability_curve_gain_pp=probability_gain,
                        matched_original_topn_gain_pp=100*(m['coverage']-float((orank[np.arange(len(y)), y]<sizes).mean())),
                        matched_student_topn_gain_pp=100*(m['coverage']-float((ranks[0][np.arange(len(y)), y]<sizes).mean())),
                        matched_own_topn_gain_pp=100*(m['coverage']-float((ranks[j][np.arange(len(y)), y]<sizes).mean())))
                    rows.append(row)
                    for kind, values in [('class', y), ('condition', conditions[ids[t]])]:
                        for value in np.unique(values):
                            sel = values == value
                            conditional.append(dict(**common, scorer=scorer, method=rec['method'], nominal=rec['nominal'],
                                budget=rec['budget'], group=kind, value=int(value), **calibration_metrics(mask[sel], y[sel], rec['nominal'])))
                    if rec['method'] != 'target_lac':
                        actual, grid, truth, cdfs = diagnostics[scorer]; est = cdfs[rec['method']]
                        oracle = conformal_quantile(actual, 1-rec['nominal'])
                        mechanism.append(dict(**common, scorer=scorer, method=rec['method'], nominal=rec['nominal'],
                            cdf_ks=float(np.max(np.abs(est-truth))),
                            cdf_error_at_oracle=float(est[np.searchsorted(grid, oracle, side='right')-1]-np.mean(actual<=oracle)),
                            true_U_coverage_at_threshold=float(np.mean(actual<=decode_threshold(rec)))))
                    if seed == 42 and batch == 100 and rec['nominal'] == .9:
                        key = (dataset, source+'_to_'+target); panel = panels.setdefault(key, {})
                        if (scorer in ('student', cfg['primary_scorer']) and rec['method']==cfg['primary_method'] or
                            scorer==cfg['primary_scorer'] and rec['method']=='target_lac' and rec['budget']==1024):
                            panel[scorer+'/'+rec['method']] = (m['ass'], m['coverage'])
                if seed == 42 and batch == 100:
                    panel = panels[(dataset, source+'_to_'+target)]
                    panel['student_curve'] = envelopes[0]; panel['adapted_curve'] = envelopes[SCORERS.index(cfg['primary_scorer'])]
                    panel['same_information_curve'] = sameinfo
            log(f'Closed-set v7 evaluated: {dataset}, seed={seed}, {source}->{target}')
    out = root/'reports'; out.mkdir(exist_ok=True)
    write_csv(out/'per_batch.csv', rows); write_csv(out/'conditional.csv', conditional)
    write_csv(out/'mechanism_per_batch.csv', mechanism); write_csv(out/'classifier_per_batch.csv', classifiers)
    keys = ['training_seed', 'dataset', 'direction', 'scorer', 'method', 'nominal', 'budget']
    metrics = ['coverage', 'ass', 'signed_error_pp', 'absolute_error_pp', 'undercoverage_pp', 'empty_rate',
        'singleton_rate', 'worst_class_coverage', 'full_set_rate', 'original_curve_gain_pp', 'student_curve_gain_pp',
        'same_information_curve_gain_pp', 'own_probability_curve_gain_pp', 'matched_original_topn_gain_pp',
        'matched_student_topn_gain_pp', 'matched_own_topn_gain_pp']
    per_seed = aggregate(rows, keys, metrics); summary = aggregate(per_seed, keys[1:], metrics)
    write_csv(out/'per_seed.csv', per_seed); write_csv(out/'across_seeds.csv', summary)
    mk = ['training_seed', 'dataset', 'direction', 'scorer', 'method', 'nominal']
    mm = ['cdf_ks', 'cdf_error_at_oracle', 'true_U_coverage_at_threshold']
    write_csv(out/'mechanism_across_seeds.csv', aggregate(aggregate(mechanism, mk, mm), mk[1:], mm))
    ck = ['training_seed', 'dataset', 'direction', 'scorer']; cm = ['accuracy', 'nll', 'brier']
    write_csv(out/'classifier_across_seeds.csv', aggregate(aggregate(classifiers, ck, cm), ck[1:], cm))
    lookup = {(r['training_seed'],r['dataset'],r['direction'],r['batch_seed'],r['scorer'],r['method'],r['nominal'],r['budget']):r for r in rows}
    pairs = []
    for r in rows:
        if (r['scorer'],r['method'],r['budget']) != (cfg['primary_scorer'],cfg['primary_method'],0):
            continue
        for scorer, method, budget in [('student',cfg['primary_method'],0), (cfg['primary_scorer'],'target_lac',1024),
                                       (cfg['primary_scorer'],'source_lac',0), ('split_source',cfg['primary_method'],0)]:
            before = lookup[(r['training_seed'],r['dataset'],r['direction'],r['batch_seed'],scorer,method,r['nominal'],budget)]
            pairs.append(dict(training_seed=r['training_seed'],dataset=r['dataset'],direction=r['direction'],batch_seed=r['batch_seed'],
                nominal=r['nominal'],comparator=scorer+'/'+method+'/'+str(budget),coverage_delta_pp=100*(r['coverage']-before['coverage']),
                absolute_error_delta_pp=r['absolute_error_pp']-before['absolute_error_pp'],ass_delta=r['ass']-before['ass']))
    write_csv(out/'paired_primary.csv', pairs)
    lines = ['# 适配器作为AMC评分器：第三轮结果', '',
        '主方法固定split_cdan / sfcp_independent。未新增训练，所有新评分用同一目标A中心作用于源Cp与目标输入。',
        '仅全局预测封存后计算参考与目标评价；表为先批次后种子平均。MIGOU为距离/信道/SNR伴随变化。', '',
        '|数据|方向|评分器|校准器|coverage|逐批绝对偏差pp|ASS|同ASS对旧CDAN增益pp|',
        '|---|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        if r['nominal']==.9 and (r['method']==cfg['primary_method'] or r['scorer']==cfg['primary_scorer'] and
            (r['budget']==0 or r['method']=='target_lac' and r['budget']==1024)):
            lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["scorer"]}|{r["method"]}|{100*r["coverage"]:.2f}%|'
                         f'{r["absolute_error_pp"]:.2f}|{r["ass"]:.3f}|{r["student_curve_gain_pp"]:.2f}|')
    lines += ['', '保留所有80/90/95%、逐seed/条件、同评分64–1024标签参考、同信息包络及借用N对照。',
        '独立伪标签是冻结的另一生成过程，不假定统计独立。本轮是已有测试对象上的探索性机制研究。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,4,figsize=(17,8),sharey=True)
    for ax, ((dataset,direction), panel) in zip(axes.flat,panels.items()):
        for name,value in panel.items():
            if name.endswith('_curve'):
                ax.plot(value['ass'],value['coverage']*100,label=name,alpha=.7)
            else:
                ax.scatter(value[0],100*value[1],label=name,s=35)
        ax.axhline(90,color='grey',ls='--');ax.set_title(dataset+' '+direction);ax.set_xlabel('ASS');ax.set_ylim(0,101);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=6);axes[0,0].set_ylabel('Coverage (%)');axes[1,0].set_ylabel('Coverage (%)')
    fig.tight_layout();fig.savefig(out/'coverage_ASS_8_panels.png',dpi=160);plt.close(fig)
    atomic_json(root/'state.json',dict(status='complete',contexts=len(list(contexts(root,cfg))),scorers=len(SCORERS),
        unlabeled_working_points=sum(r['budget']==0 for r in rows),reference_working_points=sum(r['budget']>0 for r in rows),
        additional_training=False,primary_scorer=cfg['primary_scorer'],primary_method=cfg['primary_method']))
    log('Closed-set v7 complete: '+str(out))
