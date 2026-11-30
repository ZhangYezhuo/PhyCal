"""Independent audit, U-label references and post-seal evaluation for stage two."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from cpamc.cdan_sfcp import METHODS, prototype_labels, calibrate
from cpamc.uda_cdan_sfcp import contexts,load_npz,take,VARIANTS,parent_evidence
from cpamc.uda_shift_baselines import decode_threshold,threshold_record
from cpamc.unlabeled_cdf import scores_from_logits,posterior,cdf_mass
from cpamc.uda_initial import centroid_labels
from cpamc.scores import conformal_quantile
from cpamc.calibration_label_ablation import calibration_metrics,nested_label_subsets
from cpamc.source_training import classifier_curves
from cpamc.frontier_evaluation import upper_envelope,equal_budget_gain
from cpamc.matched_topn import original_ranks
from cpamc.array_utils import array_hash
from cpamc.utils import read_json,atomic_json,atomic_npz,file_hash,log
from scripts.report_tables import aggregate,write_csv

DIRECTIONS=('low_to_low','low_to_high','high_to_low','high_to_high')
MAIN=('sfcp_shared_features','sfcp_independent','independent_argmax','qtc','dr_raw','raw_soft')
COLORS=dict(sfcp_shared_features='#ff7f0e',sfcp_independent='#d62728',independent_argmax='#9467bd',
            qtc='#1f77b4',dr_raw='#2ca02c',raw_soft='#8c564b')


def verify(root,cfg):
    assert read_json(root/'state.json')['status'] in ('all_predictions_sealed','audited','references_sealed','complete')
    cached={}
    def check(path,expected):
        path=Path(path)
        if str(path) not in cached:cached[str(path)]=file_hash(path)
        assert cached[str(path)]==expected,str(path)
    for name,h in read_json(root/'protocol.json')['implementation'].items():check(name,h)
    parent=Path(cfg['parent_root'])
    check(parent/'protocol.json',read_json(root/'protocol.json')['parent_protocol_sha256'])
    for name,h in read_json(parent/'assignments_sealed.json')['hashes'].items():check(parent/name,h)
    for name,h in read_json(root/'predictions_sealed.json')['hashes'].items():
        p=root/name;check(p,h)
        seal=read_json(p)
        for name,sha in seal['hashes'].items():check(p.parent/name,sha)
        for prefix in ('student','teacher'):check(seal['checkpoints'][prefix],seal['checkpoints'][prefix+'_sha256'])
        bank=p.parent.parent.parent/'pseudo'/p.parent.name/'bank.npz'
        check(bank,seal['pseudobank_sha256'])
    return check


def audit(root,cfg):
    check=verify(root,cfg);parent=Path(cfg['parent_root'])
    checked=0;baseline=0;replays=0;pseudo_replays=0;teacher_initials={}
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:y=f['labels'];snr=f['snrs']
        corrupted=y.copy();changed_snr=snr.astype(np.int16).copy()
        for domain in ('low','high'):
            role=load_npz(parent/dataset/'roles'/f'{domain}.npz')
            corrupted[role['test']]=(corrupted[role['test']]+1)%11;changed_snr[role['test']]=-999
        for seed in cfg['training_seeds']:
            for source in ('low','high'):
                base=root/f'seed_{seed}'/dataset/source
                role=load_npz(parent/dataset/'roles'/f'{source}.npz')
                expected={k:array_hash(role[k]) for k in ('train','validation','cp')}
                tm=read_json(base/'teacher/training.json')
                assert tm['role_hashes']==expected and tm['source_only'] is True
                assert tm['target_labels_used'] is False and tm['target_U_T_inputs_used'] is False
                assert tm['training_seed']==seed+cfg['teacher_seed_offset']
                assert tm['initialization']=='independent_random_from_scratch'
                check(base/'teacher/best.pt',tm['best_sha256'])
                em=read_json(base/'teacher/evidence.json')
                check(base/'teacher/evidence.npz',em['evidence_sha256'])
                assert em['inference_model_state_unchanged']
                teacher_initials[seed,dataset,source]=tm['initial_state_sha256']
                te=load_npz(base/'teacher/evidence.npz',('ids','logits','embedding'))
                for target in ('low','high'):
                    a=load_npz(parent/dataset/'adaptation'/f'{target}.npz')['ids']
                    original,om=parent_evidence(parent/f'seed_{seed}'/dataset/source/'original'/target)
                    bank=load_npz(base/'pseudo'/target/'bank.npz')
                    bankmeta=read_json((base/'pseudo'/target/'bank.npz').with_suffix('.json'))
                    assert bankmeta['generated_before_new_cdan_training'] and bankmeta['A_only_centroid_fit']
                    assert bankmeta['centroid_ids_sha256']==array_hash(a)
                    shared=centroid_labels(take(original,a,'embedding'),posterior(take(original,a,'logits')),original['embedding'])
                    independent,_=prototype_labels(take(te,a,'embedding'),take(original,a,'logits'),take(te,bank['ids'],'embedding'))
                    np.testing.assert_array_equal(bank['sfcp_shared_features'],shared)
                    np.testing.assert_array_equal(bank['sfcp_independent'],independent)
                    np.testing.assert_array_equal(bank['independent_argmax'],take(te,bank['ids'],'logits').argmax(1))
                    pseudo_replays+=1
                    cm=read_json(base/'cdan'/target/'training.json')
                    assert cm['role_hashes']==dict(**expected,A=array_hash(a))
                    assert cm['target_U_T_inputs_used'] is False and cm['target_labels_used'] is False
                    assert cm['selection']=='lowest_source_validation_NLL_only' and cm['epochs']==cfg['adapt_epochs']
                    check(base/'cdan'/target/'best.pt',cm['best_sha256'])
                    ce=read_json(base/'cdan'/target/'evidence.json')
                    assert ce['inference_model_state_unchanged'];check(base/'cdan'/target/'evidence.npz',ce['evidence_sha256'])
                    for variant in VARIANTS:
                        directory=base/variant/target;seal=read_json(directory/'sealed.json')
                        baseline+=seal['parent_baseline_working_points_exact']
                        for batch in cfg['seeds']:
                            p=directory/'predictions'/f'{batch}.npz';f=load_npz(p)
                            assigned=load_npz(parent/dataset/'batches'/target/f'{batch}.npz',('ids','u','t'))
                            for key in ('ids','u','t'):np.testing.assert_array_equal(f[key],assigned[key])
                            z=f['logits'];c=z.shape[1];masks=np.unpackbits(f['packed_sets'],axis=2)[:,:,:c].astype(bool)
                            records=read_json(p.with_suffix('.json'))['records'];scores=scores_from_logits(z[f['t']])
                            for r,mask in zip(records,masks):np.testing.assert_array_equal(mask,scores<=decode_threshold(r))
                            checked+=1
                        # Replay all contexts, with source labels extracted after
                        # modifying hidden target metadata. Never retrain on U/T.
                        f=load_npz(directory/'predictions/100.npz')
                        old=parent/f'seed_{seed}'/dataset/source/variant/target
                        data=load_npz(directory/'source_reference.npz') if variant=='cdan' else load_npz(old/'nuisance.npz',('source_ids','source_logits','source_weights'))
                        np.testing.assert_array_equal(data['source_ids'],role['cp'])
                        np.testing.assert_array_equal(corrupted[data['source_ids']],y[data['source_ids']])
                        pseudo={m:f['pseudo_U_'+m] for m in ('sfcp_shared_features','sfcp_independent','independent_argmax')}
                        rec,_=calibrate(data['source_ids'],data['source_logits'],corrupted[data['source_ids']],
                            data['source_weights'],f['logits'][f['u']],pseudo,cfg['coverages'])
                        assert rec==read_json(directory/'predictions/100.json')['records']
                        replays+=1
                del te
        for source in ('low','high'):assert len({teacher_initials[s,dataset,source] for s in cfg['training_seeds']})==3
    atomic_json(root/'validation.json',dict(model_batches=checked,hidden_metadata_context_replays=replays,
        frozen_pseudobank_replays=pseudo_replays,baseline_working_points_bitwise_equal=baseline,
        teachers=12,cdan_models=24,all_source_only_selection_and_role_hashes_verified=True,
        target_labels_and_SNR_absent_from_fit_interfaces=True,
        replay_scope='Frozen calibration and pseudo-label replay; no target labels passed, no retraining in replay',
        old_files_mutated=False,all_model_and_inference_hashes_verified=True))
    atomic_json(root/'state.json',dict(status='audited',model_batches=checked))
    log(f'v4 audit passed: {checked} batches, {replays} hidden-metadata and {pseudo_replays} pseudobank replays')


def references(root,cfg):
    verify(root,cfg);assert (root/'validation.json').exists()
    sealed={}
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:all_labels=f['labels']
        for seed,ds,source,target,variant,directory in contexts(root,cfg):
            if ds!=dataset:continue
            for batch in cfg['seeds']:
                f=load_npz(directory/'predictions'/f'{batch}.npz',('ids','u','t','logits'))
                ids,u,t,z=f['ids'],f['u'],f['t'],f['logits'];uy=all_labels[ids[u]]
                scores=scores_from_logits(z);records=[];masks=[];selected={}
                for budget,sub in nested_label_subsets(ids[u],cfg['label_budgets'],cfg['seed']+batch).items():
                    selected[f'labeled_ids_{budget}']=ids[u][sub]
                    for nominal in cfg['coverages']:
                        q=conformal_quantile(scores[u][sub,uy[sub]],1-nominal)
                        records.append(dict(method='target_lac',nominal=nominal,budget=budget,**threshold_record(q)))
                        masks.append(scores[t]<=q)
                p=directory/'references'/f'{batch}.npz'
                atomic_npz(p,ids=ids[t],packed_sets=np.packbits(np.stack(masks),axis=2),**selected)
                atomic_json(p.with_suffix('.json'),dict(records=records,T_labels_used=False))
                for path in (p,p.with_suffix('.json')):sealed[str(path.relative_to(root))]=file_hash(path)
    atomic_json(root/'references_sealed.json',dict(hashes=sealed,T_labels_used=False))
    atomic_json(root/'state.json',dict(status='references_sealed',model_batches=960))
    log('v4 isolated U-label references sealed before T evaluation')


def evaluate(root,cfg):
    verify(root,cfg)
    for name,h in read_json(root/'references_sealed.json')['hashes'].items():assert file_hash(root/name)==h
    out=root/'reports';out.mkdir(exist_ok=True);rows=[];conditional=[];mechanism=[];quality=[];panels={};cdfpanels={}
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:yall,snrall=f['labels'],f['snrs']
        for seed in cfg['training_seeds']:
            for direction in DIRECTIONS:
                source,target=direction.split('_to_')
                for batch in cfg['seeds']:
                    original_curve=None;original_rank=None;panel={}
                    for variant in VARIANTS:
                        directory=root/f'seed_{seed}'/dataset/source/variant/target
                        f=load_npz(directory/'predictions'/f'{batch}.npz')
                        ids,u,t,z=f['ids'],f['u'],f['t'],f['logits'];c=z.shape[1]
                        info=read_json(directory/'predictions'/f'{batch}.json')
                        refs=load_npz(directory/'references'/f'{batch}.npz')
                        np.testing.assert_array_equal(refs['ids'],ids[t])
                        masks=np.concatenate((np.unpackbits(f['packed_sets'],axis=2)[:,:,:c],
                                              np.unpackbits(refs['packed_sets'],axis=2)[:,:,:c])).astype(bool)
                        records=info['records']+read_json(directory/'references'/f'{batch}.json')['records']
                        p=posterior(z);tp=posterior(f['teacher_logits']);ensemble=.5*(p+tp)
                        y=yall[ids[t]];uy=yall[ids[u]];scores=scores_from_logits(z);true_scores=scores[u,uy]
                        curves=classifier_curves(p[t],y);own=upper_envelope(curves['fixed_topk'],curves['probability_threshold'])
                        tc=classifier_curves(tp[t],y);ec=classifier_curves(ensemble[t],y)
                        teacher_curve=upper_envelope(tc['fixed_topk'],tc['probability_threshold'])
                        ensemble_curve=upper_envelope(ec['fixed_topk'],ec['probability_threshold'])
                        sameinfo=upper_envelope(own,teacher_curve,ensemble_curve)
                        if variant=='original':original_curve=own;original_rank=original_ranks(p[t])
                        teacher_rank=original_ranks(tp[t]);ensemble_rank=original_ranks(ensemble[t]);index=np.arange(len(y))
                        common=dict(training_seed=seed,dataset=dataset,direction=direction,variant=variant,batch_seed=batch,classes=c)
                        for name,prob,curve in [('student',p[t],own),('independent_teacher',tp[t],teacher_curve),('equal_ensemble',ensemble[t],ensemble_curve)]:
                            quality.append(dict(**common,classifier=name,accuracy=float((prob.argmax(1)==y).mean()),
                                nll=float(-np.log(np.maximum(prob[index,y],1e-300)).mean()),
                                brier=float(np.square(prob-np.eye(c)[y]).sum(1).mean()),
                                normalized_envelope_auc=float(np.trapezoid(curve['coverage'],curve['ass']/c))))
                        cf=load_npz(directory/'cdfs'/f'{batch}.npz');grid=cf['grid']
                        truth=cdf_mass(true_scores,np.ones(len(u)),grid,len(u))
                        cdfmap={m:cf['cdfs'][i] for i,m in enumerate(cf['methods'].tolist())}
                        for rec,mask in zip(records,masks):
                            m=calibration_metrics(mask,y,rec['nominal']);sizes=mask.sum(1)
                            own_gain=equal_budget_gain(curves['probability_threshold'],m['ass'],m['coverage'])['coverage_lift_pp']
                            a=float((original_rank[index,y]<sizes).mean())
                            b=float((teacher_rank[index,y]<sizes).mean())
                            e=float((ensemble_rank[index,y]<sizes).mean())
                            rows.append(dict(**common,method=rec['method'],nominal=rec['nominal'],budget=rec['budget'],**m,
                                retained_fraction=m['ass']/c,full_set_rate=float((sizes==c).mean()),
                                original_curve_gain_pp=equal_budget_gain(original_curve,m['ass'],m['coverage'])['coverage_lift_pp'],
                                same_information_curve_gain_pp=equal_budget_gain(sameinfo,m['ass'],m['coverage'])['coverage_lift_pp'],
                                student_curve_gain_pp=equal_budget_gain(own,m['ass'],m['coverage'])['coverage_lift_pp'],
                                own_probability_curve_gain_pp=own_gain,
                                matched_topn_coverage=a,matched_topn_gain_pp=100*(m['coverage']-a),
                                teacher_topn_gain_pp=100*(m['coverage']-b),ensemble_topn_gain_pp=100*(m['coverage']-e)))
                            if rec['method'] in METHODS:assert abs(own_gain)<1e-7,'Fixed scoring changed its own curve'
                            for kind,values in [('class',y),('condition',snrall[ids[t]])]:
                                for value in np.unique(values):
                                    select=values==value
                                    conditional.append(dict(**common,method=rec['method'],nominal=rec['nominal'],budget=rec['budget'],
                                        group=kind,value=int(value),**calibration_metrics(mask[select],y[select],rec['nominal'])))
                            if rec['method'] in METHODS:
                                threshold=decode_threshold(rec);oracle=conformal_quantile(true_scores,1-rec['nominal'])
                                fhat=cdfmap.get(rec['method']);pseudo=f.get('pseudo_U_'+rec['method'])
                                if pseudo is not None:
                                    ps=scores[u,pseudo];wrong=pseudo!=uy
                                    pseudo_stats=dict(pseudo_accuracy=float((pseudo==uy).mean()),pseudo_error_count=int(wrong.sum()),
                                        absolute_score_difference=float(np.mean(np.abs(ps-true_scores))),
                                        wrong_pseudo_score_minus_true=float(np.mean(ps[wrong]-true_scores[wrong])) if wrong.any() else 0.)
                                else:pseudo_stats={}
                                mechanism.append(dict(**common,method=rec['method'],nominal=rec['nominal'],
                                    threshold=rec['threshold'],threshold_kind=rec['threshold_kind'],oracle_threshold=float(oracle),
                                    threshold_bias=float(threshold-oracle) if np.isfinite(threshold) else None,
                                    absolute_threshold_bias=float(abs(threshold-oracle)) if np.isfinite(threshold) else None,
                                    true_U_cdf_at_threshold=float(np.mean(true_scores<=threshold)),
                                    cdf_ks=float(np.max(np.abs(fhat-truth))) if fhat is not None else None,
                                    cdf_error_at_oracle=float(fhat[np.searchsorted(grid,oracle,side='right')-1]-np.mean(true_scores<=oracle)) if fhat is not None else None,
                                    **pseudo_stats))
                            if seed==42 and batch==100 and variant=='cdan' and rec['nominal']==.9:
                                if rec['method'] in MAIN or rec['method']=='target_lac' and rec['budget']==1024:
                                    panel[rec['method']]=(m['ass'],m['coverage'])
                        if seed==42 and batch==100:
                            panel[variant+'_curve']=own
                            if variant=='cdan':
                                panel['same_information']=sameinfo;panel['teacher']=teacher_curve;panel['ensemble']=ensemble_curve
                                cdfpanels[dataset,direction]=dict(grid=grid,true=truth,methods=cdfmap,oracle=conformal_quantile(true_scores,.1))
                    if seed==42 and batch==100:panels[dataset,direction]=panel
    metrics=('coverage','ass','signed_error_pp','absolute_error_pp','undercoverage_pp','empty_rate','singleton_rate','retained_fraction',
             'full_set_rate','original_curve_gain_pp','same_information_curve_gain_pp','student_curve_gain_pp',
             'own_probability_curve_gain_pp','matched_topn_coverage','matched_topn_gain_pp','teacher_topn_gain_pp','ensemble_topn_gain_pp')
    keys=('training_seed','dataset','direction','variant','method','budget','nominal','classes')
    per_seed=aggregate(rows,keys,metrics);across=aggregate(per_seed,keys[1:],metrics)
    qs=aggregate(quality,('training_seed','dataset','direction','variant','classifier'),('accuracy','nll','brier','normalized_envelope_auc'))
    qa=aggregate(qs,('dataset','direction','variant','classifier'),('accuracy','nll','brier','normalized_envelope_auc'))
    for name,data in [('per_batch',rows),('per_seed_summary',per_seed),('across_seed_summary',across),('conditional',conditional),
                      ('mechanism_per_batch',mechanism),('classifier_per_batch',quality),('classifier_per_seed',qs),('classifier_across_seeds',qa)]:
        write_csv(out/f'{name}.csv',data)
    lookup={(r['training_seed'],r['dataset'],r['direction'],r['variant'],r['batch_seed'],r['method'],r['budget'],r['nominal']):r for r in rows}
    pairs=[]
    for r in rows:
        if r['method'] not in ('sfcp_independent','independent_argmax'):continue
        for reference,budget in [('sfcp_shared_features',0),('raw_soft',0),('qtc',0),('dr_raw',0),('target_lac',1024)]:
            v=lookup[r['training_seed'],r['dataset'],r['direction'],r['variant'],r['batch_seed'],reference,budget,r['nominal']]
            pairs.append({**{k:r[k] for k in ('training_seed','dataset','direction','variant','batch_seed','method','nominal')},
                'reference':reference,'coverage_change_pp':100*(r['coverage']-v['coverage']),'ass_change':r['ass']-v['ass'],
                'absolute_error_change_pp':r['absolute_error_pp']-v['absolute_error_pp'],
                'undercoverage_change_pp':r['undercoverage_pp']-v['undercoverage_pp']})
    pk=('training_seed','dataset','direction','variant','method','nominal','reference');pm=('coverage_change_pp','ass_change','absolute_error_change_pp','undercoverage_change_pp')
    ps=aggregate(pairs,pk,pm)
    for name,data in [('paired_per_batch',pairs),('paired_per_seed',ps),('paired_across_seeds',aggregate(ps,pk[1:],pm))]:write_csv(out/f'{name}.csv',data)
    figures(out,panels,cdfpanels)
    report(out,cfg,across,per_seed,qa,mechanism)
    atomic_json(out/'provenance.json',dict(evaluation_script_sha256=file_hash(Path(__file__)),protocol_sha256=file_hash(root/'protocol.json'),
        prediction_seal_sha256=file_hash(root/'predictions_sealed.json'),reference_seal_sha256=file_hash(root/'references_sealed.json'),
        validation_sha256=file_hash(root/'validation.json'),model_batches=960,working_points=len(rows),
        target_labels_used_only_post_prediction_seal=True))
    atomic_json(root/'state.json',dict(status='complete',model_batches=960,working_points=len(rows)))
    log(f'v4 evaluation complete: {len(rows)} working points')


def figures(out,panels,cdfpanels):
    fig,axes=plt.subplots(2,4,figsize=(23,11),layout='constrained')
    cf,caxes=plt.subplots(2,4,figsize=(23,10),layout='constrained')
    for i,dataset in enumerate(('rml22','migou_mod')):
        for j,direction in enumerate(DIRECTIONS):
            ax=axes[i,j];p=panels[dataset,direction]
            for name,color,style in [('original_curve','black','--'),('coral_curve','gray',':'),('cdan_curve','#7777aa','-'),('same_information','#111111','-.')]:
                curve=p[name];ax.plot(curve['ass']/11*100,curve['coverage']*100,c=color,ls=style,label=name)
            for method in MAIN:
                a,v=p[method];ax.scatter(a/11*100,v*100,c=COLORS[method],label=method,s=30)
            a,v=p['target_lac'];ax.scatter(a/11*100,v*100,c='black',marker='x',label='target LAC1024')
            ax.axhline(90,c='gray',ls=':');ax.set(title=dataset+' / '+direction,xlabel='ASS / classes (%)',ylabel='Coverage (%)',xlim=(0,100),ylim=(0,102));ax.grid(alpha=.15)
            ca=caxes[i,j];c=cdfpanels[dataset,direction]
            for method in ('sfcp_shared_features','sfcp_independent','independent_argmax','raw_soft','dr_raw'):
                ca.plot(c['grid'],c['methods'][method],c=COLORS[method],label=method)
            ca.plot(c['grid'],c['true'],c='black',ls='--',label='true U score CDF (evaluation only)')
            ca.axhline(.9,c='gray',ls=':');ca.axvline(c['oracle'],c='black',ls=':')
            ca.set(title=dataset+' / '+direction,xlabel='Current student score -log p',ylabel='CDF',xlim=(0,max(.1,c['oracle']*1.5)),ylim=(0,1.02));ca.grid(alpha=.15)
    for f,aa,name,ncol in [(fig,axes,'coverage_ass_8_panels',4),(cf,caxes,'pseudo_score_cdfs',3)]:
        h,l=aa[0,0].get_legend_handles_labels();f.legend(h,l,loc='outside lower center',ncol=ncol,fontsize=8)
        f.suptitle('CDAN / training seed42 / batch100 / original target frames')
        f.savefig(out/(name+'.png'),dpi=160);f.savefig(out/(name+'.pdf'));plt.close(f)


def report(out,cfg,across,per_seed,quality,mechanism):
    lines=['CDAN与独立IQ编码器的SFCP-AMC：第二阶段实际结果','',
        '12个独立源监督编码器、24个CDAN适配模型；三训练种子、两数据集四方向，原模型/源继续训练/CORAL/CDAN四版本、960组模型×批次。以下均为CDAN、名义90%，三个训练种子各十批均值再平均。所有原始帧、A/U/T和预处理保持不变。',
        '', '|数据|方向|方法|coverage|ASS|逐批绝对偏差(pp)|原模型同ASS增益(pp)|同信息曲线增益(pp)|', '|---|---|---|---:|---:|---:|---:|---:|']
    for dataset in cfg['datasets']:
        for direction in DIRECTIONS:
            for method in MAIN+('target_lac',):
                r=next(v for v in across if v['dataset']==dataset and v['direction']==direction and v['variant']=='cdan'
                       and v['method']==method and v['nominal']==.9 and (method!='target_lac' or v['budget']==1024))
                lines.append(f'|{dataset}|{direction}|{method}|{r["coverage"]:.2%}|{r["ass"]:.3f}|{r["absolute_error_pp"]:.2f}|{r["original_curve_gain_pp"]:+.2f}|{r["same_information_curve_gain_pp"]:+.2f}|')
    lines+=['','CDAN分类器及同信息参照：','', '|数据|方向|分类器|accuracy|NLL|独立包络归一化AUC|', '|---|---|---|---:|---:|---:|']
    for r in quality:
        if r['variant']=='cdan':lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["classifier"]}|{r["accuracy"]:.2%}|{r["nll"]:.4f}|{r["normalized_envelope_auc"]:.4f}|')
    lines+=['','解释边界与产物：','',
        '八个方法均使用当前学生的−log p分数。伪标签只决定U评分CDF及阈值，所有无标签工作点保持在学生自己的概率阈值曲线上；不能将阈值移动称作提高整条曲线。',
        '同信息曲线为当前学生、独立编码器分类头、二者等权平均概率的独立TopK/阈值曲线事后包络；原模型曲线另列。目标T标签只用于描述这些曲线，不用于选择部署策略。',
        '独立编码器使用相同源标签预算，从独立初始化训练；不保证它比原模型更强，也不等于与学生条件独立的噪声模型。SFCP-AMC为明确的IQ迁移实现，不是原论文Swin-B特征和SFDA配置的逐项复现。',
        'CDAN使用原始条件外积、detach概率、特征梯度反转，不含CDAN-E；固定3轮和损失权重，只按源validation NLL选checkpoint。目标适配只使用A；U/T不参与网络更新。',
        '全部预测封存后才构建有标签U参考，再封存参考后评价T；目标标签没有反馈给模型、伪标签器、超参数或部署阈值。',
        'MIGOU的6米/1米及发布平均22/37dB为距离和接收条件伴随变化，未分离SNR和信道；十批可能重复帧，跨种子SD与批次SD分开，不把历史探索后的测试称新盲测。',
        'per_batch/per_seed_summary/across_seed_summary保留全部版本与名义80/90/95；conditional保留逐类与原生条件；paired_*比较共享/独立伪标签、QTC、DR和标签参考。',
        'mechanism_per_batch保留U伪标签准确率、真实/伪评分CDF KS、oracle分位数附近误差、阈值偏差及错误伪标签分数差；classifier_*保留学生、独立编码器、双模型平均概率的分类与曲线指标。',
        '借用N同时参照原模型、独立编码器及双模型平均概率。此消融借用每帧集合大小，与不借用N的独立曲线比较相互补充。',
        '', '逐训练种子主方法（CDAN、名义90%）：','', '|种子|数据|方向|方法|coverage|ASS|逐批绝对偏差(pp)|', '|---:|---|---|---|---:|---:|---:|']
    for r in per_seed:
        if r['variant']=='cdan' and r['method'] in ('sfcp_shared_features','sfcp_independent','independent_argmax') and r['nominal']==.9:
            lines.append(f'|{r["training_seed"]}|{r["dataset"]}|{r["direction"]}|{r["method"]}|{r["coverage"]:.2%}|{r["ass"]:.3f}|{r["absolute_error_pp"]:.2f}|')
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',default='artifacts/uda_calibration_v4')
    p.add_argument('--stage',choices=('audit','references','evaluate','all'),default='all');args=p.parse_args()
    root=Path(args.root);cfg=read_json(root/'protocol.json')['config']
    # Evaluation implementation is sealed before opening any target labels.
    marker=root/'evaluation_protocol.json';record=dict(script_sha256=file_hash(Path(__file__)),prediction_seal_sha256=file_hash(root/'predictions_sealed.json'))
    if marker.exists():assert read_json(marker)==record,'Evaluation implementation changed; preserve previous reports and use a new evaluation script/root'
    else:atomic_json(marker,record)
    with threadpool_limits(limits=1):
        if args.stage in ('audit','all'):audit(root,cfg)
        if args.stage in ('references','all'):references(root,cfg)
        if args.stage in ('evaluate','all'):evaluate(root,cfg)
