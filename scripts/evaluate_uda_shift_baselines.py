"""Audit and isolated post-seal evaluation of the predeclared v3 calibrators."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from cpamc.uda_shift_baselines import (METHODS, BASELINES, VARIANTS, contexts, calibrate,
                                     decode_threshold, _worker_init)
from cpamc.unlabeled_cdf import scores_from_logits, posterior, cdf_mass
from cpamc.scores import conformal_quantile
from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.source_training import classifier_curves
from cpamc.frontier_evaluation import upper_envelope, equal_budget_gain
from cpamc.matched_topn import original_ranks, sets_from_ranks, paired_metrics
from cpamc.utils import read_json, atomic_json, file_hash, log
from scripts.report_tables import aggregate, write_csv

DIRECTIONS=('low_to_low','low_to_high','high_to_low','high_to_high')
COLORS=dict(qtc='#1f77b4',ot_cdf_minmax='#d62728',ecp='#2ca02c',raw_soft='#ff7f0e',dr_raw='#9467bd')


def verify(root,cfg):
    assert read_json(root/'state.json')['status'] in ('all_predictions_sealed','audited','complete')
    for name,h in read_json(root/'protocol.json')['implementation'].items():assert file_hash(Path(name))==h
    for name,h in read_json(root/'predictions_sealed.json')['hashes'].items():
        p=root/name;assert file_hash(p)==h
        for item,sha in read_json(p)['hashes'].items():assert file_hash(p.parent/item)==sha
    parent=Path(cfg['parent_root'])
    assert file_hash(parent/'protocol.json')==read_json(root/'protocol.json')['parent_protocol_sha256']
    # All target-label references remain read-only parent artifacts.
    for name,h in read_json(parent/'references_sealed.json')['hashes'].items():assert file_hash(parent/name)==h


def audit(root,cfg):
    verify(root,cfg)
    parent=Path(cfg['parent_root']);checked=0;maxgradient=0.;not_converged=0
    for seed,dataset,source,target,variant,directory in contexts(root,cfg):
        old=parent/directory.relative_to(root)
        with np.load(parent/dataset/'roles'/f'{source}.npz') as f:cp=f['cp']
        for batch in cfg['seeds']:
            p=directory/'predictions'/f'{batch}.npz'
            with np.load(p) as f,np.load(old/'predictions'/p.name) as a:
                for key in ('ids','u','t','logits'):np.testing.assert_array_equal(f[key],a[key])
                np.testing.assert_array_equal(f['source_ids'],cp)
                masks=np.unpackbits(f['packed_sets'],axis=2)[:,:,:f['logits'].shape[1]].astype(bool)
                scores=scores_from_logits(f['logits'][f['t']])
                records=read_json(p.with_suffix('.json'))['records']
                for rec,mask in zip(records,masks):
                    if rec['method'] in METHODS:
                        np.testing.assert_array_equal(mask,scores<=decode_threshold(rec))
                assert np.isclose(f['ot_weights'].sum(),len(cp)) and (f['ot_weights']>0).all()
            info=read_json(p.with_suffix('.json'));diag=info['ot_diagnostics']
            not_converged+=not diag['converged'];maxgradient=max(maxgradient,diag['gradient_max'])
            assert diag['final_objective']<=diag['initial_objective']+1e-10
            assert info['parent_prediction_sha256']==file_hash(old/'predictions'/p.name)
            expected=read_json(root/'inputs_verified.json')['waveform_hashes'][f'{dataset}/{target}/{batch}']
            assert info['test_waveform_sha256']==expected
            checked+=1
    # Re-extract source labels after corrupting every hidden target-test label and
    # condition, then replay all 72 contexts on batch100. No files are modified.
    replay_tasks=[]
    with ProcessPoolExecutor(max_workers=cfg['threads'],initializer=_worker_init) as pool:
        for dataset in cfg['datasets']:
            with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:y,snr=f['labels'],f['snrs']
            corrupted=y.copy();changed_conditions=snr.astype(np.int16).copy()
            for domain in ('low','high'):
                with np.load(parent/dataset/'roles'/f'{domain}.npz') as f:tid=f['test']
                corrupted[tid]=(corrupted[tid]+1)%11;changed_conditions[tid]=-999
            for seed,ds,source,target,variant,directory in contexts(root,cfg):
                if ds!=dataset:continue
                old=parent/directory.relative_to(root)
                with np.load(old/'nuisance.npz') as f:sl=f['source_logits'];sid=f['source_ids'];sy=f['source_labels']
                np.testing.assert_array_equal(corrupted[sid],sy)
                with np.load(directory/'predictions/100.npz') as f:u_logits=f['logits'][f['u']]
                task=pool.submit(calibrate,sl,corrupted[sid],u_logits,cfg,cfg['ot']['seed']+100)
                replay_tasks.append((directory,task))
        for directory,task in replay_tasks:
            records,w,diag=task.result()
            old_info=read_json(directory/'predictions/100.json')
            assert records==[r for r in old_info['records'] if r['method'] in METHODS]
            with np.load(directory/'predictions/100.npz') as f:np.testing.assert_array_equal(w,f['ot_weights'])
            for k,v in diag.items():
                if k!='seconds':assert v==old_info['ot_diagnostics'][k],k
    atomic_json(root/'validation.json',dict(prediction_batches_checked=checked,hidden_metadata_context_replays=len(replay_tasks),
        replay_batch=100,all_three_training_seeds_and_model_versions=True,
        replay_uses_source_labels_extracted_from_corrupted_metadata=True,
        target_metadata_absent_from_calibrator_interface=True,thresholds_weights_and_sets_identical=True,
        original_waveforms_models_U_T_ids_unchanged=True,parent_files_mutated=False,
        ot_optimizer_unsuccessful=not_converged,max_ot_gradient=maxgradient))
    atomic_json(root/'state.json',dict(status='audited',completed_batches=checked))
    log(f'v3 audit passed: {checked} batches, {len(replay_tasks)} hidden-metadata replays; OT solver unsuccessful={not_converged}')


def evaluate(root,cfg):
    verify(root,cfg)
    assert (root/'validation.json').exists(),'Audit required before evaluation'
    parent=Path(cfg['parent_root']);out=root/'reports';out.mkdir(exist_ok=True)
    rows=[];conditional=[];mechanism=[];solver=[];panels={};cdfpanels={}
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:yall,snrall=f['labels'],f['snrs']
        for seed in cfg['training_seeds']:
            for direction in DIRECTIONS:
                source,target=direction.split('_to_')
                for batch in cfg['seeds']:
                    original_curve=None;ranking=None;panel={}
                    for variant in VARIANTS:
                        directory=root/f'seed_{seed}'/dataset/source/variant/target
                        old=parent/directory.relative_to(root);p=directory/'predictions'/f'{batch}.npz'
                        info=read_json(p.with_suffix('.json'))
                        with np.load(p) as f:
                            ids,u,t,z,weights=f['ids'],f['u'],f['t'],f['logits'],f['ot_weights']
                            c=z.shape[1];masks=np.unpackbits(f['packed_sets'],axis=2)[:,:,:c].astype(bool)
                        with np.load(old/'references'/p.name) as f:
                            np.testing.assert_array_equal(ids[t],f['ids'])
                            refs=np.unpackbits(f['packed_sets'],axis=2)[:,:,:c].astype(bool)
                        records=info['records']+read_json(old/'references'/f'{batch}.json')['records']
                        masks=np.concatenate((masks,refs))
                        scores=scores_from_logits(z);prob=posterior(z);y=yall[ids[t]];uy=yall[ids[u]]
                        curves=classifier_curves(prob[t],y);own=upper_envelope(curves['fixed_topk'],curves['probability_threshold'])
                        if variant=='original':original_curve=own;ranking=original_ranks(prob[t])
                        common=dict(training_seed=seed,dataset=dataset,direction=direction,variant=variant,batch_seed=batch,classes=c)
                        solver.append(dict(**common,**info['ot_diagnostics']))
                        with np.load(old/'nuisance.npz') as f:
                            ss=f['source_scores'][np.arange(len(f['source_labels'])),f['source_labels']]
                        true_scores=scores[u,uy]
                        grid=np.unique(np.r_[ss,scores[u].ravel()])
                        truecdf=cdf_mass(true_scores,np.ones(len(u)),grid,len(u))
                        otcdf=cdf_mass(ss,weights,grid,weights.sum())
                        sourcecdf=cdf_mass(ss,np.ones(len(ss)),grid,len(ss))
                        for rec,mask in zip(records,masks):
                            m=calibration_metrics(mask,y,rec['nominal']);sizes=mask.sum(1)
                            pair=paired_metrics(mask,sets_from_ranks(ranking,sizes),y)
                            own_gain=equal_budget_gain(curves['probability_threshold'],m['ass'],m['coverage'])['coverage_lift_pp']
                            rows.append(dict(**common,method=rec['method'],nominal=rec['nominal'],budget=rec['budget'],**m,
                                retained_fraction=m['ass']/c,full_set_rate=float((sizes==c).mean()),
                                original_curve_gain_pp=equal_budget_gain(original_curve,m['ass'],m['coverage'])['coverage_lift_pp'],
                                same_information_curve_gain_pp=equal_budget_gain(own,m['ass'],m['coverage'])['coverage_lift_pp'],
                                own_probability_curve_gain_pp=own_gain,
                                matched_topn_gain_pp=pair['coverage_delta_pp'],matched_topn_coverage=pair['coverage_topn']))
                            if rec['method'] in METHODS:assert abs(own_gain)<1e-7
                            for kind,values in [('class',y),('condition',snrall[ids[t]])]:
                                for value in np.unique(values):
                                    select=values==value
                                    conditional.append(dict(**common,method=rec['method'],nominal=rec['nominal'],budget=rec['budget'],
                                        group=kind,value=int(value),**calibration_metrics(mask[select],y[select],rec['nominal'])))
                            if rec['method'] in METHODS:
                                threshold=decode_threshold(rec);oracle=conformal_quantile(true_scores,1-rec['nominal'])
                                finite=np.isfinite(threshold) and np.isfinite(oracle)
                                qdiag=rec['diagnostics']
                                mechanism.append(dict(**common,method=rec['method'],nominal=rec['nominal'],
                                    threshold=rec['threshold'],threshold_kind=rec['threshold_kind'],
                                    oracle_threshold=float(oracle) if np.isfinite(oracle) else None,
                                    threshold_bias=float(threshold-oracle) if finite else None,
                                    absolute_threshold_bias=float(abs(threshold-oracle)) if finite else None,
                                    infinite_threshold=int(not np.isfinite(threshold)),
                                    true_U_cdf_at_threshold=float(np.mean(true_scores<=threshold)),
                                    ot_cdf_ks=float(np.max(np.abs(otcdf-truecdf))) if rec['method']=='ot_cdf_minmax' else None,
                                    source_cdf_ks=float(np.max(np.abs(sourcecdf-truecdf))),
                                    true_U_fraction_above_source_max=float(np.mean(true_scores>ss.max())),
                                    ecp_identity=int(qdiag.get('identity',False)) if rec['method']=='ecp' else None,
                                    qtc_beta=qdiag.get('beta'),**{k:v for k,v in qdiag.items() if k in ('scale','entropy_quantile','beta_target','beta_source')}))
                            if seed==42 and batch==100 and variant=='coral' and rec['nominal']==.9:
                                if rec['method'] in METHODS+('raw_soft','dr_raw') or rec['method']=='target_lac' and rec['budget']==1024:
                                    panel[rec['method']]=(m['ass'],m['coverage'])
                        if seed==42 and batch==100:
                            panel[variant+'_curve']=own
                            if variant=='coral':
                                panel['probability_curve']=curves['probability_threshold']
                                cdfpanels[dataset,direction]=dict(grid=grid,true=truecdf,ot=otcdf,source=sourcecdf,
                                                                oracle=conformal_quantile(true_scores,.1))
                    if seed==42 and batch==100:panels[dataset,direction]=panel
    metrics=('coverage','ass','signed_error_pp','absolute_error_pp','undercoverage_pp','empty_rate','singleton_rate',
             'retained_fraction','full_set_rate','original_curve_gain_pp','same_information_curve_gain_pp',
             'own_probability_curve_gain_pp','matched_topn_gain_pp','matched_topn_coverage')
    keys=('training_seed','dataset','direction','variant','method','budget','nominal','classes')
    per_seed=aggregate(rows,keys,metrics);across=aggregate(per_seed,keys[1:],metrics)
    for name,data in [('per_batch',rows),('per_seed_summary',per_seed),('across_seed_summary',across),
                      ('conditional',conditional),('mechanism_per_batch',mechanism),('solver_diagnostics',solver)]:
        write_csv(out/f'{name}.csv',data)
    # Paired comparisons use identical model, training seed, batch and nominal.
    lookup={(r['training_seed'],r['dataset'],r['direction'],r['variant'],r['batch_seed'],r['method'],r['budget'],r['nominal']):r for r in rows}
    pairs=[]
    for r in rows:
        if r['method'] not in METHODS:continue
        for ref,budget in [('raw_soft',0),('dr_raw',0),('source_lac',0),('target_lac',1024)]:
            v=lookup[r['training_seed'],r['dataset'],r['direction'],r['variant'],r['batch_seed'],ref,budget,r['nominal']]
            pairs.append({**{k:r[k] for k in ('training_seed','dataset','direction','variant','batch_seed','method','nominal')},
                'reference':ref,'coverage_change_pp':100*(r['coverage']-v['coverage']),'ass_change':r['ass']-v['ass'],
                'absolute_error_change_pp':r['absolute_error_pp']-v['absolute_error_pp'],
                'undercoverage_change_pp':r['undercoverage_pp']-v['undercoverage_pp']})
    pk=('training_seed','dataset','direction','variant','method','nominal','reference')
    pm=('coverage_change_pp','ass_change','absolute_error_change_pp','undercoverage_change_pp')
    ps=aggregate(pairs,pk,pm)
    for name,data in [('paired_per_batch',pairs),('paired_per_seed',ps),('paired_across_seeds',aggregate(ps,pk[1:],pm))]:write_csv(out/f'{name}.csv',data)
    figures(out,panels,cdfpanels)
    report(root,out,cfg,across,per_seed,mechanism,solver)
    atomic_json(out/'provenance.json',dict(protocol_sha256=file_hash(root/'protocol.json'),
        prediction_seal_sha256=file_hash(root/'predictions_sealed.json'),
        parent_references_seal_sha256=file_hash(parent/'references_sealed.json'),
        validation_sha256=file_hash(root/'validation.json'),model_batches=len(solver),evaluated_rows=len(rows),
        target_labels_opened_only_after_all_predictions_sealed=True))
    atomic_json(root/'state.json',dict(status='complete',model_batches=len(solver),evaluated_rows=len(rows)))
    log(f'v3 evaluation complete: {len(solver)} model batches, {len(rows)} working points')


def figures(out,panels,cdfpanels):
    fig,axes=plt.subplots(2,4,figsize=(23,11),layout='constrained')
    cf,caxes=plt.subplots(2,4,figsize=(23,10),layout='constrained')
    for i,dataset in enumerate(('rml22','migou_mod')):
        for j,direction in enumerate(DIRECTIONS):
            ax=axes[i,j];p=panels[dataset,direction]
            for variant,color,style in [('original','black','--'),('continued','gray',':'),('coral','#6666aa','-')]:
                curve=p[variant+'_curve'];ax.plot(curve['ass']/11*100,curve['coverage']*100,c=color,ls=style,label=variant+' envelope')
            for method in METHODS+('raw_soft','dr_raw'):
                a,v=p[method];ax.scatter(a/11*100,v*100,label=method,c=COLORS[method],s=35)
            a,v=p['target_lac'];ax.scatter(a/11*100,v*100,c='black',marker='x',label='target LAC1024')
            ax.axhline(90,c='gray',ls=':');ax.set(title=dataset+' / '+direction,xlabel='ASS / classes (%)',ylabel='Coverage (%)',xlim=(0,100),ylim=(0,102));ax.grid(alpha=.15)
            ca=caxes[i,j];cp=cdfpanels[dataset,direction]
            for k,color in [('source','gray'),('ot','#d62728'),('true','black')]:ca.plot(cp['grid'],cp[k],label=k+' score CDF',c=color)
            ca.axhline(.9,c='gray',ls=':');ca.axvline(cp['oracle'],c='black',ls=':')
            ca.set(title=dataset+' / '+direction,xlabel='Original score -log p',ylabel='CDF',xlim=(0,max(.1,cp['oracle']*1.5)),ylim=(0,1.02));ca.grid(alpha=.15)
    for f,aa,name in [(fig,axes,'coverage_ass_8_panels'),(cf,caxes,'ot_score_cdfs')]:
        handles,labels=aa[0,0].get_legend_handles_labels();f.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=8)
        f.suptitle('Training seed42 / batch100 / fixed original test frames')
        f.savefig(out/(name+'.png'),dpi=160);f.savefig(out/(name+'.pdf'));plt.close(f)


def report(root,out,cfg,across,per_seed,mechanism,solver):
    selected=[r for r in across if r['variant']=='coral' and r['nominal']==.9 and
              (r['method'] in METHODS+('raw_soft','dr_raw','source_lac') or r['method']=='target_lac' and r['budget']==1024)]
    lines=['无标签校准 v3：QTC / OT-CDF(min,max) / ECP，三训练种子','',
        '第一轮已完成，全部新方法均固定于目标标签评价之前。复用 v2 三训练种子、原模型/源继续训练/CORAL；原始帧、源参考和 A/U/T 不变。以下 CORAL 表为三个训练种子各十批均值再平均；批次有重复帧，不将其视作独立训练重复。',
        '', '|数据|方向|方法|coverage|偏离90%(pp)|逐批绝对误差(pp)|ASS|相对原曲线同ASS增益(pp)|',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for dataset in cfg['datasets']:
        for direction in DIRECTIONS:
            for method in ('source_lac','raw_soft','dr_raw')+METHODS+('target_lac',):
                r=next(v for v in selected if v['dataset']==dataset and v['direction']==direction and v['method']==method)
                lines.append(f'|{dataset}|{direction}|{method}|{r["coverage"]:.2%}|{r["signed_error_pp"]:+.2f}|{r["absolute_error_pp"]:.2f}|{r["ass"]:.3f}|{r["original_curve_gain_pp"]:+.2f}|')
    lines+=['','机制与实现边界：','',
        'QTC 使用论文 QTC-T/QTC-S 的最小值，置信度线性分位数与严格小于比较；最终用精确顺序统计量，极端水平显式处理 ±∞。ECP 使用默认预测熵分位数及 max(1,u)，仅作等价 log 阈值转换。',
        'OT 为论文 Eq7 的 AMC 实现：拟合坐标 1−p，最终阈值和预测保留原 −log p。使用源侧固定 Scott×0.1 带宽的反射 Gaussian KDE，按所有经验CDF断点作解析区间积分，L-BFGS-B固定500步上限；不是原论文 Adam/均匀积分网格的逐项复现。源权重和固定为n、测试点 +∞ 原子权重1，消除优化目标对整体缩放不敏感而测试原子敏感的自由度。无目标效果调参。',
        f'OT solver success={sum(d["converged"] for d in solver)}/{len(solver)}；未收敛结果保留，不根据coverage删除。最大最终梯度={max(d["gradient_max"] for d in solver):.3g}。目标函数降低与solver success不能解释为统计覆盖保证。',
        'OT min/max夹逼无须假定真实标签；宽夹逼和源分数支持不足仍可能使估计失效。固定评分上的这些方法只选择工作点，不能把扩大集合称为提高评分曲线。',
        '同ASS同时提供原模型包络、同信息当前模型包络及当前概率阈值曲线参照；原模型逐帧借用N的TopN消融另存CSV。目标标签LAC预算64/128/256/512/1024仅复用隔离封存参考。',
        'RML22使用原生低−6/−4/−2/0、高10/12/14/16/18 dB；MIGOU使用ota_6m/ota_1m，22/37 dB仅为发布平均值，属于距离/SNR伴随变化。所有评价使用原始T帧。',
        '目标U标签仅在预测全部封存后用于CDF/阈值诊断；T标签用于最终评价，不反馈方法、模型或阈值选择。当前测试已被历史探索，结果不称新盲测。',
        '', '逐训练种子结果（CORAL、名义90%）：','', '|种子|数据|方向|方法|coverage|ASS|绝对误差(pp)|', '|---:|---|---|---|---:|---:|---:|']
    for r in per_seed:
        if r['variant']=='coral' and r['nominal']==.9 and r['method'] in METHODS:
            lines.append(f'|{r["training_seed"]}|{r["dataset"]}|{r["direction"]}|{r["method"]}|{r["coverage"]:.2%}|{r["ass"]:.3f}|{r["absolute_error_pp"]:.2f}|')
    lines+=['','评价文件：per_batch / per_seed_summary / across_seed_summary / conditional；paired_*配对原软后验、DR、源LAC和目标LAC；mechanism_per_batch含真实U CDF和阈值偏差；solver_diagnostics保留全部数值状态。',
        '', '来源：[QTC](https://arxiv.org/html/2210.04166)、[OT](https://arxiv.org/html/2507.10425)、[ECP](https://arxiv.org/html/2406.01416)。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',default='artifacts/uda_calibration_v3')
    p.add_argument('--stage',choices=('audit','evaluate','all'),default='all');args=p.parse_args()
    root=Path(args.root);cfg=read_json(root/'protocol.json')['config']
    with threadpool_limits(limits=1):
        if args.stage in ('audit','all'):audit(root,cfg)
        if args.stage in ('evaluate','all'):evaluate(root,cfg)
