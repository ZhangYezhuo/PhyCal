"""Isolated U-label references and post-seal T evaluation for the v2 factorial."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

from cpamc.utils import read_json,atomic_json,atomic_npz,file_hash
from cpamc.unlabeled_cdf import scores_from_logits,posterior,cdf_mass
from cpamc.uda_factorial import METHODS,VARIANTS
from cpamc.calibration_label_ablation import calibration_metrics,nested_label_subsets
from cpamc.scores import conformal_quantile
from cpamc.source_training import classifier_curves
from cpamc.frontier_evaluation import upper_envelope,equal_budget_gain
from cpamc.matched_topn import original_ranks,sets_from_ranks,paired_metrics
from scripts.report_tables import aggregate,write_csv

DIRECTIONS=('low_to_low','low_to_high','high_to_low','high_to_high')
COLORS=dict(raw_soft='#ff7f0e',pseudocal_soft='#d62728',dr_raw='#9467bd',dr_pseudocal='#2ca02c')
DISPLAY=dict(raw_soft='Raw posterior',pseudocal_soft='PseudoCal',dr_raw='DR',dr_pseudocal='PseudoCal + DR')


def contexts(root,cfg):
    for seed in cfg['training_seeds']:
        for dataset in cfg['datasets']:
            for source in ('low','high'):
                for target in ('low','high'):
                    for variant in VARIANTS:
                        yield seed,dataset,source,target,variant,root/f'seed_{seed}'/dataset/source/variant/target


def verify_predictions(root,cfg):
    assert read_json(root/'state.json')['status'] in ('all_predictions_sealed','complete')
    assert read_json(root/'phase1_gate.json')['passed']
    for name,sha in read_json(root/'assignments_sealed.json')['hashes'].items():assert file_hash(root/name)==sha
    for seed,dataset,source,target,variant,directory in contexts(root,cfg):
        sealed=read_json(directory/'sealed.json')
        assert sealed['target_labels_used'] is False
        for name,sha in sealed['hashes'].items():assert file_hash(directory/name)==sha
        e=read_json(directory/'evidence.json')
        assert file_hash(Path(e['path']))==e['sha256']
        assert file_hash(Path(e['checkpoint']))==e['checkpoint_sha256']


def references(root,cfg):
    """Only U label indices are requested here; evaluation is a separate phase."""
    sealed={}
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:all_labels=f['labels']
        for seed,ds,source,target,variant,directory in contexts(root,cfg):
            if ds!=dataset:continue
            for batch_seed in cfg['seeds']:
                with np.load(directory/'predictions'/f'{batch_seed}.npz') as f:ids,u,t,z=f['ids'],f['u'],f['t'],f['logits']
                y=all_labels[ids[u]];scores=scores_from_logits(z);records=[];masks=[];selected={}
                for budget,subset in nested_label_subsets(ids[u],cfg['label_budgets'],cfg['seed']+batch_seed).items():
                    selected[f'labeled_ids_{budget}']=ids[u][subset]
                    for nominal in cfg['coverages']:
                        threshold=conformal_quantile(scores[u][subset,y[subset]],1-nominal)
                        records.append(dict(method='target_lac',budget=budget,nominal=nominal,threshold=threshold))
                        masks.append(scores[t]<=threshold)
                path=directory/'references'/f'{batch_seed}.npz'
                atomic_npz(path,ids=ids[t],packed_sets=np.packbits(np.stack(masks),axis=2),**selected)
                atomic_json(path.with_suffix('.json'),dict(records=records,T_labels_used=False))
                for p in (path,path.with_suffix('.json')):sealed[str(p.relative_to(root))]=file_hash(p)
    atomic_json(root/'references_sealed.json',dict(hashes=sealed,T_labels_used=False))


def evaluation(root,cfg):
    out=root/'reports';out.mkdir(exist_ok=True)
    for name,sha in read_json(root/'references_sealed.json')['hashes'].items():assert file_hash(root/name)==sha
    rows=[];conditional=[];mechanism=[];quality=[];nuisances=[];panels={};cdf_panels={}
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:yall,sall=f['labels'],f['snrs']
        classes=len(read_json(root/dataset/'roles_parent.json')['classes'])
        for seed in cfg['training_seeds']:
            for direction in DIRECTIONS:
                source,target=direction.split('_to_')
                for batch_seed in cfg['seeds']:
                    original_curve=None;ranking=None;panel={}
                    for variant in VARIANTS:
                        directory=root/f'seed_{seed}'/dataset/source/variant/target
                        path=directory/'predictions'/f'{batch_seed}.npz'
                        with np.load(path) as f:
                            ids,u,t,z=f['ids'],f['u'],f['t'],f['logits']
                            masks=np.unpackbits(f['packed_sets'],axis=2)[:,:,:classes].astype(bool)
                            qraw,qpseudo=f['posterior_U_raw'],f['posterior_U_pseudocal']
                        info=read_json(path.with_suffix('.json'));records=info['records']
                        with np.load(directory/'references'/f'{batch_seed}.npz') as f:
                            np.testing.assert_array_equal(ids[t],f['ids'])
                            refs=np.unpackbits(f['packed_sets'],axis=2)[:,:,:classes].astype(bool)
                        records+=read_json((directory/'references'/f'{batch_seed}.json'))['records'];masks=np.concatenate((masks,refs))
                        scores=scores_from_logits(z);p=posterior(z);y,uy,snr=yall[ids[t]],yall[ids[u]],sall[ids[t]]
                        curve=classifier_curves(p[t],y);own_hull=upper_envelope(curve['fixed_topk'],curve['probability_threshold'])
                        if variant=='original':original_curve=own_hull;ranking=original_ranks(p[t])
                        nuisance=read_json(directory/'nuisance.json');temperature=nuisance['pseudocal']['temperature']
                        common=dict(training_seed=seed,dataset=dataset,direction=direction,variant=variant,batch_seed=batch_seed,classes=classes)
                        if batch_seed==cfg['seeds'][0]:
                            with np.load(directory/'nuisance.npz') as nf:source_weights=nf['source_weights']
                            nuisances.append(dict(training_seed=seed,dataset=dataset,direction=direction,variant=variant,
                                temperature=temperature,available=nuisance['pseudocal']['available'],boundary_hit=nuisance['pseudocal'].get('boundary_hit'),
                                mixed_pairs=nuisance['mixed_pairs'],source_effective_size=nuisance['source_effective_size'],
                                clipped_source_weight_fraction=nuisance['clipped_source_weight_fraction'],domain_iterations=nuisance['domain_iterations'],
                                source_weight_mean=float(source_weights.mean()),source_weight_min=float(source_weights.min()),source_weight_max=float(source_weights.max())))
                        for qm,qt in [('raw',p[t]),('pseudocal',posterior(z[t],temperature) if temperature else None)]:
                            if qt is None:continue
                            quality.append(dict(**common,posterior=qm,nll=float(-np.log(np.maximum(qt[np.arange(len(y)),y],1e-300)).mean()),
                                brier=float(np.square(qt-np.eye(classes)[y]).sum(1).mean()),top1=float((qt.argmax(1)==y).mean())))
                        with np.load(directory/'cdfs'/f'{batch_seed}.npz') as f:
                            grid,methods,raw,projected,base,residual=(f[k] for k in ('grid','methods','raw','projected','base','residual'))
                        true_scores=scores[u,uy]
                        true_cdf=cdf_mass(true_scores,np.ones(len(u)),grid,len(u))
                        for mi,method in enumerate(methods.tolist()):
                            fhat=projected[mi];diag=info['cdf_diagnostics'][method]
                            for nominal in cfg['coverages']:
                                rec=next(r for r in records if r['method']==method and r['nominal']==nominal)
                                oracle=conformal_quantile(true_scores,1-nominal)
                                mechanism.append(dict(**common,method=method,nominal=nominal,
                                    cdf_ks=float(np.max(np.abs(fhat-true_cdf))),raw_cdf_ks=float(np.max(np.abs(raw[mi]-true_cdf))),
                                    threshold_bias=rec['threshold']-oracle,absolute_threshold_bias=abs(rec['threshold']-oracle),
                                    correction_alignment=float(np.mean(residual[mi]*(true_cdf-base[mi]))),
                                    **diag,source_effective_size=nuisance['source_effective_size']))
                        for rec,mask in zip(records,masks):
                            m=calibration_metrics(mask,y,rec['nominal']);sizes=mask.sum(1)
                            pair=paired_metrics(mask,sets_from_ranks(ranking,sizes),y)
                            gain=equal_budget_gain(original_curve,m['ass'],m['coverage'])
                            own=equal_budget_gain(curve['probability_threshold'],m['ass'],m['coverage'])
                            rows.append(dict(**common,method=rec['method'],nominal=rec['nominal'],budget=rec['budget'],**m,
                                retained_fraction=m['ass']/classes,full_set_rate=float((sizes==classes).mean()),
                                original_curve_gain_pp=gain['coverage_lift_pp'],own_probability_curve_gain_pp=own['coverage_lift_pp'],
                                matched_topn_coverage=pair['coverage_topn'],matched_topn_gain_pp=pair['coverage_delta_pp']))
                            if rec['method'] in METHODS:assert abs(own['coverage_lift_pp'])<1e-7,'Fixed-score calibrator moved off its own score curve'
                            for kind,values in [('class',y),('condition',snr)]:
                                for value in np.unique(values):
                                    selected=values==value
                                    conditional.append(dict(**common,method=rec['method'],nominal=rec['nominal'],budget=rec['budget'],
                                        group=kind,value=int(value),**calibration_metrics(mask[selected],y[selected],rec['nominal'])))
                            if seed==42 and batch_seed==100 and variant=='coral' and rec['nominal']==.9:
                                if rec['method'] in METHODS or rec['method']=='target_lac' and rec['budget']==1024:
                                    panel[rec['method']]=(m['ass'],m['coverage'])
                        if seed==42 and batch_seed==100:
                            panel[variant+'_curve']=own_hull
                            if variant=='coral':
                                panel['coral_probability']=curve['probability_threshold']
                                if direction in ('low_to_high','high_to_low'):
                                    cdf_panels[dataset,direction]=dict(grid=grid,methods=methods,raw=raw,projected=projected,true=true_cdf,
                                        oracle=conformal_quantile(true_scores,.1))
                    if seed==42 and batch_seed==100:panels[dataset,direction]=panel
    metrics=('coverage','ass','signed_error_pp','absolute_error_pp','undercoverage_pp','empty_rate','singleton_rate',
             'retained_fraction','full_set_rate','original_curve_gain_pp','own_probability_curve_gain_pp','matched_topn_coverage','matched_topn_gain_pp')
    keys=('training_seed','dataset','direction','variant','method','budget','nominal','classes')
    per_seed=aggregate(rows,keys,metrics)
    across=aggregate(per_seed,keys[1:],metrics)
    for r in across:
        matching=[v for v in per_seed if all(v[k]==r[k] for k in keys[1:])]
        r['training_seed_count']=len(matching)
        for metric in metrics:r[metric+'_mean_batch_sd']=float(np.mean([v[metric+'_sd'] for v in matching]))
    mk=('training_seed','dataset','direction','variant','method','nominal')
    mm=('cdf_ks','raw_cdf_ks','threshold_bias','absolute_threshold_bias','correction_alignment',
        'projection_max_absolute_change','isotonic_max_absolute_change','raw_out_of_range_fraction','raw_monotonicity_violations','source_effective_size')
    ms=aggregate(mechanism,mk,mm);ma=aggregate(ms,mk[1:],mm)
    quality_seed=aggregate(quality,('training_seed','dataset','direction','variant','posterior'),('nll','brier','top1'))
    quality_across=aggregate(quality_seed,('dataset','direction','variant','posterior'),('nll','brier','top1'))
    for name,data in [('per_batch',rows),('per_seed_summary',per_seed),('across_seed_summary',across),('conditional',conditional),
        ('mechanism_per_batch',mechanism),('mechanism_per_seed',ms),('mechanism_across_seeds',ma),('posterior_per_batch',quality),
        ('posterior_per_seed',quality_seed),('posterior_across_seeds',quality_across),('nuisance_diagnostics',nuisances)]:write_csv(out/f'{name}.csv',data)
    lookup={(r['training_seed'],r['dataset'],r['direction'],r['variant'],r['batch_seed'],r['method'],r['nominal'],r['budget']):r for r in rows}
    pairs=[]
    for r in rows:
        if r['method'] not in METHODS:continue
        comparisons=[('raw_soft',0),('target_lac',1024)]
        if r['method']=='dr_pseudocal':comparisons.append(('pseudocal_soft',0))
        for method,budget in comparisons:
            key=(r['training_seed'],r['dataset'],r['direction'],r['variant'],r['batch_seed'],method,r['nominal'],budget)
            reference=lookup.get(key)
            if reference is None:continue
            pairs.append(dict(training_seed=r['training_seed'],dataset=r['dataset'],direction=r['direction'],variant=r['variant'],
                batch_seed=r['batch_seed'],method=r['method'],nominal=r['nominal'],reference=method,
                coverage_change_pp=100*(r['coverage']-reference['coverage']),ass_change=r['ass']-reference['ass'],
                absolute_error_change_pp=r['absolute_error_pp']-reference['absolute_error_pp'],
                undercoverage_change_pp=r['undercoverage_pp']-reference['undercoverage_pp']))
    pairkeys=('training_seed','dataset','direction','variant','method','nominal','reference')
    pm=('coverage_change_pp','ass_change','absolute_error_change_pp','undercoverage_change_pp')
    ps=aggregate(pairs,pairkeys,pm)
    for name,data in [('paired_per_batch',pairs),('paired_per_seed',ps),('paired_across_seeds',aggregate(ps,pairkeys[1:],pm))]:write_csv(out/f'{name}.csv',data)
    figures(out,cfg,panels,cdf_panels,per_seed,across,ma)
    report(out,cfg,per_seed,across,ma,quality_across,nuisances)
    atomic_json(out/'provenance.json',dict(script_sha256=file_hash(Path(__file__)),protocol_sha256=file_hash(root/'protocol.json'),
        references_seal_sha256=file_hash(root/'references_sealed.json'),model_batches=len(quality_seed)*10//2,
        evaluated_rows=len(rows),training_seeds=cfg['training_seeds'],all_target_labels_used_only_post_seal=True))


def figures(out,cfg,panels,cdf_panels,per_seed,across,mechanism):
    fig,axes=plt.subplots(2,4,figsize=(23,11),layout='constrained')
    for di,dataset in enumerate(cfg['datasets']):
        single,saxes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
        for j,direction in enumerate(DIRECTIONS):
            p=panels[dataset,direction];c=11
            for ax in (axes[di,j],saxes.flat[j]):
                for variant,color,style in [('original','black','--'),('continued','gray',':')]:
                    curve=p[variant+'_curve'];ax.plot(curve['ass']/c*100,curve['coverage']*100,color=color,ls=style,label=variant+' envelope')
                curve=p['coral_probability'];ax.plot(curve['ass']/c*100,curve['coverage']*100,color='#2878b5',lw=1.4,label='CORAL fixed-score curve')
                for method,marker in zip(METHODS,['o','*','s','D']):
                    if method not in p:continue
                    a,v=p[method];ax.scatter(a/c*100,v*100,c=COLORS[method],marker=marker,s=65 if marker=='*' else 30,label=DISPLAY[method],zorder=5)
                a,v=p['target_lac'];ax.scatter(a/c*100,v*100,c='black',marker='x',label='Same-score target LAC1024',s=35,zorder=6)
                ax.axhline(90,c='gray',ls=':',lw=.8)
                ax.set(title=dataset+' / '+direction,xlabel='ASS / classes (%)',ylabel='Coverage (%)',xlim=(0,100),ylim=(0,102));ax.grid(alpha=.15)
        handles,labels=saxes.flat[0].get_legend_handles_labels();single.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=8)
        single.savefig(out/f'{dataset}_coverage_ass.png',dpi=170);plt.close(single)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=9)
    fig.suptitle('Training seed42 / target batch100 / fixed score / original test frames')
    fig.savefig(out/'coverage_ass_8_panels.png',dpi=160);fig.savefig(out/'coverage_ass_8_panels.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    for ax,((dataset,direction),p) in zip(axes.flat,cdf_panels.items()):
        for i,method in enumerate(p['methods'].tolist()):
            ax.plot(p['grid'],p['projected'][i],c=COLORS[method],label=DISPLAY[method])
            if method.startswith('dr'):ax.plot(p['grid'],p['raw'][i],c=COLORS[method],ls=':',lw=.6,alpha=.6)
        ax.plot(p['grid'],p['true'],c='black',ls='--',label='True U-score CDF (evaluation only)')
        ax.axhline(.9,c='gray',ls=':');ax.axvline(p['oracle'],c='black',ls=':',lw=.8)
        xmax=max(p['oracle']*1.5,*[p['grid'][min(np.searchsorted(v,.95),len(p['grid'])-1)] for v in p['projected']])
        ax.set(title=dataset+' / '+direction,xlabel='Fixed score -log p',ylabel='CDF',xlim=(0,max(.1,xmax)),ylim=(-.1,1.1));ax.grid(alpha=.15)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=9)
    fig.savefig(out/'cdf_mechanism.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(14,13),layout='constrained')
    cols=[(d,t) for d in cfg['datasets'] for t in DIRECTIONS]
    for ax,seed in zip(axes,cfg['training_seeds']):
        matrix=np.array([[next((100*r['coverage'] for r in per_seed if r['training_seed']==seed and r['dataset']==d and r['direction']==t
            and r['variant']=='coral' and r['method']==m and r['nominal']==.9),np.nan) for d,t in cols] for m in METHODS])
        im=ax.imshow(matrix-90,vmin=-20,vmax=20,cmap='coolwarm',aspect='auto')
        ax.set(yticks=np.arange(4),yticklabels=[DISPLAY[m] for m in METHODS],xticks=np.arange(8),
               xticklabels=[d+'\n'+t.replace('_to_',' -> ') for d,t in cols],title=f'Training seed {seed} / actual coverage at nominal 90%')
        for i in range(4):
            for j in range(8):ax.text(j,i,f'{matrix[i,j]:.2f}%',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=axes,label='Signed coverage error (pp)',shrink=.6)
    fig.savefig(out/'coverage_by_training_seed.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(20,15),layout='constrained')
    for di,dataset in enumerate(cfg['datasets']):
        for j,direction in enumerate(DIRECTIONS):
            selected=[r for r in across if r['dataset']==dataset and r['direction']==direction and r['variant']=='coral' and r['nominal']==.9]
            labels=sorted((r for r in selected if r['method']=='target_lac'),key=lambda r:r['budget'])
            axes[2*di,j].plot([r['budget'] for r in labels],[r['coverage']*100 for r in labels],'kx-',label='Target LAC')
            axes[2*di+1,j].plot([r['budget'] for r in labels],[r['ass'] for r in labels],'kx-',label='Target LAC')
            for m in METHODS:
                r=next((r for r in selected if r['method']==m),None)
                if r:
                    axes[2*di,j].axhline(r['coverage']*100,c=COLORS[m],ls='--',label=DISPLAY[m])
                    axes[2*di+1,j].axhline(r['ass'],c=COLORS[m],ls='--',label=DISPLAY[m])
            axes[2*di,j].axhline(90,c='gray',ls=':')
            for ax in axes[2*di:2*di+2,j]:ax.set(title=dataset+' / '+direction,xlabel='Target label budget');ax.grid(alpha=.15)
            axes[2*di,j].set_ylabel('Coverage (%)');axes[2*di+1,j].set_ylabel('ASS')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=9)
    fig.suptitle('CORAL / mean of 3 training-seed means, 10 batches each')
    fig.savefig(out/'label_budgets.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for di,dataset in enumerate(cfg['datasets']):
        for mi,m in enumerate(METHODS):
            rs=[next(r for r in mechanism if r['dataset']==dataset and r['direction']==d and r['variant']=='coral' and r['method']==m and r['nominal']==.9) for d in DIRECTIONS]
            axes[0,di].plot(np.arange(4),[r['cdf_ks'] for r in rs],'o-',c=COLORS[m],label=DISPLAY[m])
            axes[1,di].plot(np.arange(4),[r['absolute_threshold_bias'] for r in rs],'o-',c=COLORS[m],label=DISPLAY[m])
        axes[0,di].set(title=dataset,ylabel='Score CDF KS distance');axes[1,di].set(ylabel='Absolute threshold bias')
        for ax in axes[:,di]:ax.set(xticks=np.arange(4),xticklabels=['L-L','L-H','H-L','H-H']);ax.grid(alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4)
    fig.savefig(out/'cdf_threshold_errors.png',dpi=170);plt.close(fig)


def report(out,cfg,per_seed,across,mechanism,quality,nuisances):
    lines=['# RML22 + MIGOU：PseudoCal × DR，三训练种子确认','',
        '训练种子42复用首轮封存模型，43/44按相同源数据和预算从头训练。原模型、相同源继续训练、CORAL三个版本均报告；每方向十批原始U/T保持不变。A1024与全部U/T分离，U1024/T3072。',
        '固定评分s=−log p；PseudoCal仅改变估计CDF的类别权重，不改变评分或排序。DR使用独立源参考1024帧的真实标签作加权残差修正。所有无标签预测封存后才构建目标标签参考和读取评价标签。',
        'PseudoCal-AMC使用A一次全局配对、比例0.65、不同预测类别过滤及硬伪标签，IQ线性混合不再归一化。温度范围固定0.05–20，不根据T选参数；内部混合不作为测试对象。DR的协变量偏移/支持重叠假设不自动适用于SNR或距离变化，本轮不宣称有限样本跨域覆盖保证。',
        'MIGOU低/高分别为原生6米/1米，发布平均约22/37 dB；RML22低−6～0、高10～18 dB。所有源、A/U/T ID沿用v1。',
        '', '## 90%名义覆盖：CORAL版本，三个训练种子的均值','',
        '表中SD是三个训练种子“各十批均值”的SD；单模型批次SD另存CSV，不将重复帧当作独立证据。曲线增益逐批同ASS相对同训练种子原分类器包络计算。',
        '|数据|方向|方法|coverage|训练种子SD(pp)|偏离90%(pp)|ASS|原曲线增益(pp)|空集率|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in across:
        if r['variant']=='coral' and r['nominal']==.9 and (r['method'] in METHODS or r['method']=='target_lac' and r['budget']==1024):
            label=r['method'] if r['method']!='target_lac' else 'target_lac_1024'
            lines.append(f'|{r["dataset"]}|{r["direction"]}|{label}|{r["coverage"]:.2%}|{r["coverage_sd"]*100:.2f}|{r["signed_error_pp"]:+.2f}|'
                f'{r["ass"]:.3f}|{r["original_curve_gain_pp"]:+.2f}|{r["empty_rate"]:.2%}|')
    lines+=['','## 各训练种子分别报告','', '|种子|数据|方向|方法|coverage|ASS|平均绝对误差(pp)|批次coverage SD(pp)|', '|---:|---|---|---|---:|---:|---:|---:|']
    for r in per_seed:
        if r['variant']=='coral' and r['nominal']==.9 and r['method'] in METHODS:
            lines.append(f'|{r["training_seed"]}|{r["dataset"]}|{r["direction"]}|{r["method"]}|{r["coverage"]:.2%}|{r["ass"]:.3f}|{r["absolute_error_pp"]:.2f}|{r["coverage_sd"]*100:.2f}|')
    lines+=['','## CDF与阈值机制','', '|数据|方向|方法|CDF KS|原始CDF KS|平均绝对阈值偏差|最大投影修改的均值|源权重ESS|', '|---|---|---|---:|---:|---:|---:|---:|']
    for r in mechanism:
        if r['variant']=='coral' and r['nominal']==.9:
            lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["method"]}|{r["cdf_ks"]:.4f}|{r["raw_cdf_ks"]:.4f}|{r["absolute_threshold_bias"]:.4f}|{r["projection_max_absolute_change"]:.4f}|{r["source_effective_size"]:.1f}|')
    lines+=['','## 概率质量','', '|数据|方向|概率|NLL|Brier|', '|---|---|---|---:|---:|']
    for r in quality:
        if r['variant']=='coral':lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["posterior"]}|{r["nll"]:.4f}|{r["brier"]:.4f}|')
    lines+=['','## 产物与解释边界','',
        '- per_batch、per_seed_summary、across_seed_summary区分逐批、单训练种子、跨训练种子。全部模型版本及mass、source LAC、源温度、SFCP、IW和64–1024标签参考均在CSV中。',
        '- conditional.csv：逐类/逐原生条件覆盖；paired_*.csv：同模型原软后验、PseudoCal和1024标签LAC配对差值。',
        '- coverage_ass_8_panels及每数据集图固定训练种子42、批次100；其余机制/预算图按图示说明使用三训练种子。',
        '- nuisance_diagnostics记录温度边界、有效混合对数、密度比有效样本量及裁剪情况；逐批原始/投影CDF和源残差均已保存。',
        '- 相同评分上的校准方法只选择不同工作点；不能将沿自身曲线移动称为提高整条曲线。缩集同时欠覆盖不叫效率提升。',
        '- 标签预算同时比较误差、欠覆盖和ASS，不凭单个均值接近90%宣称等效替代标签。',
        '- 不依据目标结果选部署方法或超参数。RML22已被多轮探索；新增模型种子检验模型波动，不使同一测试集自动成为新的盲测集。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    root=Path('artifacts/uda_calibration_v2');cfg=read_json(root/'protocol.json')['config']
    with threadpool_limits(limits=cfg['threads']):
        verify_predictions(root,cfg)
        references(root,cfg)
        evaluation(root,cfg)
        atomic_json(root/'state.json',dict(status='complete',training_seeds=cfg['training_seeds']))
        print(root/'reports/REPORT_ZH.md')
