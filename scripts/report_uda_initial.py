"""Evaluate only sealed unsupervised predictions and isolated labeled references."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cpamc.utils import read_json, atomic_json, file_hash
from cpamc.source_training import classifier_curves
from cpamc.frontier_evaluation import upper_envelope, equal_budget_gain
from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.matched_topn import original_ranks, sets_from_ranks, paired_metrics
from scripts.report_tables import aggregate, write_csv


VARIANTS=('original','continued','coral')
METHODS=('mass','source_lac','hard_pseudo','posterior_soft','source_temp_soft','sfcp_shared_features','iw_source')
DIRECTIONS=('low_to_low','low_to_high','high_to_low','high_to_high')
PRIMARY=('posterior_soft','source_temp_soft','sfcp_shared_features','iw_source')


def run():
    root=Path('artifacts/uda_calibration_v1');cfg=read_json(root/'protocol.json')['config']
    assert read_json(root/'state.json')['status'] in ('predictions_and_references_complete','complete')
    for dataset in cfg['datasets']:
        for seal in ('predictions_sealed.json','references_sealed.json'):
            for name,sha in read_json(root/dataset/seal)['hashes'].items():assert file_hash(root/name)==sha
    iwroot=root/'iw_numerical_refined'
    for name,sha in read_json(iwroot/'seal.json')['hashes'].items():assert file_hash(iwroot/name)==sha
    out=root/'reports';out.mkdir(exist_ok=True)
    rows=[];conditional=[];quality=[];panels={}
    for dataset in cfg['datasets']:
        base=root/dataset
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:yall,sall=f['labels'],f['snrs']
        c=len(read_json(base/'roles.json')['classes'])
        for direction in DIRECTIONS:
            source,target=direction.split('_to_')
            for seed in cfg['seeds']:
                original_curves=None;original_ranking=None;panel={}
                for variant in VARIANTS:
                    directory=base/source/variant/target
                    path=directory/'predictions'/f'{seed}.npz'
                    with np.load(path) as f:
                        ids,u,t,p,q,pseudo=(f[k] for k in ('ids','u','t','p','posterior','pseudo'))
                        masks=np.unpackbits(f['packed_sets'],axis=2)[:,:,:c].astype(bool)
                    records=read_json(path.with_suffix('.json'))['records']
                    # Use the converged numerical baseline; keep original capped solver outputs archived.
                    with np.load(iwroot/dataset/source/variant/target/f'{seed}.npz') as f:
                        np.testing.assert_array_equal(ids[t],f['ids'])
                        iw=np.unpackbits(f['packed_sets'],axis=2)[:,:,:c].astype(bool)
                    for index,rec in enumerate(records):
                        if rec['method']=='iw_source':masks[index]=iw[cfg['coverages'].index(rec['nominal'])]
                    with np.load(directory/'references'/f'{seed}.npz') as f:
                        np.testing.assert_array_equal(ids[t],f['ids'])
                        refs=np.unpackbits(f['packed_sets'],axis=2)[:,:,:c].astype(bool)
                    records+=read_json((directory/'references'/f'{seed}.json'))['records']
                    masks=np.concatenate((masks,refs))
                    y,snr=yall[ids[t]],sall[ids[t]]
                    curves=classifier_curves(p[t],y)
                    own=upper_envelope(curves['fixed_topk'],curves['probability_threshold'])
                    if variant=='original':
                        original_curves=own;original_ranking=original_ranks(p[t])
                    top1=float((p[t].argmax(1)==y).mean())
                    pu=p[u];qu=q[u];uy=yall[ids[u]]
                    quality.append(dict(dataset=dataset,direction=direction,seed=seed,variant=variant,
                        target_top1=top1,posterior_nll=float(-np.log(np.maximum(qu[np.arange(len(u)),uy],1e-300)).mean()),
                        posterior_brier=float(np.square(qu-np.eye(c)[uy]).sum(1).mean()),
                        sfcp_pseudo_accuracy=float((pseudo[u]==uy).mean()),
                        threshold_curve_auc=curves['probability_threshold']['normalized_auc'],
                        topk_curve_auc=curves['fixed_topk']['normalized_auc']))
                    for rec,mask in zip(records,masks):
                        m=calibration_metrics(mask,y,rec['nominal']);sizes=mask.sum(1)
                        pair=paired_metrics(mask,sets_from_ranks(original_ranking,sizes),y)
                        gain=equal_budget_gain(original_curves,m['ass'],m['coverage'])
                        owngain=equal_budget_gain(own,m['ass'],m['coverage'])
                        row=dict(dataset=dataset,direction=direction,source=source,target=target,seed=seed,
                                 variant=variant,classes=c,method=rec['method'],budget=rec['budget'],nominal=rec['nominal'],
                                 **m,signed_bias_pp=100*(m['coverage']-rec['nominal']),retained_fraction=m['ass']/c,
                                 full_set_rate=float((sizes==c).mean()),original_curve_gain_pp=gain['coverage_lift_pp'],
                                 own_curve_gain_pp=owngain['coverage_lift_pp'],matched_topn_coverage=pair['coverage_topn'],
                                 matched_topn_gain_pp=pair['coverage_delta_pp'])
                        rows.append(row)
                        for kind,values in [('class',y),('snr',snr)]:
                            for value in np.unique(values):
                                take=values==value
                                conditional.append(dict(dataset=dataset,direction=direction,seed=seed,variant=variant,
                                    method=rec['method'],budget=rec['budget'],nominal=rec['nominal'],
                                    group=kind,value=int(value),**calibration_metrics(mask[take],y[take],rec['nominal'])))
                        if seed==100 and rec['nominal']==.9:
                            if rec['method'] in PRIMARY or rec['method']=='target_lac' and rec['budget']==1024:
                                panel[variant,rec['method']]=(m['ass'],m['coverage'])
                    if seed==100:panel[variant,'curve']=own
                if seed==100:panels[dataset,direction]=panel
    metrics=('coverage','ass','signed_bias_pp','absolute_error_pp','undercoverage_pp','empty_rate','singleton_rate',
             'full_set_rate','retained_fraction','original_curve_gain_pp','own_curve_gain_pp','matched_topn_coverage','matched_topn_gain_pp')
    summary=aggregate(rows,('dataset','direction','variant','method','budget','nominal','classes'),metrics)
    qs=aggregate(quality,('dataset','direction','variant'),('target_top1','posterior_nll','posterior_brier','sfcp_pseudo_accuracy','threshold_curve_auc','topk_curve_auc'))
    for name,values in [('per_batch',rows),('summary',summary),('conditional',conditional),('mechanism_per_batch',quality),('mechanism_summary',qs)]:
        write_csv(out/f'{name}.csv',values)
    # Pair differences on exactly the same T, do not compare independently averaged batches.
    pairs=[]
    for r in rows:
        if r['nominal']!=.9 or r['method'] not in PRIMARY or r['budget']!=0:continue
        references=[('original_same_method',next(a for a in rows if a['dataset']==r['dataset'] and a['direction']==r['direction']
                    and a['seed']==r['seed'] and a['variant']=='original' and a['method']==r['method'] and a['nominal']==.9 and a['budget']==0)),
                    ('same_model_target_lac_1024',next(a for a in rows if a['dataset']==r['dataset'] and a['direction']==r['direction']
                    and a['seed']==r['seed'] and a['variant']==r['variant'] and a['method']=='target_lac' and a['nominal']==.9 and a['budget']==1024))]
        for name,reference in references:
            pairs.append(dict(dataset=r['dataset'],direction=r['direction'],seed=r['seed'],variant=r['variant'],method=r['method'],reference=name,
                coverage_change_pp=100*(r['coverage']-reference['coverage']),ass_change=r['ass']-reference['ass'],
                absolute_error_change_pp=r['absolute_error_pp']-reference['absolute_error_pp']))
    write_csv(out/'paired_differences.csv',pairs)
    write_csv(out/'paired_summary.csv',aggregate(pairs,('dataset','direction','variant','method','reference'),
                ('coverage_change_pp','ass_change','absolute_error_change_pp')))
    fig,axes=plt.subplots(2,4,figsize=(23,11),layout='constrained')
    for di,dataset in enumerate(cfg['datasets']):
        single,saxes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
        c=len(read_json(root/dataset/'roles.json')['classes'])
        for j,direction in enumerate(DIRECTIONS):
            panel=panels[dataset,direction]
            for ax in (axes[di,j],saxes.flat[j]):
                for variant,color,ls in [('original','black','--'),('continued','gray',':'),('coral','#2878b5','-')]:
                    curve=panel[variant,'curve']
                    ax.plot(curve['ass']/c*100,curve['coverage']*100,color=color,ls=ls,label=variant+' envelope')
                for variant,method,color,marker,label in [
                    ('original','sfcp_shared_features','black','*','Original + SFCP-AMC'),
                    ('coral','sfcp_shared_features','#d62728','*','CORAL + SFCP-AMC'),
                    ('original','posterior_soft','#ff7f0e','o','Original + soft'),
                    ('coral','posterior_soft','#d62728','o','CORAL + soft'),
                    ('coral','iw_source','#9467bd','s','CORAL + IW'),
                    ('coral','target_lac','#2ca02c','D','CORAL + target LAC1024'),
                    ('original','target_lac','black','x','Original + target LAC1024')]:
                    a,v=panel[variant,method];ax.scatter(a/c*100,v*100,c=color,marker=marker,s=60 if marker=='*' else 25,label=label,zorder=5)
                ax.axhline(90,color='gray',ls=':',lw=.8)
                ax.set(title=dataset+' / '+direction,xlabel='ASS / classes (%)',ylabel='Coverage (%)',xlim=(0,100),ylim=(0,102))
                ax.grid(alpha=.15)
        handles,labels=saxes.flat[0].get_legend_handles_labels()
        single.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=8)
        single.savefig(out/f'{dataset}_coverage_ass.png',dpi=170);plt.close(single)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=9)
    fig.suptitle('Original fixed test frames / seed100 / nominal 90% / no target labels for adaptation or calibration')
    fig.savefig(out/'coverage_ass_8_panels.png',dpi=160);fig.savefig(out/'coverage_ass_8_panels.pdf');plt.close(fig)
    # Budget effect for all three model variants at nominal 90.
    fig,axes=plt.subplots(4,4,figsize=(20,15),layout='constrained')
    for di,dataset in enumerate(cfg['datasets']):
        for j,direction in enumerate(DIRECTIONS):
            for variant,color in [('original','black'),('continued','gray'),('coral','#2878b5')]:
                r=sorted((r for r in summary if r['dataset']==dataset and r['direction']==direction and r['variant']==variant
                    and r['method']=='target_lac' and r['nominal']==.9),key=lambda r:r['budget'])
                axes[2*di,j].plot([v['budget'] for v in r],[v['coverage']*100 for v in r],'o-',color=color,label=variant+' LAC')
                axes[2*di+1,j].plot([v['budget'] for v in r],[v['ass'] for v in r],'o-',color=color,label=variant+' LAC')
            for method,color,ls in [('sfcp_shared_features','#d62728','--'),('posterior_soft','#ff7f0e',':')]:
                r=next(r for r in summary if r['dataset']==dataset and r['direction']==direction and r['variant']=='coral'
                       and r['method']==method and r['nominal']==.9 and r['budget']==0)
                axes[2*di,j].axhline(r['coverage']*100,color=color,ls=ls,label='CORAL '+method)
                axes[2*di+1,j].axhline(r['ass'],color=color,ls=ls,label='CORAL '+method)
            axes[2*di,j].axhline(90,color='gray',ls=':')
            for ax in axes[2*di:2*di+2,j]:
                ax.set(title=dataset+' / '+direction,xlabel='Target label budget');ax.grid(alpha=.15)
            axes[2*di,j].set_ylabel('Coverage (%)');axes[2*di+1,j].set_ylabel('ASS')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=9)
    fig.savefig(out/'label_budgets.png',dpi=160);plt.close(fig)
    lines=['# RML22 + MIGOU：域适应与无标签校准首轮结果','',
        '源标签可用，目标标签不参与训练、选参和无标签阈值。没有加噪或人工物理统计，原始测试输入和角色在任何拟合前固定。',
        'original为源模型，continued为相同步数只用源CE继续训练，coral为源CE＋Deep CORAL使用独立目标适配池A1024。每批U1024定阈值，T3072评价，A与所有U/T无交集。',
        'RML22源模型及U/T沿用历史封存；MIGOU按连续原始行号固定50/10/20/20角色，两个源模型从头训练。MIGOU低域为6米平均约22 dB，高域为1米约37 dB；属于距离/SNR伴随变化，不是单独控制SNR。',
        'SFCP-AMC shared-feature使用原源ResNet特征替代原论文独立强特征器，不是完整论文复现。加权CP存在条件分布不变/支持重叠假设；不能因SNR/距离偏移而默认成立。',
        'IW域二分类器部分LBFGS拟合达到300轮上限，评价前改用收敛的liblinear求解器（24项均核对收敛），相同固定C/标准化/权重裁剪/源和A样本；修正仅为数值求解，未读取T标签。原始截断优化结果封存保留，不进入主表。',
        '', '## 90%名义覆盖：全部主要无标签方法','',
        '曲线增益是逐批同ASS相对原模型TopK/概率阈值联合包络的coverage百分点差，再取十批平均。自己曲线的位置不应和原模型曲线混淆。',
        '|数据|方向|模型|无标签方法|coverage|偏离90%(pp)|ASS|原模型曲线增益(pp)|同N增益(pp)|',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['nominal']==.9 and r['method'] in PRIMARY and r['budget']==0:
            lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["variant"]}|{r["method"]}|{r["coverage"]:.2%}|'
                         f'{r["signed_bias_pp"]:+.2f}|{r["ass"]:.3f}|{r["original_curve_gain_pp"]:+.2f}|{r["matched_topn_gain_pp"]:+.2f}|')
    lines+=['','## 适配对评分曲线的作用','',
        'AUC按ASS/类别数归一化，越大越好；它是事后评分诊断，不代表无标签阈值已经选准。',
        '|数据|方向|模型|Top1|概率阈值曲线AUC|TopK曲线AUC|SFCP伪标签准确率|后验NLL|',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in qs:
        lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["variant"]}|{r["target_top1"]:.2%}|{r["threshold_curve_auc"]:.4f}|'
                     f'{r["topk_curve_auc"]:.4f}|{r["sfcp_pseudo_accuracy"]:.2%}|{r["posterior_nll"]:.3f}|')
    lines+=['','## 相同评分的目标标签参考','',
        '|数据|方向|模型|目标标签数|coverage|ASS|平均绝对覆盖偏差(pp)|', '|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        if r['nominal']==.9 and r['method']=='target_lac':
            lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["variant"]}|{r["budget"]}|{r["coverage"]:.2%}|'
                         f'{r["ass"]:.3f}|{r["absolute_error_pp"]:.2f}|')
    lines+=['','## 解释边界','',
        '- 不根据T标签选方法、适配轮数或超参数，主要四种无标签方法和负面结果全部展示。不能把最接近90%的方法事后当成可部署选择。',
        '- 适配看曲线变化及continued对照；校准看覆盖偏差及同模型target LAC。缩集同时欠覆盖不作为效率提升。',
        '- 80/90/95%、source LAC、硬伪标签、mass、空集/单元素率、全部预算见CSV，逐类/原生条件见conditional.csv。',
        '- 单训练种子；重复目标批次存在帧复用，SD反映固定模型下抽样波动，不是独立训练置信区间。',
        '- 概率更尖锐、伪标签更准均不自动保证90%覆盖；本轮无标签方法没有任意偏移下的分布无关保证。',
        '- 只评价两个数据集各自的原生域，不把它们混成跨数据集闭集迁移；不把MIGOU距离变化称为已隔离的信道变化。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'provenance.json',dict(script_sha256=file_hash(Path(__file__)),protocol_sha256=file_hash(root/'protocol.json'),
        evaluated_rows=len(rows),evaluated_model_batches=len(quality),target_labels_only_after_prediction_seals=True))
    atomic_json(root/'state.json',dict(status='complete',evaluated_model_batches=len(quality)))
    print(out/'REPORT_ZH.md')


if __name__=='__main__':run()
