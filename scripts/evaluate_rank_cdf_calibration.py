"""Post-seal evaluation of proper rank-event calibration, without changing AMC scores."""
from pathlib import Path

import numpy as np
from scipy.special import softmax

from cpamc.rank_cdf_calibration import contexts, load_npz, SCORERS, event_records, old_calibrate
from cpamc.rank_calibration import HEADS, rank_to_class
from cpamc.uda_shift_baselines import decode_threshold
from cpamc.uda_cdan_sfcp import parent_evidence, take
from cpamc.uda_factorial import source_labels
from cpamc.unlabeled_cdf import scores_from_logits, cdf_mass
from cpamc.calibration_label_ablation import calibration_metrics
from cpamc.source_training import classifier_curves
from cpamc.frontier_evaluation import upper_envelope, equal_budget_gain
from cpamc.matched_topn import original_ranks
from cpamc.scores import conformal_quantile
from cpamc.utils import read_json, atomic_json, atomic_npz, file_hash, log
from scripts.report_tables import aggregate, write_csv


def verify_and_references(root,cfg):
    protocol=read_json(root/'protocol.json');seal=read_json(root/'predictions_sealed.json')
    assert seal['identity']==protocol['identity']
    for path,sha in protocol['implementation'].items():
        assert file_hash(Path(path))==sha
    replay=0;legacy=0
    parent=Path(cfg['previous_root'])
    for ds,seed,source,target,directory in contexts(root,cfg):
        localpath=directory/'sealed.json'
        assert file_hash(localpath)==seal['hashes'][str(localpath.relative_to(root))]
        local=read_json(localpath)
        for name,sha in local['hashes'].items():
            assert file_hash(directory/name)==sha
        for path,sha in local['dependencies'].items():
            assert file_hash(Path(path))==sha
        for h,info in local['head_checkpoints'].items():
            assert file_hash(Path(info['path']))==info['sha256']
            training=read_json(directory/'heads'/h/'training.json')
            assert training['status']=='complete' and training['epochs']==cfg['head_epochs']
            assert training['selected_epoch']>cfg['warmup_epochs'] and training['source_role']=='calibration_cp'
            assert not training['target_labels_used'] and not training['target_U_T_inputs_used']
            assert training['target_A_inputs_used']==(h not in ('rank_ce_source','rank_rps_source'))
            assert training['allowed_view_indices']==list(range(4 if h.endswith('_legacy') else 6))
            assert all(x['source_updates']==6*int(np.ceil(cfg['calibration_fit_samples']/cfg['head_batch'])) for x in training['history'])
        assert file_hash(Path(local['parent_context']))==local['parent_context_sha256']
        previous=parent/directory.relative_to(root)
        cp=load_npz(previous/'source_reference.npz');sy=source_labels(Path(cfg['prepared_root'])/ds,cp['ids'])
        legacy+=local['legacy_working_points_bitwise_equal']
        for batch in cfg['seeds']:
            path=directory/'predictions'/f'{batch}.npz';f=load_npz(path);old=load_npz(previous/'predictions'/f'{batch}.npz')
            for name in ('ids','u','t','sfcp_labels','independent_logits'):
                np.testing.assert_array_equal(f[name],old[name])
            np.testing.assert_array_equal(f['logits'],old['logits'][SCORERS.index('split_cdan')])
            np.testing.assert_array_equal(f['student_logits'],old['logits'][0])
            u,t=f['u'],f['t'];scores=scores_from_logits(f['logits']);ss=scores_from_logits(f['student_logits'])
            rr=old_calibrate(cp['logits'][SCORERS.index('split_cdan')],sy,f['logits'][u],f['sfcp_labels'][u],
                             f['independent_logits'][u],f['student_logits'][u],cfg['coverages'])
            records=[dict(scorer='split_cdan',**r) for r in rr]
            rr=old_calibrate(cp['logits'][0],sy,f['student_logits'][u],f['sfcp_labels'][u],
                             f['independent_logits'][u],f['student_logits'][u],cfg['coverages'])
            records += [dict(scorer='student',**r) for r in rr if r['method']=='sfcp_independent']
            qs={h:rank_to_class(f['rank_posteriors'][j,u],scores[u]) for j,h in enumerate(HEADS)}
            records += event_records(scores[u],qs,cfg['coverages'])
            # Parent order interleaves scorers; compare records by their explicit identities.
            stored=read_json(path.with_suffix('.json'))['records']
            key=lambda r:(r['scorer'],r['method'],r['nominal'],r['budget'])
            assert sorted(records,key=key)==sorted(stored,key=key)
            masks=np.unpackbits(f['packed_sets'],axis=2)[:,:,:scores.shape[1]].astype(bool)
            for rec,mask in zip(stored,masks):
                np.testing.assert_array_equal(mask,(scores if rec['scorer']=='split_cdan' else ss)[t]<=decode_threshold(rec))
                replay+=1
    atomic_json(root/'validation.json',dict(contexts=len(list(contexts(root,cfg))),prediction_and_threshold_replays=replay,
        legacy_working_points_bitwise_equal=legacy,original_scores_and_roles_unchanged=True,target_labels_used_for_fitting=False,
        source_calibration_labels_used_for_reliability_fitting=True))
    if (root/'references_sealed.json').exists():
        for name,sha in read_json(root/'references_sealed.json')['hashes'].items():
            assert file_hash(root/name)==sha
        return
    oldseal=read_json(parent/'references_sealed.json')['hashes'];hashes={};count=0
    for *_,directory in contexts(root,cfg):
        old=parent/directory.relative_to(root)
        for batch in cfg['seeds']:
            path=old/'references'/f'{batch}.npz'
            for p in (path,path.with_suffix('.json')):
                assert file_hash(p)==oldseal[str(p.relative_to(parent))]
            f=load_npz(path);records=read_json(path.with_suffix('.json'))['records']
            selected=[j for j,r in enumerate(records) if r['scorer']=='split_cdan']
            dest=directory/'references'/f'{batch}.npz'
            atomic_npz(dest,ids=f['ids'],packed_sets=f['packed_sets'][selected])
            atomic_json(dest.with_suffix('.json'),dict(records=[records[j] for j in selected],T_labels_used=False,reused_same_score=True))
            count+=len(selected)
            for p in (dest,dest.with_suffix('.json')):
                hashes[str(p.relative_to(root))]=file_hash(p)
    atomic_json(root/'references_sealed.json',dict(hashes=hashes,working_points=count,reused_same_scoring_function=True,
        reused_after_global_prediction_seal=True,parent_reference_seal_sha256=file_hash(parent/'references_sealed.json'),T_labels_used=False))
    atomic_json(root/'state.json',dict(status='references_sealed',working_points=count))
    log(f'Closed-set v8 verified {replay} sets; {count} same-score references reused')


def evaluate(root,cfg):
    verify_and_references(root,cfg)
    rows=[];conditional=[];mechanism=[];quality=[];panels={}
    parent=Path(cfg['previous_root'])
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:
            labels,conditions=f['labels'],f['snrs']
        for ds,seed,source,target,directory in contexts(root,cfg):
            if ds!=dataset:
                continue
            previous=parent/directory.relative_to(root)
            original,_=parent_evidence(Path(cfg['parent_root'])/f'seed_{seed}'/ds/source/'original'/target)
            cp=load_npz(previous/'source_reference.npz');sy=labels[cp['ids']]
            cscore=scores_from_logits(cp['logits'][SCORERS.index('split_cdan')]);source_actual=cscore[np.arange(len(sy)),sy]
            for batch in cfg['seeds']:
                path=directory/'predictions'/f'{batch}.npz';f=load_npz(path);ids,u,t=f['ids'],f['u'],f['t']
                y,uy=labels[ids[t]],labels[ids[u]];scores=scores_from_logits(f['logits']);student_scores=scores_from_logits(f['student_logits'])
                p=softmax(f['logits'].astype(float),axis=1);sp=softmax(f['student_logits'].astype(float),axis=1)
                independent=softmax(f['independent_logits'].astype(float),axis=1)
                qs={h:rank_to_class(f['rank_posteriors'][j],scores) for j,h in enumerate(HEADS)}
                curves={name:classifier_curves(prob[t],y) for name,prob in dict(split_cdan=p,student=sp,independent=independent,**qs).items()}
                envelopes={name:upper_envelope(c['fixed_topk'],c['probability_threshold']) for name,c in curves.items()}
                old=load_npz(previous/'predictions'/f'{batch}.npz',('logits',))
                extras=[]
                for j,name in enumerate(SCORERS):
                    if name not in ('student','split_cdan'):
                        c=classifier_curves(softmax(old['logits'][j,t].astype(float),axis=1),y)
                        extras.extend([c['fixed_topk'],c['probability_threshold']])
                sameinfo=upper_envelope(*envelopes.values(),*extras)
                op=softmax(take(original,ids[t],'logits').astype(float),axis=1)
                oc=classifier_curves(op,y);original_curve=upper_envelope(oc['fixed_topk'],oc['probability_threshold'])
                ranks=dict(original=original_ranks(op),student=original_ranks(sp[t]),split_cdan=original_ranks(p[t]))
                common=dict(training_seed=seed,dataset=ds,direction=source+'_to_'+target,batch_seed=batch)
                for name,prob in dict(split_cdan=p,student=sp,**qs).items():
                    quality.append(dict(**common,classifier=name,accuracy=float((prob[t].argmax(1)==y).mean()),
                        nll=float(-np.log(np.maximum(prob[t][np.arange(len(t)),y],1e-300)).mean()),
                        brier=float(np.square(prob[t]-np.eye(p.shape[1])[y]).sum(1).mean())))
                actual=scores[u,uy];grid=np.unique(np.r_[scores[u].ravel(),source_actual])
                truth=cdf_mass(actual,np.ones(len(u)),grid,len(u))
                cdfs=dict(source_lac=cdf_mass(source_actual,np.ones(len(source_actual)),grid,len(source_actual)),
                    sfcp_independent=cdf_mass(scores[u,f['sfcp_labels'][u]],np.ones(len(u)),grid,len(u)),
                    self_hard=cdf_mass(scores[u].min(1),np.ones(len(u)),grid,len(u)))
                weights=dict(independent_soft=independent[u],cdan_soft=sp[u],self_soft=p[u],**{h+'_soft':q[u] for h,q in qs.items()})
                cdfs.update({name:cdf_mass(scores[u],q,grid,len(u)) for name,q in weights.items()})
                records=read_json(path.with_suffix('.json'))['records']
                masks=np.unpackbits(f['packed_sets'],axis=2)[:,:,:p.shape[1]].astype(bool)
                ref=load_npz(directory/'references'/f'{batch}.npz');np.testing.assert_array_equal(ref['ids'],ids[t])
                records+=read_json(directory/'references'/f'{batch}.json')['records']
                masks=np.concatenate((masks,np.unpackbits(ref['packed_sets'],axis=2)[:,:,:p.shape[1]].astype(bool)))
                for rec,mask in zip(records,masks):
                    scorer=rec['scorer'];m=calibration_metrics(mask,y,rec['nominal']);sizes=mask.sum(1)
                    own_gain=equal_budget_gain(curves[scorer]['probability_threshold'],m['ass'],m['coverage'])['coverage_lift_pp']
                    assert abs(own_gain)<1e-7,'Risk calibration changed the fixed scoring curve'
                    rows.append(dict(**common,scorer=scorer,method=rec['method'],nominal=rec['nominal'],budget=rec['budget'],**m,
                        worst_class_coverage=min(float(mask[y==k,k].mean()) for k in np.unique(y)),full_set_rate=float((sizes==p.shape[1]).mean()),
                        original_curve_gain_pp=equal_budget_gain(original_curve,m['ass'],m['coverage'])['coverage_lift_pp'],
                        student_curve_gain_pp=equal_budget_gain(envelopes['student'],m['ass'],m['coverage'])['coverage_lift_pp'],
                        same_information_curve_gain_pp=equal_budget_gain(sameinfo,m['ass'],m['coverage'])['coverage_lift_pp'],
                        own_probability_curve_gain_pp=own_gain,
                        matched_own_topn_gain_pp=100*(m['coverage']-float((ranks[scorer][np.arange(len(y)),y]<sizes).mean())),
                        **{f'matched_{name}_topn_gain_pp':100*(m['coverage']-float((ranks[name][np.arange(len(y)),y]<sizes).mean()))
                           for name in ('original','student')}))
                    for kind,values in [('class',y),('condition',conditions[ids[t]])]:
                        for value in np.unique(values):
                            selected=values==value
                            conditional.append(dict(**common,scorer=scorer,method=rec['method'],nominal=rec['nominal'],budget=rec['budget'],
                                group=kind,value=int(value),**calibration_metrics(mask[selected],y[selected],rec['nominal'])))
                    if scorer=='split_cdan' and rec['method']!='target_lac':
                        oracle=conformal_quantile(actual,1-rec['nominal']);estimate=cdfs[rec['method']]
                        mechanism.append(dict(**common,method=rec['method'],nominal=rec['nominal'],
                            cdf_ks=float(np.max(np.abs(estimate-truth))),
                            cdf_error_at_oracle=float(estimate[np.searchsorted(grid,oracle,side='right')-1]-np.mean(actual<=oracle)),
                            true_U_coverage_at_threshold=float(np.mean(actual<=decode_threshold(rec)))))
                    if rec['method'].removesuffix('_soft') in HEADS:
                        q=qs[rec['method'].removesuffix('_soft')][u];oracle=conformal_quantile(actual,1-rec['nominal'])
                        inside=actual<=oracle;mass=(q*(scores[u]<=oracle)).sum(1)
                        low=float(mass[~inside].sum()/len(u));high=float((1-mass[inside]).sum()/len(u))
                        assert np.isclose(low-high,mass.mean()-inside.mean(),atol=1e-12)
                        mechanism[-1].update(false_low_mass=low,false_high_mass=high)
                    if seed==42 and batch==100 and rec['nominal']==.9 and (rec['method'] in ('sfcp_independent',cfg['primary_method'],'rank_rps_source_soft') or rec['method']=='target_lac' and rec['budget']==1024):
                        panels.setdefault((ds,source+'_to_'+target),{})[scorer+'/'+rec['method']]=(m['ass'],m['coverage'])
                if seed==42 and batch==100:
                    panels[(ds,source+'_to_'+target)].update(student_curve=envelopes['student'],adapted_curve=envelopes['split_cdan'],same_information_curve=sameinfo)
            log(f'Closed-set v8 evaluated: {ds}, seed={seed}, {source}->{target}')
    out=root/'reports';out.mkdir(exist_ok=True)
    write_csv(out/'per_batch.csv',rows);write_csv(out/'conditional.csv',conditional)
    write_csv(out/'mechanism_per_batch.csv',mechanism);write_csv(out/'classifier_per_batch.csv',quality)
    keys=['training_seed','dataset','direction','scorer','method','nominal','budget']
    metrics=['coverage','ass','signed_error_pp','absolute_error_pp','undercoverage_pp','empty_rate','singleton_rate','worst_class_coverage',
        'full_set_rate','original_curve_gain_pp','student_curve_gain_pp','same_information_curve_gain_pp','own_probability_curve_gain_pp',
        'matched_original_topn_gain_pp','matched_student_topn_gain_pp','matched_own_topn_gain_pp']
    per_seed=aggregate(rows,keys,metrics);summary=aggregate(per_seed,keys[1:],metrics)
    write_csv(out/'per_seed.csv',per_seed);write_csv(out/'across_seeds.csv',summary)
    mk=['training_seed','dataset','direction','method','nominal'];mm=['cdf_ks','cdf_error_at_oracle','true_U_coverage_at_threshold']
    write_csv(out/'mechanism_across_seeds.csv',aggregate(aggregate(mechanism,mk,mm),mk[1:],mm))
    tail=[r for r in mechanism if 'false_low_mass' in r]
    write_csv(out/'tail_across_seeds.csv',aggregate(aggregate(tail,mk,['false_low_mass','false_high_mass']),mk[1:],['false_low_mass','false_high_mass']))
    ck=['training_seed','dataset','direction','classifier'];cm=['accuracy','nll','brier']
    write_csv(out/'classifier_across_seeds.csv',aggregate(aggregate(quality,ck,cm),ck[1:],cm))
    lookup={(r['training_seed'],r['dataset'],r['direction'],r['batch_seed'],r['scorer'],r['method'],r['nominal'],r['budget']):r for r in rows}
    pairs=[]
    comparators=[('split_cdan',h+'_soft',0) for h in HEADS if h+'_soft'!=cfg['primary_method']]
    comparators += [('split_cdan','sfcp_independent',0),('split_cdan','cdan_soft',0),('student','sfcp_independent',0),('split_cdan','target_lac',1024)]
    for r in rows:
        if r['method']!=cfg['primary_method']:
            continue
        for scorer,method,budget in comparators:
            before=lookup[(r['training_seed'],r['dataset'],r['direction'],r['batch_seed'],scorer,method,r['nominal'],budget)]
            pairs.append(dict(training_seed=r['training_seed'],dataset=r['dataset'],direction=r['direction'],batch_seed=r['batch_seed'],nominal=r['nominal'],
                comparator=scorer+'/'+method+'/'+str(budget),coverage_delta_pp=100*(r['coverage']-before['coverage']),
                absolute_error_delta_pp=r['absolute_error_pp']-before['absolute_error_pp'],ass_delta=r['ass']-before['ass']))
    write_csv(out/'paired_primary.csv',pairs)
    lines=['# 第四轮：逐帧评分尾部事件校准','',
        '主方法固定rank_rps_split_soft；评分固定split-CDAN。源Cp内部768/256用于校准头拟合/选择，不重训AMC。',
        '先完整无标签封存再复用同评分标签参考与评价；MIGOU是距离/信道/SNR伴随变化。','',
        '|数据|方向|评分器|方法|coverage|逐批绝对偏差pp|ASS|最差类coverage|','|---|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        if r['nominal']==.9 and (r['method'].endswith('_source_soft') or r['method'] in [h+'_soft' for h in HEADS]+['sfcp_independent','cdan_soft'] or r['method']=='target_lac' and r['budget']==1024):
            lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["scorer"]}|{r["method"]}|{100*r["coverage"]:.2f}%|{r["absolute_error_pp"]:.2f}|{r["ass"]:.3f}|{100*r["worst_class_coverage"]:.2f}%|')
    lines+=['','完整80/90/95%、全部旧同评分基线、逐seed/条件、同信息曲线、借用N与64–1024标签参考均保留。',
        '源proper loss和源干预扩展不证明目标尾部事件可迁移；不按方向选臂。已有测试上的探索性机制研究。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(17,8),sharey=True)
    for ax,((ds,direction),panel) in zip(axes.flat,panels.items()):
        for name,value in panel.items():
            if name.endswith('_curve'):
                ax.plot(value['ass'],100*value['coverage'],label=name,alpha=.7)
            else:
                ax.scatter(value[0],100*value[1],label=name,s=35)
        ax.axhline(90,color='grey',ls='--');ax.set_title(ds+' '+direction);ax.set_xlabel('ASS');ax.set_ylim(0,101);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=5);axes[0,0].set_ylabel('Coverage (%)');axes[1,0].set_ylabel('Coverage (%)')
    fig.tight_layout();fig.savefig(out/'coverage_ASS_8_panels.png',dpi=160);plt.close(fig)
    atomic_json(root/'state.json',dict(status='complete',contexts=len(list(contexts(root,cfg))),trained_calibration_heads=len(list(contexts(root,cfg)))*len(HEADS),
        unlabeled_working_points=sum(r['budget']==0 for r in rows),reference_working_points=sum(r['budget']>0 for r in rows),
        primary_method=cfg['primary_method'],fixed_scorer='split_cdan',source_role='Cp calibration fitting, no AMC update'))
    log('Closed-set v8 complete: '+str(out))
