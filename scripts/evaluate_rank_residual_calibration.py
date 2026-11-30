"""Post-seal independent source audit and target residual-CDF transfer evaluation."""
from pathlib import Path

import numpy as np
from scipy.special import softmax

from cpamc.rank_residual_calibration import contexts, load_npz, class_posteriors, reference_from_file, rank_subset
from cpamc.source_recalibration import HEADS, MODELS, ROLE_NAMES, calibration_records
from cpamc.adapted_scoring import SCORERS
from cpamc.rank_calibration import HEADS as OLD_HEADS, rank_to_class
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


def verify_predictions(root,cfg):
    protocol=read_json(root/'protocol.json');seal=read_json(root/'predictions_sealed.json')
    assert seal['identity']==protocol['identity']
    for path,sha in protocol['implementation'].items():
        assert file_hash(Path(path))==sha
    replay=0;legacy=0;audit_replays=0;parent=Path(cfg['previous_root'])
    for ds,seed,source,target,directory in contexts(root,cfg):
        localpath=directory/'sealed.json';assert file_hash(localpath)==seal['hashes'][str(localpath.relative_to(root))]
        local=read_json(localpath)
        for name,sha in local['hashes'].items():
            assert file_hash(directory/name)==sha
        for path,sha in local['dependencies'].items():
            assert file_hash(Path(path))==sha
        for info in local['model_checkpoints'].values():
            assert file_hash(Path(info['path']))==info['sha256']
        split=load_npz(directory.parent/'source_ids.npz')
        assert set(split)==set(ROLE_NAMES)
        assert [len(split[k]) for k in ROLE_NAMES]==cfg['source_role_sizes']
        combined=np.concatenate(list(split.values()));assert len(np.unique(combined))==len(combined)
        for h in HEADS:
            training=read_json(directory/'heads'/h/'training.json')
            assert training['status']=='complete' and cfg['minimum_epochs']<=training['epochs']<=cfg['head_epochs']
            assert cfg['warmup_epochs']<training['selected_epoch']<=training['epochs']
            assert cfg['warmup_epochs']<training['budget_selected_epoch']<=cfg['budget_epoch']
            assert training['source_role']=='Cp_fit_and_selection_only'
            assert not training['target_labels_used'] and not training['target_U_T_inputs_used']
            assert not training['calibration_and_audit_labels_used_for_training']
            assert training['target_A_inputs_used']==h.endswith('_split')
            assert training['allowed_view_indices']==list(range(4 if h.startswith('four_') else 6))
            assert all(x['source_updates']==6*int(np.ceil(cfg['source_role_sizes'][0]/cfg['head_batch'])) for x in training['history'])
        assert file_hash(Path(local['parent_context']))==local['parent_context_sha256']
        previous=parent/directory.relative_to(root);parent_local=read_json(previous/'sealed.json')
        for name,sha in parent_local['hashes'].items():
            assert file_hash(previous/name)==sha
        reference,source_q=reference_from_file(directory/'source_calibration.npz')
        np.testing.assert_array_equal(reference.ids,split['calibration_ids'])
        audit=load_npz(directory/'source_audit.npz');np.testing.assert_array_equal(audit['ids'],split['audit_ids'])
        astored=read_json(directory/'source_audit.json')['records'];arecords=[]
        for v in range(len(cfg['noise_powers'])):
            rr,_=calibration_records(audit['scores'][v],class_posteriors(audit['rank_posteriors'][:,v],audit['scores'][v]),reference,source_q,cfg['coverages'])
            actual=reference.scores[np.arange(len(reference.ids)),reference.labels]
            from cpamc.uda_shift_baselines import threshold_record
            rr += [dict(scorer='split_cdan',method='source_cal_lac',nominal=n,budget=0,**threshold_record(conformal_quantile(actual,1-n))) for n in cfg['coverages']]
            arecords.extend(dict(view=v,power=cfg['noise_powers'][v],**r) for r in rr)
        assert arecords==astored
        for rec,mask in zip(astored,np.unpackbits(audit['packed_sets'],axis=2)[:,:,:audit['scores'].shape[-1]].astype(bool)):
            np.testing.assert_array_equal(mask,audit['scores'][rec['view']]<=decode_threshold(rec));audit_replays+=1
        legacy+=local['legacy_working_points_bitwise_equal']
        for batch in cfg['seeds']:
            path=directory/'predictions'/f'{batch}.npz';f=load_npz(path);oldpath=previous/'predictions'/f'{batch}.npz';old=load_npz(oldpath)
            for name in ('ids','u','t','sfcp_labels','independent_logits','logits','student_logits'):
                np.testing.assert_array_equal(f[name],old[name])
            u,t=f['u'],f['t'];scores=scores_from_logits(f['logits']);ss=scores_from_logits(f['student_logits'])
            extra,_=calibration_records(scores[u],class_posteriors(f['rank_posteriors'][:,u],scores[u]),reference,source_q,cfg['coverages'])
            oldrecords=read_json(oldpath.with_suffix('.json'))['records'];stored=read_json(path.with_suffix('.json'))['records']
            assert stored==oldrecords+extra
            np.testing.assert_array_equal(f['packed_sets'][:len(oldrecords)],old['packed_sets'])
            for rec,mask in zip(stored,np.unpackbits(f['packed_sets'],axis=2)[:,:,:scores.shape[1]].astype(bool)):
                np.testing.assert_array_equal(mask,(scores if rec['scorer']=='split_cdan' else ss)[t]<=decode_threshold(rec));replay+=1
    atomic_json(root/'validation.json',dict(contexts=len(list(contexts(root,cfg))),prediction_and_threshold_replays=replay,
        source_audit_threshold_replays=audit_replays,legacy_working_points_bitwise_equal=legacy,original_scores_and_roles_unchanged=True,
        target_labels_used_for_fitting=False,audit_labels_used_for_fitting=False))


def verify_and_references(root,cfg):
    verify_predictions(root,cfg)
    parent=Path(cfg['previous_root'])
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
    log(f'Closed-set v9 predictions verified; {count} same-score references reused')


def source_audit(root,cfg):
    assert (root/'predictions_sealed.json').exists()
    rows=[];training_rows=[];parent=Path(cfg['previous_root'])
    for ds,seed,source,target,directory in contexts(root,cfg):
        common=dict(training_seed=seed,dataset=ds,direction=source+'_to_'+target)
        previous=parent/directory.relative_to(root);f=load_npz(directory/'source_audit.npz')
        cpids=load_npz(previous/'source_rank_data.npz',('ids',))['ids'];pos=np.searchsorted(cpids,f['ids'])
        np.testing.assert_array_equal(cpids[pos],f['ids']);ranks=rank_subset(previous/'source_rank_data.npz',pos)
        order=np.argsort(f['scores'][0],axis=1,kind='stable');y=order[np.arange(len(pos)),ranks[0]]
        reference,source_q=reference_from_file(directory/'source_calibration.npz')
        cal_actual=reference.scores[np.arange(len(reference.ids)),reference.labels]
        records=read_json(directory/'source_audit.json')['records']
        masks=np.unpackbits(f['packed_sets'],axis=2)[:,:,:f['scores'].shape[-1]].astype(bool)
        for v,power in enumerate(cfg['noise_powers']):
            scores=f['scores'][v];actual=scores[np.arange(len(y)),y]
            np.testing.assert_array_equal(np.argsort(scores,axis=1,kind='stable')[np.arange(len(y)),ranks[v]],y)
            _,estimates=calibration_records(scores,class_posteriors(f['rank_posteriors'][:,v],scores),reference,source_q,cfg['coverages'])
            grid=next(iter(estimates.values()))['grid']
            estimates['source_cal_lac']=dict(grid=grid,projected=cdf_mass(cal_actual,np.ones(len(cal_actual)),grid,len(cal_actual)))
            for rec,mask in zip(records,masks):
                if rec['view']!=v:
                    continue
                estimate=estimates[rec['method']];grid=estimate['grid'];cdf=estimate['projected']
                truth=cdf_mass(actual,np.ones(len(y)),grid,len(y));oracle=conformal_quantile(actual,1-rec['nominal'])
                rows.append(dict(**common,method=rec['method'],power=power,nominal=rec['nominal'],source_base_frames=len(y),
                    **calibration_metrics(mask,y,rec['nominal']),cdf_ks=float(np.max(np.abs(cdf-truth))),
                    cdf_error_at_oracle=float(cdf[np.searchsorted(grid,oracle,side='right')-1]-np.mean(actual<=oracle)),
                    **{k:val for k,val in rec.get('diagnostics',{}).items() if k in ('projection_max_absolute_change','raw_out_of_range_fraction')}))
        for h in HEADS:
            m=read_json(directory/'heads'/h/'training.json');history=m['history']
            training_rows.append(dict(**common,head=h,epochs=m['epochs'],selected_epoch=m['selected_epoch'],
                budget_selected_epoch=m['budget_selected_epoch'],stop_reason=m['stop_reason'],source_updates=sum(r['source_updates'] for r in history),
                budget_objective=history[m['budget_selected_epoch']-1]['selection_objective'],
                selected_objective=history[m['selected_epoch']-1]['selection_objective']))
    out=root/'reports';out.mkdir(exist_ok=True)
    write_csv(out/'source_audit_per_seed.csv',rows);write_csv(out/'source_training.csv',training_rows)
    write_csv(out/'source_audit_across_seeds.csv',aggregate(rows,['dataset','direction','method','power','nominal'],
        ['coverage','ass','absolute_error_pp','signed_error_pp','cdf_ks','cdf_error_at_oracle']))
    return rows


def evaluate(root,cfg):
    verify_and_references(root,cfg)
    audit_rows=source_audit(root,cfg)
    rows=[];conditional=[];mechanism=[];quality=[];panels={}
    parent=Path(cfg['previous_root']);comparison=Path(cfg['comparison_root'])
    for dataset in cfg['datasets']:
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:
            labels,conditions=f['labels'],f['snrs']
        for ds,seed,source,target,directory in contexts(root,cfg):
            if ds!=dataset:
                continue
            previous=parent/directory.relative_to(root)
            original,_=parent_evidence(Path(cfg['parent_root'])/f'seed_{seed}'/ds/source/'original'/target)
            cp=load_npz(comparison/directory.relative_to(root)/'source_reference.npz');sy=labels[cp['ids']]
            cscore=scores_from_logits(cp['logits'][SCORERS.index('split_cdan')]);source_actual=cscore[np.arange(len(sy)),sy]
            source_reference,source_q=reference_from_file(directory/'source_calibration.npz')
            for batch in cfg['seeds']:
                path=directory/'predictions'/f'{batch}.npz';f=load_npz(path);ids,u,t=f['ids'],f['u'],f['t']
                y,uy=labels[ids[t]],labels[ids[u]];scores=scores_from_logits(f['logits']);student_scores=scores_from_logits(f['student_logits'])
                p=softmax(f['logits'].astype(float),axis=1);sp=softmax(f['student_logits'].astype(float),axis=1)
                independent=softmax(f['independent_logits'].astype(float),axis=1)
                newqs=class_posteriors(f['rank_posteriors'],scores)
                oldrank=load_npz(previous/'predictions'/f'{batch}.npz',('rank_posteriors',))['rank_posteriors']
                oldqs={h:rank_to_class(oldrank[j],scores) for j,h in enumerate(OLD_HEADS)}
                qs=dict(**oldqs,**newqs)
                _,newestimates=calibration_records(scores[u],{h:q[u] for h,q in newqs.items()},source_reference,source_q,cfg['coverages'])
                curves={name:classifier_curves(prob[t],y) for name,prob in dict(split_cdan=p,student=sp,independent=independent,**qs).items()}
                envelopes={name:upper_envelope(c['fixed_topk'],c['probability_threshold']) for name,c in curves.items()}
                old=load_npz(comparison/directory.relative_to(root)/'predictions'/f'{batch}.npz',('logits',))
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
                weights=dict(independent_soft=independent[u],cdan_soft=sp[u],self_soft=p[u],**{h+'_soft':q[u] for h,q in oldqs.items()})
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
                        oracle=conformal_quantile(actual,1-rec['nominal']);method=rec['method']
                        if method in newestimates:
                            est=newestimates[method];mg=est['grid'];estimate=est['projected']
                            mt=cdf_mass(actual,np.ones(len(u)),mg,len(u));diag=est['diagnostics']
                        else:
                            mg=grid;estimate=cdfs[method];mt=truth;diag={}
                        mechanism.append(dict(**common,method=method,nominal=rec['nominal'],
                            cdf_ks=float(np.max(np.abs(estimate-mt))),
                            cdf_error_at_oracle=float(estimate[np.searchsorted(mg,oracle,side='right')-1]-np.mean(actual<=oracle)),
                            true_U_coverage_at_threshold=float(np.mean(actual<=decode_threshold(rec))),**diag))
                        model=method.removesuffix('_residual').removesuffix('_raw') if method in newestimates else method.removesuffix('_soft')
                        if model in qs:
                            q=qs[model][u];inside=actual<=oracle;mass=(q*(scores[u]<=oracle)).sum(1)
                            low=float(mass[~inside].sum()/len(u));high=float((1-mass[inside]).sum()/len(u))
                            assert np.isclose(low-high,mass.mean()-inside.mean(),atol=1e-12)
                            correction=mechanism[-1]['cdf_error_at_oracle']-(low-high)
                            mechanism[-1].update(false_low_mass=low,false_high_mass=high,cdf_correction_at_oracle=correction)
                    if seed==42 and batch==100 and rec['nominal']==.9 and (rec['method'] in ('sfcp_independent',cfg['primary_method'],'rank_rps_source_soft') or rec['method']=='target_lac' and rec['budget']==1024):
                        panels.setdefault((ds,source+'_to_'+target),{})[scorer+'/'+rec['method']]=(m['ass'],m['coverage'])
                if seed==42 and batch==100:
                    panels[(ds,source+'_to_'+target)].update(student_curve=envelopes['student'],adapted_curve=envelopes['split_cdan'],same_information_curve=sameinfo)
            log(f'Closed-set v9 evaluated: {ds}, seed={seed}, {source}->{target}')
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
    comparators=[('split_cdan',method,0) for h in HEADS for method in (h+'_30_raw',h+'_raw',h+'_residual') if method!=cfg['primary_method']]
    comparators += [('split_cdan','rank_rps_split_soft',0),('split_cdan','rank_rps_split_legacy_soft',0),
        ('split_cdan','sfcp_independent',0),('split_cdan','cdan_soft',0),('student','sfcp_independent',0),('split_cdan','target_lac',1024)]
    for r in rows:
        if r['method']!=cfg['primary_method']:
            continue
        for scorer,method,budget in comparators:
            before=lookup[(r['training_seed'],r['dataset'],r['direction'],r['batch_seed'],scorer,method,r['nominal'],budget)]
            pairs.append(dict(training_seed=r['training_seed'],dataset=r['dataset'],direction=r['direction'],batch_seed=r['batch_seed'],nominal=r['nominal'],
                comparator=scorer+'/'+method+'/'+str(budget),coverage_delta_pp=100*(r['coverage']-before['coverage']),
                absolute_error_delta_pp=r['absolute_error_pp']-before['absolute_error_pp'],ass_delta=r['ass']-before['ass']))
    write_csv(out/'paired_primary.csv',pairs)
    lines=['# 第五轮：独立源校准检查与目标残差迁移','',
        '主方法固定six_split_residual；评分固定split-CDAN。源Cp划为512/128/192/192，仅风险头拟合、选择、再校准、独立audit。',
        '先完整无标签封存再复用同评分标签参考与评价；MIGOU是距离/信道/SNR伴随变化。','',
        '|数据|方向|评分器|方法|coverage|逐批绝对偏差pp|ASS|最差类coverage|','|---|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        if r['nominal']==.9 and (r['method'] in [m for h in HEADS for m in (h+'_30_raw',h+'_raw',h+'_residual')]+['rank_rps_split_soft','rank_rps_split_legacy_soft','sfcp_independent'] or r['method']=='target_lac' and r['budget']==1024):
            lines.append(f'|{r["dataset"]}|{r["direction"]}|{r["scorer"]}|{r["method"]}|{100*r["coverage"]:.2f}%|{r["absolute_error_pp"]:.2f}|{r["ass"]:.3f}|{100*r["worst_class_coverage"]:.2f}%|')
    lines+=['','完整80/90/95%、全部旧同评分基线、逐seed/条件、同信息曲线、借用N与64–1024标签参考均保留。',
        '独立源audit与目标效果分开解释，源残差可迁移未获认证；不按方向选臂。已有测试上的探索性机制研究。',
        '源audit每组仅192基帧，六视图与三个模型共享ID；早停只证明触发源验证平台，不证明真实收敛。',
        'source_audit_across_seeds.csv包含源原始帧及内部视图；source_training.csv包含30预算与最终选择/平台或上限。']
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
        source_audit_working_points=len(audit_rows),primary_method=cfg['primary_method'],fixed_scorer='split_cdan',
        source_role='Cp 512 fit / 128 select / 192 recalibrate / 192 independent audit; no AMC update'))
    log('Closed-set v9 complete: '+str(out))
