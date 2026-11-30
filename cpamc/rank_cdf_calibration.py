"""Fit rank-event calibrators on held-out source Cp; keep the adapted AMC fixed."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .rank_calibration import HEADS, rank_features, true_ranks, rank_to_class, train_rank
from .adapted_scoring import adapter_logits, SCORERS, calibrate as old_calibrate
from .confidence_adapters import prepare_targets
from .confidence_teachers import contexts, noise_view, quality_signature, teacher_features, frozen_infer
from .uda_cdan_sfcp import load_npz, take
from .uda_factorial import source_labels
from .uda_shift_baselines import decode_threshold, threshold_record
from .unlabeled_cdf import scores_from_logits
from .unlabeled_calibration import weighted_quantile
from .array_utils import array_hash
from .loading import RowStore
from .utils import load_config, read_json, atomic_json, atomic_npz, file_hash, digest, environment, log


def configuration(path='configs/rank_cdf_calibration.yaml'):
    extra=load_config(path)
    return dict(read_json(Path(extra['previous_root'])/'protocol.json')['config'],**extra)


def snapshot(root,cfg):
    parent=Path(cfg['previous_root']);assert read_json(parent/'state.json')['status']=='complete'
    assert tuple(cfg['rank_heads'])==HEADS and cfg['primary_method']=='rank_rps_split_soft' and cfg['primary_scorer']=='split_cdan'
    assert cfg['noise_powers']==[0.,.1,.316227766,1.,2.,4.]
    prior=read_json(parent/'protocol.json')
    for path,sha in prior['implementation'].items():
        assert file_hash(Path(path))==sha,'Sealed parent implementation changed'
    paths=list(prior['implementation'])+['cpamc/rank_calibration.py','cpamc/rank_cdf_calibration.py',
        'scripts/evaluate_rank_cdf_calibration.py','tests/test_rank_calibration.py',
        'configs/rank_cdf_calibration.yaml']
    implementation={p:file_hash(Path(p)) for p in paths};identity=digest(dict(config=cfg,implementation=implementation))
    if (root/'protocol.json').exists():
        assert read_json(root/'protocol.json')['identity']==identity,'Changed protocol: use a new root'
    else:
        atomic_json(root/'protocol.json',dict(identity=identity,config=cfg,implementation=implementation,
            previous_protocol_sha256=file_hash(parent/'protocol.json'),environment=environment(),target_labels_used=False,
            source_labels_role='Existing source Cp, subdivided for reliability calibration only; AMC remains fixed'))
    return identity


def calibration_ids(role,cfg,dataset_index,source):
    cp=np.asarray(role['cp']);n=cfg['calibration_fit_samples']
    assert 0<n<len(cp) and not np.intersect1d(cp,np.r_[role['train'],role['validation']]).size
    order=np.random.default_rng(cfg['calibration_split_seed']+dataset_index*100+10*(source=='high')).permutation(len(cp))
    return dict(fit_ids=np.sort(cp[order[:n]]),validation_ids=np.sort(cp[order[n:]]))


def verify_parent(parent,directory,global_hashes):
    assert file_hash(directory/'sealed.json')==global_hashes[str((directory/'sealed.json').relative_to(parent))]
    record=read_json(directory/'sealed.json')
    for name,sha in record['hashes'].items():
        assert file_hash(directory/name)==sha
    assert file_hash(Path(record['parent_context']))==record['parent_context_sha256']
    for info in record['parent_checkpoints'].values():
        assert file_hash(Path(info['path']))==info['sha256']
    return record


def source_teacher(base,oldbase,cp,x,cfg,identity,noise_seed):
    path=base/'source_teacher_views.npz';meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        m=read_json(meta);assert m['identity']==identity and file_hash(path)==m['sha256']
        return load_npz(path)
    evidence=oldbase/'teacher/evidence.npz'
    assert file_hash(evidence)==read_json(evidence.with_suffix('.json'))['evidence_sha256']
    e=load_npz(evidence,('ids','logits','embedding'));teacher=oldbase/'teacher/best.pt'
    assert file_hash(teacher)==read_json(oldbase/'teacher/training.json')['best_sha256']
    assert file_hash(teacher)==read_json(evidence.with_suffix('.json'))['checkpoint_sha256']
    z=[take(e,cp,'logits')];h=[take(e,cp,'embedding')];q=[quality_signature(x)];del e
    for v,power in enumerate(cfg['noise_powers'][1:],1):
        view=noise_view(x,power,noise_seed+v)
        zv,hv=frozen_infer(teacher,view,z[0].shape[1],cfg)
        z.append(zv);h.append(hv);q.append(quality_signature(view))
    atomic_npz(path,ids=cp,logits=np.stack(z),embedding=np.stack(h),quality=np.stack(q))
    atomic_json(meta,dict(identity=identity,sha256=file_hash(path),teacher=str(teacher),teacher_sha256=file_hash(teacher),
        original_cp_sha256=array_hash(x),cp_ids_sha256=array_hash(cp),source_cp_only=True,noise_seed=noise_seed,
        frozen_model_state_unchanged=True,zero_view_bitwise_unchanged=np.array_equal(noise_view(x,0,noise_seed),x),target_labels_used=False))
    return load_npz(path)


def source_data(directory,previous,old,bundle,x,sy,cfg,identity,noise_seed):
    path=directory/'source_rank_data.npz';meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        m=read_json(meta);assert m['identity']==identity and file_hash(path)==m['sha256']
        return load_npz(path)
    prior=load_npz(previous/'source_reference.npz');np.testing.assert_array_equal(prior['ids'],bundle['ids'])
    cp=prior['ids'];cdan=[prior['logits'][SCORERS.index('student')]]
    checkpoint=old/'best.pt'
    assert file_hash(checkpoint)==read_json(old/'training.json')['best_sha256']
    for v,power in enumerate(cfg['noise_powers'][1:],1):
        z,_=frozen_infer(checkpoint,noise_view(x,power,noise_seed+v),cdan[0].shape[1],cfg);cdan.append(z)
    bankpath=old.parent.parent/'pseudo'/old.name/'bank.npz'
    assert file_hash(bankpath)==read_json(bankpath.with_suffix('.json'))['sha256']
    centers=load_npz(bankpath,('independent_centers',))['independent_centers']
    scorer=Path(cfg['scorer_root'])/directory.relative_to(Path(cfg['artifact_root']))/'heads/split_cdan/best.pt'
    zlist=[];features=[];scores=[];ranks=[]
    for v in range(len(cdan)):
        raw=teacher_features(bundle['embedding'][v],bundle['logits'][v],cdan[v],centers,bundle['quality'][v])
        z=adapter_logits(scorer,raw,cfg['device']);s=scores_from_logits(z)
        zlist.append(z);features.append(rank_features(raw,s));scores.append(s);ranks.append(true_ranks(s,sy))
    np.testing.assert_array_equal(zlist[0],prior['logits'][SCORERS.index('split_cdan')])
    data=dict(ids=cp,features=np.stack(features),scores=np.stack(scores),ranks=np.stack(ranks),logits=np.stack(zlist))
    atomic_npz(path,**data)
    atomic_json(meta,dict(identity=identity,sha256=file_hash(path),source_cp_only=True,target_labels_used=False,
        same_target_A_centers_as_query=True,zero_view_logits_bitwise_equal_to_v7=True,
        scorer_sha256=file_hash(scorer),student_sha256=file_hash(checkpoint),bank_sha256=file_hash(bankpath)))
    return data


def target_data(directory,scorer_dir,cfg,identity):
    path=directory/'target_features.npz';meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        m=read_json(meta);assert m['identity']==identity and file_hash(path)==m['sha256']
        return load_npz(path)
    prior=read_json(scorer_dir/'sealed.json')
    for name in ('target_features.npz','target_features.json'):
        assert file_hash(scorer_dir/name)==prior['hashes'][name]
    old=load_npz(scorer_dir/'target_features.npz');scorer=scorer_dir/'heads/split_cdan/best.pt'
    assert file_hash(scorer)==prior['head_checkpoints']['split_cdan']['sha256']
    z=adapter_logits(scorer,old['features'],cfg['device']);features=rank_features(old['features'],scores_from_logits(z))
    data=dict(ids=old['ids'],features=features,logits=z,student_logits=old['logits'])
    atomic_npz(path,**data)
    atomic_json(meta,dict(identity=identity,sha256=file_hash(path),scorer_sha256=file_hash(scorer),
        parent_features_sha256=file_hash(scorer_dir/'target_features.npz'),target_labels_used=False))
    return data


def event_records(scores,posteriors,coverages):
    s=np.asarray(scores,float)
    if s.ndim!=2 or not len(s) or not np.isfinite(s).all():
        raise ValueError('Finite original-U candidate scores required')
    for q in posteriors.values():
        if q.shape!=s.shape or not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(1),1):
            raise ValueError('Aligned posterior simplex required')
    return [dict(scorer='split_cdan',method=head+'_soft',nominal=nominal,budget=0,
        **threshold_record(weighted_quantile(s,q,min(1.,nominal*(1+1/len(s))))))
        for nominal in coverages for head,q in posteriors.items()]


def seal_context(directory,previous,features,checkpoints,batches,cfg,identity,dependencies,parent_record):
    if (directory/'sealed.json').exists():
        m=read_json(directory/'sealed.json');assert m['identity']==identity
        for name,sha in m['hashes'].items():
            assert file_hash(directory/name)==sha
        return
    qr=np.stack([softmax(adapter_logits(checkpoints[h],features['features'],cfg['device']).astype(float),axis=1) for h in HEADS])
    checked=0
    for batch,assigned in batches.items():
        oldpath=previous/'predictions'/f'{batch}.npz';prior=load_npz(oldpath)
        for key in ('ids','u','t'):
            np.testing.assert_array_equal(prior[key],assigned[key])
        ids,u,t=prior['ids'],prior['u'],prior['t'];pos=np.searchsorted(features['ids'],ids)
        np.testing.assert_array_equal(features['ids'][pos],ids)
        z=features['logits'][pos];student=features['student_logits'][pos]
        np.testing.assert_array_equal(z,prior['logits'][SCORERS.index('split_cdan')])
        np.testing.assert_array_equal(student,prior['logits'][0])
        scores=scores_from_logits(z);q=qr[:,pos]
        oldrecords=read_json(oldpath.with_suffix('.json'))['records']
        oldmasks=np.unpackbits(prior['packed_sets'],axis=2)[:,:,:z.shape[1]].astype(bool)
        selected=[i for i,r in enumerate(oldrecords) if r['scorer']=='split_cdan' or r['scorer']=='student' and r['method']=='sfcp_independent']
        records=[oldrecords[i] for i in selected];masks=[oldmasks[i] for i in selected];checked+=len(selected)
        post={h:rank_to_class(q[j,u],scores[u]) for j,h in enumerate(HEADS)}
        extra=event_records(scores[u],post,cfg['coverages']);records+=extra
        masks.extend(scores[t]<=decode_threshold(r) for r in extra)
        dest=directory/'predictions'/f'{batch}.npz'
        atomic_npz(dest,ids=ids,u=u,t=t,logits=z,student_logits=student,independent_logits=prior['independent_logits'],
            sfcp_labels=prior['sfcp_labels'],rank_posteriors=q,packed_sets=np.packbits(np.stack(masks),axis=2))
        atomic_json(dest.with_suffix('.json'),dict(records=records,target_labels_used=False))
    files=list((directory/'predictions').glob('*'))+[directory/'source_rank_data.npz',directory/'source_rank_data.json',
        directory/'target_features.npz',directory/'target_features.json']+list((directory/'heads').glob('*/training.json'))
    atomic_json(directory/'sealed.json',dict(identity=identity,hashes={str(p.relative_to(directory)):file_hash(p) for p in files},
        head_checkpoints={h:dict(path=str(p),sha256=file_hash(p)) for h,p in checkpoints.items()},dependencies=dependencies,
        parent_context=str(previous/'sealed.json'),parent_context_sha256=file_hash(previous/'sealed.json'),
        fixed_scorer_sha256=parent_record['parent_checkpoints']['split_cdan']['sha256'],
        legacy_working_points_bitwise_equal=checked,target_labels_used=False,target_U_T_inputs_used_for_training=False))


def run(cfg,predict_only=False):
    root=Path(cfg['artifact_root']);root.mkdir(parents=True,exist_ok=True)
    parent=Path(cfg['previous_root']);baseline=Path(cfg['baseline_root'])
    with (root/'run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);identity=snapshot(root,cfg)
        torch.set_num_threads(cfg['threads']);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        if not (root/'predictions_sealed.json').exists():
            parent_seals=read_json(parent/'predictions_sealed.json')['hashes']
            for di,dataset in enumerate(cfg['datasets']):
                atomic_json(root/'state.json',dict(status='input_loading',dataset=dataset))
                roles,a,batches,_,store=prepare_targets(dataset,cfg,root);del store
                cpids=np.unique(np.r_[roles['low']['cp'],roles['high']['cp']])
                cpstore=RowStore(Path(cfg['prepared_root'])/dataset/'iq.npy',cpids,
                    dict(cfg,loading=dict(cfg['loading'],mode='mmap')),dataset+' source Cp calibration only')
                cp_audit=read_json(parent/dataset/'source_inputs_verified.json')
                assert array_hash(cpids)==cp_audit['ids_sha256']
                assert array_hash(cpstore.read(cpids))==cp_audit['waveform_sha256']
                atomic_json(root/dataset/'source_inputs_verified.json',dict(**cp_audit,calibration_fitting_role_only=True))
                for seed in cfg['training_seeds']:
                    for source in cfg['sources']:
                        base=root/f'seed_{seed}'/dataset/source;base.mkdir(parents=True,exist_ok=True)
                        split=calibration_ids(roles[source],cfg,di,source);idpath=base/'calibration_ids.npz'
                        if idpath.exists():
                            oldids=load_npz(idpath)
                            for k,v in split.items():
                                np.testing.assert_array_equal(v,oldids[k])
                        else:
                            atomic_npz(idpath,**split)
                        cp=roles[source]['cp'];x=cpstore.read(cp);sy=source_labels(Path(cfg['prepared_root'])/dataset,cp)
                        noise_seed=cfg['calibration_split_seed']+900000+di*10000+1000*(source=='high')
                        oldbase=baseline/f'seed_{seed}'/dataset/source
                        atomic_json(root/'state.json',dict(status='source_Cp_views',dataset=dataset,training_seed=seed,source=source))
                        bundle=source_teacher(base,oldbase,cp,x,cfg,identity,noise_seed)
                        fit=np.searchsorted(cp,split['fit_ids']);val=np.searchsorted(cp,split['validation_ids'])
                        for target in cfg['targets']:
                            directory=base/target;directory.mkdir(parents=True,exist_ok=True)
                            previous=parent/directory.relative_to(root)
                            record=verify_parent(parent,previous,parent_seals)
                            data=source_data(directory,previous,oldbase/'cdan'/target,bundle,x,sy,cfg,identity,noise_seed)
                            features=target_data(directory,Path(cfg['scorer_root'])/directory.relative_to(root),cfg,identity)
                            ai=np.searchsorted(features['ids'],a[target]);np.testing.assert_array_equal(features['ids'][ai],a[target])
                            atomic_json(root/'state.json',dict(status='rank_calibrator_training',dataset=dataset,training_seed=seed,source=source,target=target))
                            checkpoints={}
                            for head in HEADS:
                                checkpoints[head]=train_rank(data['features'][:,fit],data['scores'][:,fit],data['ranks'][:,fit],data['logits'][:,fit],
                                    data['features'][:,val],data['scores'][:,val],data['ranks'][:,val],features['features'][ai],features['logits'][ai],
                                    cfg,directory/'heads'/head,identity,seed+cfg['head_seed_offset'],head)
                            deps={str(p):file_hash(p) for p in (idpath,base/'source_teacher_views.npz',base/'source_teacher_views.json')}
                            seal_context(directory,previous,features,checkpoints,batches[target],cfg,identity,deps,record)
                            log(f'Closed-set v8 sealed: {dataset}, seed={seed}, {source}->{target}')
                        del bundle,x
                del cpstore
            seals={str((d/'sealed.json').relative_to(root)):file_hash(d/'sealed.json') for *_,d in contexts(root,cfg)}
            atomic_json(root/'predictions_sealed.json',dict(identity=identity,hashes=seals,contexts=len(seals),target_labels_used=False,
                primary_method=cfg['primary_method'],source_role='Existing Cp labels used for calibration fitting only'))
            atomic_json(root/'state.json',dict(status='all_predictions_sealed',contexts=len(seals)))
        if not predict_only:
            from scripts.evaluate_rank_cdf_calibration import evaluate
            evaluate(root,cfg)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/rank_cdf_calibration.yaml')
    parser.add_argument('--predict-only',action='store_true');args=parser.parse_args();cfg=configuration(args.config)
    with threadpool_limits(limits=cfg['threads']):
        run(cfg,args.predict_only)


if __name__=='__main__':
    main()
