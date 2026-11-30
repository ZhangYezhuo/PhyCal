"""Predeclared PseudoCal x DR factorial, followed by training seeds 43/44."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse
import hashlib
import pickle
import time
import fcntl
import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .unlabeled_cdf import SourceReference,scores_from_logits,posterior,mix_pairs,fit_pseudocal_temperature,estimate_cdf,threshold_from_cdf
from .uda_initial import infer,load_model,adapt,centroid_labels,weighted_source_thresholds
from .source_training import train_source,state_hash
from .unlabeled_calibration import mass_sets,weighted_quantile
from .scores import conformal_quantile
from .utils import load_config,read_json,atomic_json,atomic_npz,file_hash,digest,log,environment,fingerprint

METHODS=('raw_soft','pseudocal_soft','dr_raw','dr_pseudocal')
VARIANTS=('original','continued','coral')


def configuration(path='configs/uda_factorial.yaml'):
    extra=load_config(path);base=load_config(extra['base_config']);return dict(base,**extra)


def source_labels(prepared,ids):
    """Only source-role labels leave this IO boundary."""
    with np.load(Path(prepared)/'metadata.npz') as f:return f['labels'][ids].astype(np.int64)


def snapshot(cfg,root):
    files=[Path(__file__),Path('cpamc/unlabeled_cdf.py'),Path('configs/uda_factorial.yaml'),
           Path('configs/uda_initial.yaml'),Path('cpamc/uda_initial.py'),Path('cpamc/source_training.py'),
           Path('cpamc/models.py'),Path('cpamc/training.py'),Path('cpamc/scores.py')]
    implementation={str(p):file_hash(p) for p in files};identity=digest(dict(config=cfg,implementation=implementation))
    if (root/'protocol.json').exists():assert read_json(root/'protocol.json')['identity']==identity,'Changed protocol: new root required'
    parent=Path(cfg['parent_root']).resolve()
    assert read_json(parent/'state.json')['status']=='complete'
    for name,sha in read_json(parent/'assignments_sealed.json')['hashes'].items():assert file_hash(parent/name)==sha
    atomic_json(root/'protocol.json',dict(identity=identity,config=cfg,implementation=implementation,
        parent_protocol_sha256=file_hash(parent/'protocol.json'),environment=environment(),
        confirmation_rule='Fixed methods and all eight directions; numerical/implementation gates only, no T-label selection'))
    paths=[]
    for dataset in cfg['datasets']:
        for group in ('roles','batches','adaptation'):
            p=root/dataset/group;p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():p.symlink_to(parent/dataset/group,target_is_directory=True)
            paths.extend(p.rglob('*.npz'))
        prepared=Path(cfg['prepared_root'])/dataset
        for name,expected in read_json(prepared/'manifest.json')['files'].items():assert fingerprint(prepared/name)==expected
    atomic_json(root/'assignments_sealed.json',dict(parent_sha256=file_hash(parent/'assignments_sealed.json'),
        hashes={str(p.relative_to(root)):file_hash(p) for p in paths},fixed_before_new_fitting=True))
    return identity


def make_models(seed,dataset,roles,classes,cfg,root,identity):
    base=root/f'seed_{seed}'/dataset;paths={}
    iq=np.load(Path(cfg['prepared_root'])/dataset/'iq.npy',mmap_mode='r')
    parent=Path(cfg['parent_root'])/dataset
    for source in ('low','high'):
        if seed==42:
            initial=Path(read_json(parent/source/'initial.json')['path'])
            continued=parent/source/'continued/best.pt'
        else:
            tc=dict(cfg,training_seed=seed,dataset=dataset,domains=cfg['dataset_domains'][dataset])
            log(f'seed {seed} / {dataset} / {source}: training source backbone')
            train_source(source,roles,tc,base,digest(dict(protocol=identity,training_seed=seed)),classes)
            initial=base/'models'/source/'best.pt'
            role=roles[source]
            ty=source_labels(Path(cfg['prepared_root'])/dataset,role['train'])
            vy=source_labels(Path(cfg['prepared_root'])/dataset,role['validation'])
            continued=adapt(initial,iq,role['train'],ty,role['validation'],vy,np.array([],int),classes,
                tc,base/source/'continued',False)
        atomic_json(base/source/'initial.json',dict(path=str(initial),sha256=file_hash(initial),training_seed=seed,
                                                   source_only=True,reused=(seed==42)))
        for target in ('low','high'):
            if seed==42:aligned=parent/source/'coral'/target/'best.pt'
            else:
                with np.load(root/dataset/'adaptation'/f'{target}.npz') as f:aid=f['ids']
                aligned=adapt(initial,iq,role['train'],ty,role['validation'],vy,aid,classes,tc,
                    base/source/'coral'/target,True)
            for variant,p in [('original',initial),('continued',continued),('coral',aligned)]:paths[source,target,variant]=p
    return paths


def evidence(seed,dataset,source,target,variant,checkpoint,role,cfg,root):
    directory=root/f'seed_{seed}'/dataset/source/variant/target;directory.mkdir(parents=True,exist_ok=True)
    parent=Path(cfg['parent_root'])/dataset/source/variant/target
    if seed==42:
        path=parent/'evidence.npz';record=read_json(parent/'inference.json');fitids=np.array(record['iw_fit_ids'])
        assert record['checkpoint_sha256']==file_hash(checkpoint)
    else:
        fitids=np.sort(np.random.default_rng(cfg['seed']+13).choice(role['train'],1024,False))
        with np.load(root/dataset/'adaptation'/f'{target}.npz') as f:aid=f['ids']
        targets=np.unique(np.concatenate([np.load(root/dataset/'batches'/target/f'{s}.npz')['ids'] for s in cfg['seeds']]))
        ids=np.unique(np.r_[role['validation'],role['cp'],fitids,aid,targets])
        path=directory/'evidence.npz'
        if not path.exists():
            iq=np.load(Path(cfg['prepared_root'])/dataset/'iq.npy',mmap_mode='r')
            model=load_model(checkpoint,len(read_json(root/dataset/'roles_parent.json')['classes']),cfg)
            z,h=infer(model,iq,ids,cfg);del model;torch.cuda.empty_cache()
            atomic_npz(path,ids=ids,logits=z,embedding=h)
    with np.load(path) as f:result={k:f[k] for k in ('ids','logits','embedding')}
    atomic_json(directory/'evidence.json',dict(path=str(path.resolve()),sha256=file_hash(path),checkpoint=str(checkpoint.resolve()),
        checkpoint_sha256=file_hash(checkpoint),iw_fit_ids=fitids.tolist(),reused=(seed==42)))
    return result,fitids,directory


def nuisances(dataset,source,target,variant,checkpoint,e,fitids,role,cfg,directory):
    meta=directory/'nuisance.json'
    if meta.exists():
        record=read_json(meta)
        for name,sha in record['files'].items():assert file_hash(directory/name)==sha
        with np.load(directory/'nuisance.npz') as f:data={k:f[k] for k in f.files}
        return record,data
    idx=lambda ids:np.searchsorted(e['ids'],ids)
    with np.load(Path(cfg['artifact_root'])/dataset/'adaptation'/f'{target}.npz') as f:aid=f['ids']
    az=e['logits'][idx(aid)];ah=e['embedding'][idx(aid)]
    mixseed=cfg['mix_seed']+cfg['datasets'].index(dataset)*1000+(0 if target=='low' else 100)
    left,right,pseudo=mix_pairs(aid,az,mixseed)
    iq=np.load(Path(cfg['prepared_root'])/dataset/'iq.npy',mmap_mode='r')
    if len(left):
        model=load_model(checkpoint,az.shape[1],cfg);before=state_hash(model)
        raw=np.asarray(iq[aid])
        mixed=np.float32(cfg['mix_ratio'])*raw[left]+np.float32(1-cfg['mix_ratio'])*raw[right]
        mz,_=infer(model,mixed,np.arange(len(mixed)),cfg)
        assert before==state_hash(model)
        del model;torch.cuda.empty_cache()
    else:mz=np.empty((0,az.shape[1]),np.float32)
    temp=fit_pseudocal_temperature(mz,pseudo,cfg)
    x=np.r_[e['embedding'][idx(fitids)],ah]
    scale=StandardScaler().fit(x)
    classifier=LogisticRegression(C=cfg['iw_regularization'],solver=cfg['density_solver'],
        max_iter=cfg['density_max_iterations'],class_weight='balanced',random_state=cfg['seed'])
    classifier.fit(scale.transform(x),np.r_[np.zeros(len(fitids)),np.ones(len(aid))])
    assert classifier.n_iter_.max()<cfg['density_max_iterations'],'Domain classifier did not converge'
    prob=classifier.predict_proba(scale.transform(e['embedding']))[:,1]
    weights=np.clip(prob/np.maximum(1-prob,1e-12),cfg['iw_min_weight'],cfg['iw_max_weight'])
    csidx=idx(role['cp']);csweights=weights[csidx]
    data=dict(source_ids=role['cp'],source_scores=scores_from_logits(e['logits'][csidx]),source_weights=csweights,
        source_labels=source_labels(Path(cfg['prepared_root'])/dataset,role['cp']),
        source_logits=e['logits'][csidx],all_weights=weights,
        mix_left_ids=aid[left],mix_right_ids=aid[right],mixed_logits=mz,mixed_pseudo_labels=pseudo)
    atomic_npz(directory/'nuisance.npz',**data)
    with (directory/'domain_classifier.pkl').open('wb') as handle:pickle.dump((scale,classifier),handle)
    record=dict(pseudocal=temp,mixed_pairs=len(left),mix_seed=mixseed,domain_iterations=int(classifier.n_iter_.max()),
        domain_converged=True,source_effective_size=float(csweights.sum()**2/np.square(csweights).sum()),
        clipped_source_weight_fraction=float((csweights>=cfg['iw_max_weight']).mean()),
        checkpoint_sha256=file_hash(checkpoint),model_state_unchanged=True,target_labels_used=False,
        files={p.name:file_hash(p) for p in (directory/'nuisance.npz',directory/'domain_classifier.pkl')})
    atomic_json(meta,record)
    return record,data


def predict_batch(e,original,source_data,nuisance,batch,cfg,source_temperature,path):
    ids,u,t=batch['ids'],batch['u'],batch['t'];ix=np.searchsorted(e['ids'],ids)
    z=e['logits'][ix];scores=scores_from_logits(z);p=posterior(z)
    ref=SourceReference(source_data['source_ids'],source_data['source_scores'],source_data['source_labels'],source_data['source_weights'])
    q_sources=[posterior(source_data['source_logits'])];q_targets=[p[u]]
    available=nuisance['pseudocal']['available']
    if available:
        temperature=nuisance['pseudocal']['temperature']
        q_sources.append(posterior(source_data['source_logits'],temperature));q_targets.append(posterior(z[u],temperature))
    estimates={};cdf_diag={}
    for method,qi,correct in [('raw_soft',0,False),('pseudocal_soft',1,False),('dr_raw',0,True),('dr_pseudocal',1,True)]:
        if qi>=len(q_sources):continue
        f=estimate_cdf(scores[u],q_targets[qi],ref,q_sources[qi],correct)
        estimates[method]=f;cdf_diag[method]=f['diagnostics']
    # SFCP shared-feature baseline retains original pre-adaptation teacher.
    oids,oz,oh=original['ids'],original['logits'],original['embedding']
    with np.load(Path(cfg['artifact_root'])/batch['dataset']/'adaptation'/f'{batch['target']}.npz') as f:aid=f['ids']
    oi=lambda v:np.searchsorted(oids,v)
    pseudo=centroid_labels(oh[oi(aid)],posterior(oz[oi(aid)]),oh[oi(ids)])
    qt=posterior(z,source_temperature)
    source_actual=ref.scores[np.arange(len(ref.labels)),ref.labels]
    records=[];masks=[]
    for nominal in cfg['coverages']:
        for method,f in estimates.items():
            threshold=threshold_from_cdf(f,nominal,len(u))
            records.append(dict(method=method,nominal=nominal,budget=0,threshold=threshold))
            masks.append(scores[t]<=threshold)
        baselines=dict(source_lac=conformal_quantile(source_actual,1-nominal),
            source_temp_soft=weighted_quantile(scores[u],qt[u],min(1.,nominal*(1+1/len(u)))),
            sfcp_shared_features=conformal_quantile(scores[u,pseudo[u]],1-nominal),
            iw_source=weighted_source_thresholds(source_actual,ref.weights,source_data['all_weights'][ix[t]],nominal))
        for method,threshold in baselines.items():
            records.append(dict(method=method,nominal=nominal,budget=0,
                threshold=float(np.mean(threshold)) if np.isfinite(threshold).all() else None,
                infinite_threshold_count=int((~np.isfinite(threshold)).sum())))
            masks.append(scores[t]<=np.asarray(threshold)[...,None] if np.ndim(threshold) else scores[t]<=threshold)
        records.append(dict(method='mass',nominal=nominal,budget=0,threshold=None));masks.append(mass_sets(p[t],nominal))
    atomic_npz(path,ids=ids,u=u,t=t,logits=z,posterior_U_raw=q_targets[0],
        posterior_U_pseudocal=q_targets[1] if available else np.empty((0,z.shape[1])),
        packed_sets=np.packbits(np.stack(masks),axis=2))
    methods=list(estimates)
    atomic_npz(path.parent.parent/'cdfs'/path.name,grid=estimates['raw_soft']['grid'],methods=np.array(methods),
        base=np.stack([estimates[m]['base'] for m in methods]),residual=np.stack([estimates[m]['residual'] for m in methods]),
        raw=np.stack([estimates[m]['raw'] for m in methods]),projected=np.stack([estimates[m]['projected'] for m in methods]))
    atomic_json(path.with_suffix('.json'),dict(records=records,cdf_diagnostics=cdf_diag,target_labels_used=False,
        unavailable_methods=[] if available else ['pseudocal_soft','dr_pseudocal']))
    return records,np.stack(masks)


def context(seed,dataset,source,target,variant,checkpoint,role,original,cfg,root):
    directory=root/f'seed_{seed}'/dataset/source/variant/target
    if (directory/'sealed.json').exists():
        seal=read_json(directory/'sealed.json')
        for name,sha in seal['hashes'].items():assert file_hash(directory/name)==sha
        with np.load(read_json(directory/'evidence.json')['path']) as f:e={k:f[k] for k in ('ids','logits','embedding')}
        return e,seal['pseudocal_available']
    e,fitids,directory=evidence(seed,dataset,source,target,variant,checkpoint,role,cfg,root)
    if variant=='original':original=e
    nuisance,data=nuisances(dataset,source,target,variant,checkpoint,e,fitids,role,cfg,directory)
    vidx=np.searchsorted(e['ids'],role['validation']);vy=source_labels(Path(cfg['prepared_root'])/dataset,role['validation'])
    vz=e['logits'][vidx]
    losses=[float((logsumexp(vz.astype(float)/temp,axis=1)-vz[np.arange(len(vy)),vy]/temp).mean()) for temp in cfg['temperatures']]
    source_temp=cfg['temperatures'][int(np.argmin(losses))]
    mismatches=0;waveform_hashes={}
    iq=np.load(Path(cfg['prepared_root'])/dataset/'iq.npy',mmap_mode='r')
    for batch_seed in cfg['seeds']:
        with np.load(root/dataset/'batches'/target/f'{batch_seed}.npz') as f:batch={k:f[k] for k in ('ids','u','t')}
        batch.update(dataset=dataset,target=target)
        path=directory/'predictions'/f'{batch_seed}.npz'
        records,masks=predict_batch(e,original,data,nuisance,batch,cfg,source_temp,path)
        waveform_hashes[str(batch_seed)]=hashlib.sha256(np.asarray(iq[batch['ids']]).tobytes()).hexdigest()
        if seed==42:
            parent=Path(cfg['parent_root'])/dataset/source/variant/target/'predictions'/f'{batch_seed}.npz'
            with np.load(parent) as f:old=np.unpackbits(f['packed_sets'],axis=2)[:,:,:e['logits'].shape[1]].astype(bool)
            oldrec=read_json(parent.with_suffix('.json'))['records']
            for nominal in cfg['coverages']:
                a=next(i for i,r in enumerate(records) if r['method']=='raw_soft' and r['nominal']==nominal)
                b=next(i for i,r in enumerate(oldrec) if r['method']=='posterior_soft' and r['nominal']==nominal)
                mismatches+=int(np.count_nonzero(masks[a]!=old[b]))
    assert mismatches==0,'Raw soft CDF differs from the parent baseline'
    assert file_hash(checkpoint)==nuisance['checkpoint_sha256']
    paths=[p for p in directory.rglob('*') if p.is_file() and p.name!='sealed.json']
    atomic_json(directory/'sealed.json',dict(hashes={str(p.relative_to(directory)):file_hash(p) for p in paths},
        pseudocal_available=nuisance['pseudocal']['available'],baseline_mask_mismatches=mismatches,
        input_waveform_hashes=waveform_hashes,target_labels_used=False))
    log(f'completed seed={seed} {dataset} {source}->{target} {variant}; T_A={nuisance["pseudocal"]["temperature"]}')
    return e,nuisance['pseudocal']['available']


def run(cfg):
    root=Path(cfg['artifact_root']);root.mkdir(parents=True,exist_ok=True)
    identity=snapshot(cfg,root)
    with (root/'run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(cfg['threads']);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        for seed in cfg['training_seeds']:
            availability=[]
            for dataset in cfg['datasets']:
                parent=Path(cfg['parent_root'])/dataset
                atomic_json(root/dataset/'roles_parent.json',read_json(parent/'roles.json'))
                roles={}
                for source in ('low','high'):
                    with np.load(root/dataset/'roles'/f'{source}.npz') as f:roles[source]={k:f[k] for k in f.files}
                classes=len(read_json(parent/'roles.json')['classes'])
                atomic_json(root/'state.json',dict(status='training_or_reusing',training_seed=seed,dataset=dataset))
                paths=make_models(seed,dataset,roles,classes,cfg,root,identity)
                for source in ('low','high'):
                    for target in ('low','high'):
                        original=None
                        for variant in VARIANTS:
                            atomic_json(root/'state.json',dict(status='calibrating',training_seed=seed,dataset=dataset,source=source,target=target,variant=variant))
                            e,ok=context(seed,dataset,source,target,variant,paths[source,target,variant],roles[source],original,cfg,root)
                            if variant=='original':original=e
                            availability.append(ok)
            atomic_json(root/f'seed_{seed}/predictions_sealed.json',dict(complete=True,contexts=len(availability),all_pseudocal_available=all(availability),target_labels_used=False))
            if seed==42:
                gate=dict(passed=all(availability),contexts=len(availability),unit_tests='tests/test_unlabeled_cdf.py',
                    numerical_gate_only=True,target_evaluation_labels_used=False,fixed_confirmation_methods=list(METHODS))
                atomic_json(root/'phase1_gate.json',gate)
                if not gate['passed']:
                    atomic_json(root/'state.json',dict(status='phase1_numerical_blocked'));return root
        atomic_json(root/'state.json',dict(status='all_predictions_sealed',training_seeds=cfg['training_seeds']))
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--config',default='configs/uda_factorial.yaml')
    cfg=configuration(parser.parse_args().config)
    with threadpool_limits(limits=cfg['threads']):print(run(cfg))
