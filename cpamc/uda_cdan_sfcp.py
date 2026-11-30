"""Stage two: CDAN with source-only independent-feature SFCP-AMC."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .cdan_sfcp import METHODS, prototype_labels, calibrate
from .cdan_training import infer_array, train_arrays
from .loading import RowStore
from .uda_initial import load_model,centroid_labels
from .uda_factorial import source_labels
from .uda_shift_baselines import decode_threshold
from .source_training import state_hash
from .array_utils import array_hash
from .utils import atomic_json,atomic_npz,digest,environment,file_hash,fingerprint,load_config,log,read_json

VARIANTS=('original','continued','coral','cdan')


def contexts(root,cfg):
    for seed in cfg['training_seeds']:
        for dataset in cfg['datasets']:
            for source in ('low','high'):
                for target in ('low','high'):
                    for variant in VARIANTS:
                        yield seed,dataset,source,target,variant,root/f'seed_{seed}'/dataset/source/variant/target


def configuration(path='configs/uda_cdan_sfcp.yaml'):
    extra=load_config(path)
    previous=read_json(Path(extra['parent_root'])/'protocol.json')['config']
    return dict(previous,**extra)


def snapshot(root,cfg):
    assert tuple(cfg['methods'])==METHODS
    parent=Path(cfg['parent_root'])
    assert read_json(parent/'state.json')['status']=='complete'
    for name,h in read_json(parent/'assignments_sealed.json')['hashes'].items():assert file_hash(parent/name)==h
    paths=['cpamc/cdan_sfcp.py','cpamc/cdan_training.py','cpamc/uda_cdan_sfcp.py',
           'configs/uda_cdan_sfcp.yaml','tests/test_cdan_sfcp.py','cpamc/models.py',
           'cpamc/loading.py','cpamc/training.py','cpamc/unlabeled_cdf.py','cpamc/shift_calibrators.py',
           'cpamc/scores.py','cpamc/uda_initial.py','cpamc/uda_shift_baselines.py']
    implementation={p:file_hash(Path(p)) for p in paths}
    identity=digest(dict(config=cfg,implementation=implementation))
    if (root/'protocol.json').exists():assert read_json(root/'protocol.json')['identity']==identity,'Changed protocol: use a new root'
    else:
        atomic_json(root/'protocol.json',dict(identity=identity,config=cfg,implementation=implementation,environment=environment(),
            parent_protocol_sha256=file_hash(Path(cfg['parent_root'])/'protocol.json'),
            input_audit_protocol_sha256=file_hash(Path(cfg['input_audit_root'])/'protocol.json'),
            teacher='Independent initialization of ResNet18, source-only labels and source-validation selection; A only fits prototypes',
            cdan='Detached probability outer product, standard CDAN without E, feature GRL, fixed three epochs',
            calibration_methods_fixed_before_target_label_evaluation=list(METHODS),target_labels_used=False))
    return identity


def load_npz(path,keys=None):
    with np.load(path) as f:return {k:f[k] for k in (f.files if keys is None else keys)}


def parent_evidence(old):
    meta=read_json(old/'evidence.json')
    assert file_hash(Path(meta['path']))==meta['sha256']
    assert file_hash(Path(meta['checkpoint']))==meta['checkpoint_sha256']
    return load_npz(meta['path'],('ids','logits','embedding')),meta


def take(e,ids,key):
    positions=np.searchsorted(e['ids'],ids)
    if (positions>=len(e['ids'])).any() or not np.array_equal(e['ids'][positions],ids):raise ValueError('Evidence IDs missing')
    return e[key][positions]


def prepare_dataset(dataset,cfg,root):
    parent=Path(cfg['parent_root']);base=parent/dataset;prepared=Path(cfg['prepared_root'])/dataset
    manifest=read_json(prepared/'manifest.json')
    for name,expected in manifest['files'].items():assert fingerprint(prepared/name)==expected
    if dataset=='migou_mod':assert fingerprint(Path(cfg['migou_input']))==manifest['input_fingerprint']
    roles={d:load_npz(base/'roles'/f'{d}.npz') for d in ('low','high')}
    adaptation={d:load_npz(base/'adaptation'/f'{d}.npz')['ids'] for d in ('low','high')}
    batches={d:{b:load_npz(base/'batches'/d/f'{b}.npz',('ids','u','t')) for b in cfg['seeds']} for d in ('low','high')}
    ids=[];assignments={}
    for d in ('low','high'):
        r=roles[d];joined=np.concatenate(list(r.values()));assert len(np.unique(joined))==len(joined)
        ids.extend([r[k] for k in ('train','validation','cp')]);ids.append(adaptation[d])
        assert np.isin(adaptation[d],r['test']).all()
        for b,batch in batches[d].items():
            v,u,t=batch['ids'],batch['u'],batch['t']
            assert len(np.unique(v))==len(v) and np.isin(v,r['test']).all()
            assert len(u)==1024 and len(t)==3072 and not np.intersect1d(u,t).size
            assert not np.intersect1d(adaptation[d],v).size
            ids.append(v)
        for group in ('roles','adaptation','batches'):
            dest=root/dataset/group;dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():dest.symlink_to((base/group).resolve(),target_is_directory=True)
    store=RowStore(prepared/'iq.npy',np.unique(np.concatenate(ids)),cfg,dataset+' fixed roles (training receives source/A arrays only)')
    prior=read_json(Path(cfg['input_audit_root'])/'inputs_verified.json')
    for d in ('low','high'):
        for b,batch in batches[d].items():
            h=hashlib.sha256(store.read(batch['ids']).tobytes()).hexdigest()
            assert h==prior['waveform_hashes'][f'{dataset}/{d}/{b}']
            assignments[f'{d}/{b}']=dict(ids_sha256=array_hash(batch['ids']),u_sha256=array_hash(batch['u']),t_sha256=array_hash(batch['t']),waveform_sha256=h)
    atomic_json(root/dataset/'inputs_verified.json',dict(assignments=assignments,store=store.audit,
        source_role_hashes={d:{k:array_hash(v) for k,v in role.items()} for d,role in roles.items()},
        adaptation_hashes={d:array_hash(v) for d,v in adaptation.items()},
        parent_assignments_sha256=file_hash(parent/'assignments_sealed.json'),target_labels_used=False))
    return roles,adaptation,batches,store,len(manifest['classes'])


def extract(checkpoint,store,ids,classes,cfg,path):
    if path.exists() and path.with_suffix('.json').exists():
        meta=read_json(path.with_suffix('.json'))
        assert meta['checkpoint_sha256']==file_hash(checkpoint) and meta['evidence_sha256']==file_hash(path)
        return load_npz(path,('ids','logits','embedding'))
    model=load_model(checkpoint,classes,cfg);before=state_hash(model)
    z,h=infer_array(model,store.read(ids),cfg)
    assert before==state_hash(model)
    atomic_npz(path,ids=ids,logits=z,embedding=h)
    atomic_json(path.with_suffix('.json'),dict(checkpoint=str(checkpoint.resolve()),checkpoint_sha256=file_hash(checkpoint),
        evidence_sha256=file_hash(path),inference_model_state_unchanged=True,model_state_sha256=before,target_labels_used=False))
    del model;torch.cuda.empty_cache()
    return dict(ids=ids,logits=z,embedding=h)


def pseudobank(teacher,original,aid,path,teacher_checkpoint,original_meta):
    if path.exists() and path.with_suffix('.json').exists():
        meta=read_json(path.with_suffix('.json'));assert file_hash(path)==meta['sha256']
        return load_npz(path)
    ids=original['ids'];az=take(original,aid,'logits')
    _,sc=prototype_labels(take(original,aid,'embedding'),az,original['embedding'])
    shared=centroid_labels(take(original,aid,'embedding'),softmax(az.astype(float),axis=1),original['embedding'])
    independent,ic=prototype_labels(take(teacher,aid,'embedding'),az,take(teacher,ids,'embedding'))
    tz=take(teacher,ids,'logits')
    data=dict(ids=ids,sfcp_shared_features=shared,sfcp_independent=independent,
              independent_argmax=tz.argmax(1),teacher_logits=tz,shared_centers=sc,independent_centers=ic)
    atomic_npz(path,**data)
    atomic_json(path.with_suffix('.json'),dict(sha256=file_hash(path),teacher_checkpoint_sha256=file_hash(teacher_checkpoint),
        original_source_checkpoint_sha256=original_meta['checkpoint_sha256'],centroid_ids_sha256=array_hash(aid),
        generated_before_new_cdan_training=True,A_only_centroid_fit=True,target_labels_used=False))
    return data


def cdan_source_data(e,old,role,aid,cfg):
    meta=read_json(old/'evidence.json');fitids=np.asarray(meta['iw_fit_ids'],np.int64)
    hf=take(e,fitids,'embedding');ha=take(e,aid,'embedding')
    x=np.r_[hf,ha];scale=StandardScaler().fit(x)
    clf=LogisticRegression(C=cfg['iw_regularization'],solver='liblinear',max_iter=1000,
        class_weight='balanced',random_state=cfg['seed'])
    clf.fit(scale.transform(x),np.r_[np.zeros(len(hf)),np.ones(len(ha))])
    assert clf.n_iter_.max()<1000,'Domain-ratio classifier did not converge'
    p=clf.predict_proba(scale.transform(take(e,role['cp'],'embedding')))[:,1]
    weights=np.clip(p/np.maximum(1-p,1e-12),.001,cfg['iw_max_weight'])
    return dict(source_ids=role['cp'],source_logits=take(e,role['cp'],'logits'),source_weights=weights)


def predict_context(directory,e,source_data,source_y,pseudo,batches,cfg,old,checkpoints):
    if (directory/'sealed.json').exists():
        for name,h in read_json(directory/'sealed.json')['hashes'].items():assert file_hash(directory/name)==h
        return
    baseline_checks=0
    for batch_seed,batch in batches.items():
        ids,u,t=batch['ids'],batch['u'],batch['t'];z=take(e,ids,'logits')
        labels={m:take(pseudo,ids[u],m) for m in ('sfcp_shared_features','sfcp_independent','independent_argmax')}
        records,cdf=calibrate(source_data['source_ids'],source_data['source_logits'],source_y,
            source_data['source_weights'],z[u],labels,cfg['coverages'])
        from .unlabeled_cdf import scores_from_logits
        scores=scores_from_logits(z[t]);masks=np.stack([scores<=decode_threshold(r) for r in records])
        if old is not None:
            op=old/'predictions'/f'{batch_seed}.npz'
            previous=load_npz(op,('packed_sets',));orecs=read_json(op.with_suffix('.json'))['records']
            om=np.unpackbits(previous['packed_sets'],axis=2)[:,:,:z.shape[1]].astype(bool)
            for i,r in enumerate(records):
                if r['method'] not in ('source_lac','raw_soft','dr_raw','sfcp_shared_features'):continue
                j=next(j for j,v in enumerate(orecs) if v['method']==r['method'] and v['nominal']==r['nominal'])
                np.testing.assert_array_equal(masks[i],om[j]);baseline_checks+=1
        p=directory/'predictions'/f'{batch_seed}.npz'
        atomic_npz(p,ids=ids,u=u,t=t,logits=z,teacher_logits=take(pseudo,ids,'teacher_logits'),
            packed_sets=np.packbits(masks,axis=2),
            **{'pseudo_U_'+m:v for m,v in labels.items()})
        atomic_npz(directory/'cdfs'/f'{batch_seed}.npz',**{k:v for k,v in cdf.items() if k!='dr_diagnostics'})
        atomic_json(p.with_suffix('.json'),dict(records=records,dr_diagnostics=cdf['dr_diagnostics'],target_labels_used=False))
    files=[p for sub in ('predictions','cdfs') for p in (directory/sub).glob('*')]
    atomic_json(directory/'sealed.json',dict(hashes={str(p.relative_to(directory)):file_hash(p) for p in files},
        checkpoints=checkpoints,pseudobank_sha256=file_hash(directory.parent.parent/'pseudo'/directory.name/'bank.npz'),
        parent_baseline_working_points_exact=baseline_checks,target_labels_used=False))


def run(cfg):
    root=Path(cfg['artifact_root']);root.mkdir(parents=True,exist_ok=True)
    parent=Path(cfg['parent_root']);global_seals={};completed=0
    with (root/'run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=snapshot(root,cfg)
        torch.set_num_threads(cfg['threads']);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        for dataset in cfg['datasets']:
            roles,adaptation,batches,store,classes=prepare_dataset(dataset,cfg,root)
            for seed in cfg['training_seeds']:
                for source in ('low','high'):
                    role=roles[source];base=root/f'seed_{seed}'/dataset/source
                    x=store.read(role['train']);vx=store.read(role['validation'])
                    sy=source_labels(Path(cfg['prepared_root'])/dataset,role['train'])
                    vy=source_labels(Path(cfg['prepared_root'])/dataset,role['validation'])
                    cy=source_labels(Path(cfg['prepared_root'])/dataset,role['cp'])
                    hashes={k:array_hash(role[k]) for k in ('train','validation','cp')}
                    atomic_json(root/'state.json',dict(status='teacher_training',dataset=dataset,training_seed=seed,source=source))
                    checkpoint=train_arrays(x,sy,vx,vy,cfg,base/'teacher',identity,seed+cfg['teacher_seed_offset'],classes,role_record=hashes)
                    originals={};pseudos={}
                    for target in ('low','high'):
                        originals[target],meta=parent_evidence(parent/f'seed_{seed}'/dataset/source/'original'/target)
                    teacher_ids=np.unique(np.r_[originals['low']['ids'],originals['high']['ids']])
                    teacher=extract(checkpoint,store,teacher_ids,classes,cfg,base/'teacher/evidence.npz')
                    for target in ('low','high'):
                        old=parent/f'seed_{seed}'/dataset/source/'original'/target
                        pseudos[target]=pseudobank(teacher,originals[target],adaptation[target],base/'pseudo'/target/'bank.npz',checkpoint,read_json(old/'evidence.json'))
                    for target in ('low','high'):
                        oldbase=parent/f'seed_{seed}'/dataset/source
                        initial=Path(read_json(oldbase/'original'/target/'evidence.json')['checkpoint'])
                        atomic_json(root/'state.json',dict(status='cdan_training',dataset=dataset,training_seed=seed,source=source,target=target))
                        cdan=train_arrays(x,sy,vx,vy,cfg,base/'cdan'/target,identity,seed,classes,initial,
                            store.read(adaptation[target]),dict(**hashes,A=array_hash(adaptation[target])))
                        for variant in VARIANTS:
                            directory=base/variant/target;directory.mkdir(parents=True,exist_ok=True)
                            old=oldbase/variant/target if variant!='cdan' else None
                            if variant=='cdan':
                                e=extract(cdan,store,originals[target]['ids'],classes,cfg,directory/'evidence.npz')
                                data=cdan_source_data(e,oldbase/'original'/target,role,adaptation[target],cfg)
                                atomic_npz(directory/'source_reference.npz',**data)
                                model_path=cdan
                            else:
                                e,meta=parent_evidence(old);data=load_npz(old/'nuisance.npz',('source_ids','source_logits','source_weights'))
                                model_path=Path(meta['checkpoint'])
                            np.testing.assert_array_equal(data['source_ids'],role['cp'])
                            checkpoints=dict(student=str(model_path.resolve()),student_sha256=file_hash(model_path),
                                teacher=str(checkpoint.resolve()),teacher_sha256=file_hash(checkpoint))
                            predict_context(directory,e,data,cy,pseudos[target],batches[target],cfg,old,checkpoints)
                            global_seals[str((directory/'sealed.json').relative_to(root))]=file_hash(directory/'sealed.json')
                            completed+=len(cfg['seeds'])
                            atomic_json(root/'state.json',dict(status='predicting',completed_batches=completed,total_batches=960))
                            log(f'v4 sealed {completed}/960: seed{seed} {dataset} {source}->{target} {variant}')
            del store
        atomic_json(root/'predictions_sealed.json',dict(hashes=global_seals,model_batches=completed,target_labels_used=False))
        atomic_json(root/'state.json',dict(status='all_predictions_sealed',model_batches=completed))
    return root


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--config',default='configs/uda_cdan_sfcp.yaml')
    cfg=configuration(p.parse_args().config)
    with threadpool_limits(limits=cfg['threads']):print(run(cfg))
