"""Freeze the original RML22 roles and train its source-only backbones."""
from pathlib import Path

import numpy as np
import torch

from .models import build_model
from .source_training import train_source, select_snr_role
from .array_utils import select_ids
from .utils import atomic_json, atomic_npz, read_json, file_hash, fingerprint


def prepare(cfg,root):
    """Freeze every source role and every target cohort before ANY fitting."""
    prepared=Path(cfg['prepared_root']);all_roles={};manifests={}
    for di,dataset in enumerate(cfg['datasets']):
        di = cfg.get("dataset_seed_indices", {}).get(dataset, di)
        base=prepared/dataset;manifest=read_json(base/'manifest.json');manifests[dataset]=manifest
        for name,expected in manifest['files'].items():
            if fingerprint(base/name)!=expected:raise RuntimeError('Changed prepared data: '+dataset+'/'+name)
        with np.load(base/'metadata.npz') as f:snr=f['snrs']
        with np.load(base/'partitions.npz') as f:parts={k:f[k] for k in ('train','validation','cp','test')}
        roles={d:{k:select_snr_role(ids,snr,bounds) for k,ids in parts.items()} for d,bounds in cfg['domains'].items()}
        for role,cap in [('train',cfg['source_train_cap']),('validation',cfg['source_validation_cap'])]:
            count=min(cap,*[len(r[role]) for r in roles.values()])
            for si,d in enumerate(cfg['domains']):roles[d][role]=select_ids(roles[d][role],count,cfg['seed']+di*1000+si+len(role))
        for si,d in enumerate(cfg['domains']):roles[d]['cp']=select_ids(roles[d]['cp'],cfg['source_reference_size'],cfg['seed']+di*1000+si+100)
        for d in cfg['domains']:
            joined=np.concatenate(list(roles[d].values()));assert len(joined)==len(np.unique(joined))
            atomic_npz(root/dataset/'roles'/f'{d}.npz',**roles[d])
            for seed in cfg['seeds']:
                path=root/dataset/'batches'/d/f'{seed}.npz'
                ids=np.sort(np.random.default_rng(cfg['seed']+di*100000+seed+(0 if d=='low' else 10000)).choice(roles[d]['test'],cfg['batch_size'],replace=False))
                order=np.random.default_rng(cfg['seed']+seed+3000).permutation(len(ids))
                u,t=np.sort(order[:cfg['calibration_size']]),np.sort(order[cfg['calibration_size']:])
                assert np.isin(ids,roles[d]['test']).all() and not np.intersect1d(u,t).size
                if path.exists():
                    with np.load(path) as f:
                        for k,v in [('ids',ids),('u',u),('t',t)]:np.testing.assert_array_equal(v,f[k])
                else:atomic_npz(path,ids=ids,u=u,t=t)
        atomic_json(root/dataset/'roles.json',dict(classes=manifest['classes'],length=manifest['length'],bounds=cfg['domains'],
            counts={d:{k:len(v) for k,v in r.items()} for d,r in roles.items()},
            target_origin='Original test IDs fixed before training; uniform sampling once.'))
        all_roles[dataset]=roles
    files=list(root.glob('*/batches/*/*.npz'))+list(root.glob('*/roles/*.npz'))
    atomic_json(root/'assignments_sealed.json',dict(fixed_before_any_model_fitting=True,
        hashes={str(p.relative_to(root)):file_hash(p) for p in files}))
    return all_roles,manifests



def backbone(dataset,domain,roles,cfg,root,identity,classes):
    tc=dict(cfg,dataset=dataset)
    train_source(domain,roles,tc,root/dataset,identity,classes)
    path=root/dataset/'models'/domain/'best.pt'
    rec=dict(**read_json(path.with_name('training.json')),reused_source_only_checkpoint=False,path=str(path))
    atomic_json(root/dataset/domain/'backbone.json',rec)
    model=build_model('resnet18',classes,128).to(cfg['device'])
    state=torch.load(path,map_location=cfg['device'],weights_only=False)
    model.load_state_dict(state['model']);del state;model.eval().requires_grad_(False)
    return model,path,file_hash(path)
