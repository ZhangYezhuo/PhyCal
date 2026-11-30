"""Array-only training boundaries: source supervision, plus A-only CDAN."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import math
from pathlib import Path
import time

import numpy as np
import torch
from scipy.special import logsumexp

from .cdan_sfcp import DomainDiscriminator, domain_loss
from .models import build_model
from .uda_initial import forward, load_model
from .source_training import state_hash
from .training import seed_all, save_checkpoint, rng_state, restore_rng
from .utils import atomic_json, file_hash, log, read_json


def infer_array(model, x, cfg):
    model.eval(); zs=[]; hs=[]
    with torch.inference_mode():
        for offset in range(0,len(x),cfg['inference_batch']):
            tensor=torch.from_numpy(np.array(x[offset:offset+cfg['inference_batch']],copy=True)).to(cfg['device'])
            z,h=forward(model,tensor);zs.append(z.cpu().numpy());hs.append(h.cpu().numpy())
    return np.concatenate(zs),np.concatenate(hs)


def train_arrays(source_x, source_y, validation_x, validation_y, cfg, out,
                 identity, training_seed, classes, initial=None, adaptation_x=None, role_record=None):
    """No target labels, U/T inputs, or global dataset handles are accepted."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True);meta=out/'training.json'
    if meta.exists() and read_json(meta).get('status')=='complete':
        record=read_json(meta)
        assert record['identity']==identity and record['training_seed']==training_seed
        assert file_hash(out/'best.pt')==record['best_sha256']
        return out/'best.pt'
    is_cdan=initial is not None
    if is_cdan and (adaptation_x is None or len(adaptation_x)<cfg['train_batch']):
        raise ValueError('Independent A adaptation pool required')
    seed_all(training_seed)
    model=load_model(initial,classes,cfg) if is_cdan else build_model('resnet18',classes,128).to(cfg['device'])
    initial_state=state_hash(model)
    domain=DomainDiscriminator(512,classes,cfg['domain_hidden']).to(cfg['device']) if is_cdan else None
    lr=cfg['adapt_learning_rate'] if is_cdan else cfg['learning_rate']
    parameters=[dict(params=model.parameters(),lr=lr)]
    if domain is not None:parameters.append(dict(params=domain.parameters(),lr=cfg['domain_learning_rate']))
    optimizer=torch.optim.AdamW(parameters,weight_decay=cfg['weight_decay'])
    scheduler=None if is_cdan else torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,
        patience=cfg['scheduler_patience'],min_lr=1e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['device'].startswith('cuda'))
    epochs=cfg['adapt_epochs'] if is_cdan else cfg['teacher_max_epochs']
    history=[];best=float('inf');reference=float('inf');bad=0;start_epoch=0
    steps=math.ceil(len(source_y)/cfg['train_batch']);started=time.monotonic()
    if (out/'last.pt').exists():
        saved=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert saved['identity']==identity
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        if domain is not None:domain.load_state_dict(saved['domain'])
        if scheduler is not None:scheduler.load_state_dict(saved['scheduler'])
        history=saved['history'];best=saved['best'];reference=saved['reference'];bad=saved['bad'];start_epoch=saved['epoch']
        initial_state=saved['initial_state'];restore_rng(saved['rng'])
    atomic_json(meta,dict(identity=identity,status='running',training_seed=training_seed,
        initialization='source_checkpoint' if is_cdan else 'independent_random_from_scratch',
        initial_state_sha256=initial_state,initial_checkpoint=str(initial) if is_cdan else None,
        initial_checkpoint_sha256=file_hash(Path(initial)) if is_cdan else None,
        source_only=not is_cdan,target_labels_used=False,target_U_T_inputs_used=False,
        source_samples=len(source_y),source_validation_samples=len(validation_y),
        adaptation_samples=len(adaptation_x) if is_cdan else 0,role_hashes=role_record))
    for ep in range(start_epoch,epochs):
        if not is_cdan and bad>=cfg['teacher_patience']:break
        model.train()
        if domain is not None:domain.train()
        order=np.random.default_rng((cfg['seed'] if is_cdan else training_seed)+ep).permutation(len(source_y))
        totals=dict(source_ce=0.,domain_loss=0.,domain_accuracy=0.);count=0;updates=0;overflows=0
        for batch_number,offset in enumerate(range(0,len(order),cfg['train_batch'])):
            ix=order[offset:offset+cfg['train_batch']]
            if len(ix)<2:continue
            xs=torch.from_numpy(np.array(source_x[ix],copy=True)).to(cfg['device'])
            ys=torch.from_numpy(np.asarray(source_y[ix],np.int64)).to(cfg['device'])
            optimizer.zero_grad(set_to_none=True)
            if is_cdan:
                ti=np.random.default_rng(cfg['seed']+ep*10000+offset).choice(len(adaptation_x),len(ix),False)
                xt=torch.from_numpy(np.array(adaptation_x[ti],copy=True)).to(cfg['device'])
                progress=(ep*steps+batch_number+1)/(epochs*steps)
                coefficient=2/(1+math.exp(-cfg['grl_gamma']*progress))-1
            with torch.autocast(device_type='cuda',enabled=cfg['device'].startswith('cuda')):
                z,h=forward(model,torch.cat((xs,xt)) if is_cdan else xs)
                ce=torch.nn.functional.cross_entropy(z[:len(ix)],ys)
            if is_cdan:
                with torch.autocast(device_type='cuda',enabled=False):dl,da=domain_loss(domain,h,z,len(ix),coefficient)
            else:dl=ce.new_tensor(0.);da=ce.new_tensor(0.)
            loss=ce+cfg['domain_weight']*dl
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite source/CDAN loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norms=torch.stack([torch.linalg.vector_norm(p.grad.detach().float())
                for group in optimizer.param_groups for p in group['params'] if p.grad is not None])
            finite=bool(torch.isfinite(norms).all())
            if finite:updates+=1
            else:overflows+=1
            scaler.step(optimizer);scaler.update()
            for key,value in [('source_ce',ce),('domain_loss',dl),('domain_accuracy',da)]:totals[key]+=float(value.detach())*len(ix)
            count+=len(ix)
        if updates==0:raise FloatingPointError('No finite optimizer steps')
        vz,_=infer_array(model,validation_x,cfg)
        nll=float((logsumexp(vz.astype(float),axis=1)-vz[np.arange(len(vz)),validation_y]).mean())
        if not np.isfinite(nll):raise FloatingPointError('Nonfinite source validation NLL')
        if scheduler is not None:scheduler.step(nll)
        if nll<best:
            best=nll;save_checkpoint(out/'best.pt',dict(model=model.state_dict(),epoch=ep+1,identity=identity,source_validation_nll=nll))
        if nll<reference-cfg['min_delta']:reference=nll;bad=0
        else:bad+=1
        rec=dict(epoch=ep+1,**{k:v/count for k,v in totals.items()},source_validation_nll=nll,
                 source_validation_accuracy=float((vz.argmax(1)==validation_y).mean()),finite_updates=updates,amp_overflows=overflows)
        history.append(rec)
        save_checkpoint(out/'last.pt',dict(identity=identity,model=model.state_dict(),domain=domain.state_dict() if domain is not None else None,
            optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),scheduler=scheduler.state_dict() if scheduler is not None else None,
            epoch=ep+1,history=history,best=best,reference=reference,bad=bad,rng=rng_state(),initial_state=initial_state))
        atomic_json(out/'history.json',history)
        log(f'{out}: epoch {ep+1}/{epochs}, source NLL={nll:.4f}, domain loss={rec["domain_loss"]:.4f}')
    record=read_json(meta);record.update(status='complete',best_sha256=file_hash(out/'best.pt'),history=history,
        best_source_validation_nll=best,selection='lowest_source_validation_NLL_only',epochs=len(history),
        seconds=time.monotonic()-started,stop_reason='fixed_three_epochs' if is_cdan else 'source_early_stopping_or_max_epochs')
    atomic_json(meta,record)
    del model,domain,optimizer,scaler;torch.cuda.empty_cache()
    return out/'best.pt'
