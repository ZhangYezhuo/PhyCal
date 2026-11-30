"""Independent source-CDF recalibration and source-only stopping for rank heads."""
import math

import numpy as np
import torch
from torch import nn

from .quality_adaptation import QualityTeacher
from .cdan_sfcp import DomainDiscriminator, domain_loss
from .rank_calibration import ordinal_loss, validation_metrics, view_slots
from .noise_calibration import normalize_features
from .unlabeled_cdf import estimate_cdf, threshold_from_cdf
from .uda_shift_baselines import threshold_record
from .training import seed_all, save_checkpoint, rng_state, restore_rng
from .utils import atomic_json, read_json, file_hash, log

HEADS=('six_source','six_split','four_source','four_split')
MODELS=tuple(name for h in HEADS for name in (h+'_30',h))
ROLE_NAMES=('fit_ids','selection_ids','calibration_ids','audit_ids')


def split_ids(cp,sizes,seed):
    cp=np.asarray(cp,np.int64)
    if cp.ndim!=1 or len(np.unique(cp))!=len(cp) or len(sizes)!=4 or min(sizes)<1 or sum(sizes)!=len(cp):
        raise ValueError('Unique source Cp and four positive exhaustive sizes required')
    order=np.random.default_rng(seed).permutation(np.sort(cp));bounds=np.r_[0,np.cumsum(sizes)]
    return {name:np.sort(order[bounds[j]:bounds[j+1]]) for j,name in enumerate(ROLE_NAMES)}


def calibration_records(scores,posteriors,reference,source_posteriors,coverages):
    """Only source calibration labels and unlabeled query scores enter this boundary."""
    if set(posteriors)!=set(MODELS) or set(source_posteriors)!=set(MODELS):
        raise ValueError('Declared budget30/final models required')
    records=[];estimates={}
    for name,q in posteriors.items():
        est=estimate_cdf(scores,q,reference,source_posteriors[name],not name.endswith('_30'))
        raw=np.clip(est['base'],0.,1.);raw[-1]=1.
        variants={name+'_raw':dict(grid=est['grid'],projected=raw,diagnostics={})}
        if not name.endswith('_30'):
            variants[name+'_residual']=dict(grid=est['grid'],projected=est['projected'],diagnostics=est['diagnostics'])
        estimates.update(variants)
        for method,estimate in variants.items():
            records.extend(dict(scorer='split_cdan',method=method,nominal=nominal,budget=0,
                **threshold_record(threshold_from_cdf(estimate,nominal,len(scores))),diagnostics=estimate['diagnostics'])
                for nominal in coverages)
    return records,estimates


def train_calibrator(fit_x,fit_scores,fit_ranks,fit_logits,val_x,val_scores,val_ranks,a_x,a_logits,
                     cfg,out,identity,seed,head):
    if head not in HEADS or fit_x.ndim!=3 or len(fit_x)!=6 or fit_scores.shape[:2]!=fit_x.shape[:2] or fit_ranks.shape!=fit_x.shape[:2]:
        raise ValueError('Declared head and aligned six source-fit views required')
    if fit_logits.shape!=fit_scores.shape or a_x.ndim!=2 or a_x.shape[1]!=fit_x.shape[-1] or a_logits.shape!=(len(a_x),fit_scores.shape[-1]):
        raise ValueError('Aligned fixed class evidence and independent A required')
    if len(a_x)<cfg['head_batch'] or not np.isfinite(a_x).all():
        raise ValueError('Finite independent A batch required')
    if not cfg['warmup_epochs']<cfg['budget_epoch']<=cfg['minimum_epochs']<=cfg['head_epochs'] or cfg['source_patience']<1:
        raise ValueError('Ordered warmup, budget, minimum and maximum epochs required')
    out.mkdir(parents=True,exist_ok=True);meta=out/'training.json'
    if meta.exists() and read_json(meta).get('status')=='complete':
        m=read_json(meta);assert m['identity']==identity
        assert file_hash(out/'best.pt')==m['best_sha256'] and file_hash(out/'budget30.pt')==m['budget_sha256']
        return out/'best.pt',out/'budget30.pt'
    seed_all(seed);legacy=head.startswith('four_');allowed=list(range(4 if legacy else 6))
    r=fit_x[allowed].reshape(-1,fit_x.shape[-1]);mean=r.mean(0);scale=np.maximum(r.std(0),.01)
    fx=normalize_features(fit_x,mean,scale,True);vx=normalize_features(val_x,mean,scale,True)
    ax=normalize_features(a_x,mean,scale,True);device=cfg['device'];classes=fit_scores.shape[-1]
    model=QualityTeacher(fx.shape[-1],classes,cfg['content_hidden'],cfg['quality_hidden'],True).to(device)
    disc=DomainDiscriminator(cfg['content_hidden'],classes,cfg['domain_hidden']).to(device)
    optimizer=torch.optim.AdamW([dict(params=model.parameters(),lr=cfg['head_learning_rate']),
        dict(params=disc.parameters(),lr=cfg['domain_learning_rate'])],weight_decay=cfg['head_weight_decay'])
    tx=torch.as_tensor(fx,device=device);ts=torch.as_tensor(np.sort(fit_scores,axis=2),device=device)
    ty=torch.as_tensor(fit_ranks,dtype=torch.long,device=device);tz=torch.as_tensor(fit_logits,dtype=torch.float32,device=device)
    ta=torch.as_tensor(ax,device=device);az=torch.as_tensor(a_logits,dtype=torch.float32,device=device)
    history=[];start=0;best=float('inf');patience_best=float('inf');bad=0;selected=None
    if (out/'last.pt').exists():
        saved=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert saved['identity']==identity
        model.load_state_dict(saved['model']);disc.load_state_dict(saved['discriminator']);optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng']);history=saved['history'];start=saved['epoch'];best=saved['best']
        patience_best=saved['patience_best'];bad=saved['bad'];selected=saved['selected_epoch']
    uses_a=head.endswith('_split')
    atomic_json(meta,dict(status='running',identity=identity,head=head,seed=seed,source_role='Cp_fit_and_selection_only',
        fit_base_frames=fit_x.shape[1],selection_base_frames=val_x.shape[1],allowed_view_indices=allowed,
        calibration_and_audit_labels_used_for_training=False,target_A_inputs_used=uses_a,target_U_T_inputs_used=False,target_labels_used=False))
    steps_per_epoch=6*math.ceil(fit_x.shape[1]/cfg['head_batch'])
    for ep in range(start,cfg['head_epochs']):
        if ep>=cfg['minimum_epochs'] and bad>=cfg['source_patience']:
            break
        active=ep>=cfg['warmup_epochs'];adapt=active and uses_a
        model.train();disc.train();rng=np.random.default_rng(seed+ep);arng=np.random.default_rng(seed+1000000+ep)
        totals=dict(ce=0.,rps=0.,domain=0.,domain_accuracy=0.);count=0;step=0
        for v in view_slots(6,legacy,seed+ep):
            order=rng.permutation(fit_x.shape[1])
            for offset in range(0,len(order),cfg['head_batch']):
                ix=torch.as_tensor(order[offset:offset+cfg['head_batch']],device=device);n=len(ix)
                if adapt:
                    ai=torch.as_tensor(arng.choice(len(a_x),n,replace=False),device=device)
                    z,content=model.with_content(torch.cat((tx[v,ix],ta[ai])))
                    progress=((ep-cfg['warmup_epochs'])*steps_per_epoch+step+1)/((cfg['head_epochs']-cfg['warmup_epochs'])*steps_per_epoch)
                    coefficient=2/(1+math.exp(-cfg['grl_gamma']*progress))-1
                    dl,da=domain_loss(disc,content,torch.cat((tz[v,ix],az[ai])),n,coefficient)
                else:
                    z=model(tx[v,ix]);dl=z.new_zeros(());da=z.new_zeros(())
                ce=nn.functional.cross_entropy(z[:n],ty[v,ix]);rps=ordinal_loss(z[:n],ts[v,ix],ty[v,ix])
                loss=(rps+cfg['rank_nll_weight']*ce if active else ce)+cfg['domain_weight']*dl
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite source calibration objective')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if any(not torch.isfinite(p.grad).all() for g in optimizer.param_groups for p in g['params'] if p.grad is not None):
                    raise FloatingPointError('Nonfinite source calibration gradient')
                optimizer.step();count+=n;step+=1
                for name,value in [('ce',ce),('rps',rps),('domain',dl),('domain_accuracy',da)]:
                    totals[name]+=float(value.detach())*n
        model.eval();vm=validation_metrics(model,vx,val_scores,val_ranks,allowed,device)
        objective=vm['rps']+cfg['rank_nll_weight']*vm['rank_nll']
        if not np.isfinite(objective):
            raise FloatingPointError('Nonfinite source selection objective')
        if active:
            if objective<best:
                best=objective;selected=ep+1
                save_checkpoint(out/'best.pt',dict(model=model.state_dict(),mean=mean,scale=scale,dimensions=fx.shape[-1],classes=classes,
                    content_hidden=cfg['content_hidden'],quality_hidden=cfg['quality_hidden'],split=True,identity=identity,epoch=ep+1))
            if objective<patience_best-cfg['source_min_delta']:
                patience_best=objective;bad=0
            else:
                bad+=1
        if ep+1==cfg['budget_epoch']:
            save_checkpoint(out/'budget30.pt',torch.load(out/'best.pt',map_location='cpu',weights_only=False))
        history.append(dict(epoch=ep+1,phase='risk_fitting' if active else 'warmup',source_updates=step,
            **{'training_'+k:v/count for k,v in totals.items()},**vm,selection_objective=objective,patience_counter=bad))
        save_checkpoint(out/'last.pt',dict(model=model.state_dict(),discriminator=disc.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(),
            history=history,epoch=ep+1,best=best,patience_best=patience_best,bad=bad,selected_epoch=selected,identity=identity))
        atomic_json(out/'history.json',history)
        if ep==0 or (ep+1)%20==0:
            log(f'{out}: epoch {ep+1}, source RPS={vm["rps"]:.4f}, NLL={vm["rank_nll"]:.4f}, patience={bad}')
    m=read_json(meta);m.update(status='complete',epochs=len(history),selected_epoch=selected,history=history,
        stop_reason='epoch_cap' if len(history)>=cfg['head_epochs'] else 'source_validation_plateau',
        best_sha256=file_hash(out/'best.pt'),budget_sha256=file_hash(out/'budget30.pt'),
        budget_selected_epoch=torch.load(out/'budget30.pt',map_location='cpu',weights_only=False)['epoch'])
    atomic_json(meta,m)
    del model,disc,optimizer,tx,ts,ty,tz,ta,az
    return out/'best.pt',out/'budget30.pt'
