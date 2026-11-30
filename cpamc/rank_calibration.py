"""Proper per-frame score-CDF learning, with optional A-only content adaptation."""
import math

import numpy as np
import torch
from torch import nn

from .quality_adaptation import QualityTeacher
from .cdan_sfcp import DomainDiscriminator, domain_loss
from .noise_calibration import normalize_features, QUALITY_NAMES
from .training import seed_all, save_checkpoint, rng_state, restore_rng
from .utils import atomic_json, read_json, file_hash, log

HEADS = ('rank_ce_source', 'rank_rps_source', 'rank_rps_joint', 'rank_rps_split', 'rank_rps_split_legacy')


def rank_features(features, scores):
    x, s = np.asarray(features), np.asarray(scores)
    if s.ndim != 2 or x.shape != (len(s), 3*s.shape[1]+len(QUALITY_NAMES)) or not np.isfinite(x).all() or not np.isfinite(s).all():
        raise ValueError('Aligned finite evidence and candidate scores required')
    c = s.shape[1]; order = np.argsort(s, axis=1, kind='stable')
    groups = [np.clip(-s, -30, 0), x[:, c:2*c], x[:, 2*c:3*c], x[:, :c]]
    return np.concatenate([np.take_along_axis(g, order, 1) for g in groups]+[x[:, -len(QUALITY_NAMES):]], axis=1).astype(np.float32)


def true_ranks(scores, labels):
    s, y = np.asarray(scores), np.asarray(labels)
    if s.ndim != 2 or y.shape != (len(s),) or y.dtype.kind not in 'iu' or (y < 0).any() or (y >= s.shape[1]).any():
        raise ValueError('Aligned known source labels required')
    order = np.argsort(s, axis=1, kind='stable')
    return np.argmax(order == y[:, None], axis=1).astype(np.int64)


def rank_to_class(probabilities, scores):
    q, s = np.asarray(probabilities, float), np.asarray(scores)
    if q.shape != s.shape or q.ndim != 2 or not np.isfinite(q).all() or (q < 0).any() or not np.allclose(q.sum(1), 1):
        raise ValueError('Aligned rank posterior simplex required')
    out = np.empty_like(q)
    np.put_along_axis(out, np.argsort(s, axis=1, kind='stable'), q, axis=1)
    return out


def ordinal_loss(logits, sorted_scores, ranks):
    """RPS at candidate score cuts; merge tied candidates using the <= event."""
    p = logits.softmax(1); cuts = sorted_scores[:, :-1]
    indicators = (sorted_scores[:, None, :] <= cuts[:, :, None]).to(p.dtype)
    estimated = (p[:, None, :]*indicators).sum(2)
    actual = sorted_scores.gather(1, ranks[:, None]) <= cuts
    return ((estimated-actual.to(p.dtype))**2).mean()


def validation_metrics(model, x, scores, ranks, allowed, device):
    rps = []; nll = []
    with torch.inference_mode():
        for v in allowed:
            z = model(torch.as_tensor(x[v], device=device))
            s = torch.as_tensor(np.sort(scores[v], axis=1), device=device)
            y = torch.as_tensor(ranks[v], dtype=torch.long, device=device)
            rps.append(float(ordinal_loss(z, s, y))); nll.append(float(nn.functional.cross_entropy(z, y)))
    return dict(rps=float(np.mean(rps)), rank_nll=float(np.mean(nll)), clean_rps=rps[0], clean_rank_nll=nll[0])


def view_slots(views, legacy, seed):
    rng = np.random.default_rng(seed)
    allowed = np.arange(4 if legacy else views)
    slots = np.r_[allowed, rng.choice(allowed, views-len(allowed), replace=False)]
    return rng.permutation(slots)


def train_rank(fit_x, fit_scores, fit_ranks, fit_logits, val_x, val_scores, val_ranks,
               a_x, a_logits, cfg, out, identity, seed, head):
    """Only source-Cp fit/selection labels and independent target-A evidence enter."""
    if head not in HEADS or fit_x.ndim != 3 or fit_scores.shape[:2] != fit_x.shape[:2] or fit_ranks.shape != fit_x.shape[:2]:
        raise ValueError('Declared head and aligned source calibration views required')
    if fit_logits.shape != fit_scores.shape or a_x.ndim != 2 or a_x.shape[1] != fit_x.shape[-1] or a_logits.shape != (len(a_x),fit_scores.shape[-1]):
        raise ValueError('Aligned fixed class evidence and independent A required')
    if len(a_x) < cfg['head_batch'] or not np.isfinite(a_x).all() or cfg['warmup_epochs'] >= cfg['head_epochs']:
        raise ValueError('Finite A and a post-warmup selection phase required')
    legacy = head.endswith('_legacy'); views = len(fit_x)
    if views != 6:
        raise ValueError('Six declared source views required')
    allowed = list(range(4 if legacy else views))
    out.mkdir(parents=True, exist_ok=True); meta = out/'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        record = read_json(meta)
        assert record['identity'] == identity and file_hash(out/'best.pt') == record['best_sha256']
        return out/'best.pt'
    seed_all(seed)
    reference = fit_x[allowed].reshape(-1,fit_x.shape[-1])
    mean = reference.mean(0); scale = np.maximum(reference.std(0), .01)
    fx = normalize_features(fit_x,mean,scale,True); vx = normalize_features(val_x,mean,scale,True)
    ax = normalize_features(a_x,mean,scale,True); device = cfg['device']; classes = fit_scores.shape[-1]
    model = QualityTeacher(fx.shape[-1],classes,cfg['content_hidden'],cfg['quality_hidden'],head!='rank_rps_joint').to(device)
    discriminator = DomainDiscriminator(cfg['content_hidden'],classes,cfg['domain_hidden']).to(device)
    optimizer = torch.optim.AdamW([dict(params=model.parameters(),lr=cfg['head_learning_rate']),
        dict(params=discriminator.parameters(),lr=cfg['domain_learning_rate'])],weight_decay=cfg['head_weight_decay'])
    tx = torch.as_tensor(fx,device=device); ts = torch.as_tensor(np.sort(fit_scores,axis=2),device=device)
    ty = torch.as_tensor(fit_ranks,dtype=torch.long,device=device)
    tz = torch.as_tensor(fit_logits,dtype=torch.float32,device=device)
    ta = torch.as_tensor(ax,device=device); az = torch.as_tensor(a_logits,dtype=torch.float32,device=device)
    history = []; start = 0; best = float('inf'); selected_epoch = None
    if (out/'last.pt').exists():
        saved = torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert saved['identity'] == identity
        model.load_state_dict(saved['model']);discriminator.load_state_dict(saved['discriminator'])
        optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
        history=saved['history'];start=saved['epoch'];best=saved['best'];selected_epoch=saved['selected_epoch']
    uses_a = head not in ('rank_ce_source','rank_rps_source')
    atomic_json(meta,dict(status='running',identity=identity,head=head,seed=seed,source_role='calibration_cp',
        fit_base_frames=fit_x.shape[1],validation_base_frames=val_x.shape[1],allowed_view_indices=allowed,
        view_slots_per_epoch=views,target_A_inputs_used=uses_a,target_U_T_inputs_used=False,target_labels_used=False))
    steps_per_epoch=views*math.ceil(fit_x.shape[1]/cfg['head_batch'])
    for ep in range(start,cfg['head_epochs']):
        active=ep>=cfg['warmup_epochs'];adapt=active and uses_a
        model.train();discriminator.train();rng=np.random.default_rng(seed+ep)
        arng=np.random.default_rng(seed+1000000+ep);totals=dict(ce=0.,rps=0.,domain=0.,domain_accuracy=0.);count=0;step=0
        for v in view_slots(views,legacy,seed+ep):
            order=rng.permutation(fit_x.shape[1])
            for offset in range(0,len(order),cfg['head_batch']):
                ix=torch.as_tensor(order[offset:offset+cfg['head_batch']],device=device);n=len(ix)
                if adapt:
                    ai=torch.as_tensor(arng.choice(len(a_x),n,replace=False),device=device)
                    z,content=model.with_content(torch.cat((tx[v,ix],ta[ai])))
                    progress=((ep-cfg['warmup_epochs'])*steps_per_epoch+step+1)/((cfg['head_epochs']-cfg['warmup_epochs'])*steps_per_epoch)
                    coefficient=2/(1+math.exp(-cfg['grl_gamma']*progress))-1
                    # Align on frozen modulation evidence, never the learned reliability distribution.
                    dl,da=domain_loss(discriminator,content,torch.cat((tz[v,ix],az[ai])),n,coefficient)
                else:
                    z=model(tx[v,ix]);dl=z.new_zeros(());da=z.new_zeros(())
                ce=nn.functional.cross_entropy(z[:n],ty[v,ix]);rps=ordinal_loss(z[:n],ts[v,ix],ty[v,ix])
                objective=ce if not active or head=='rank_ce_source' else rps+cfg['rank_nll_weight']*ce
                loss=objective+cfg['domain_weight']*dl
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite rank calibration objective')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if any(not torch.isfinite(p.grad).all() for group in optimizer.param_groups for p in group['params'] if p.grad is not None):
                    raise FloatingPointError('Nonfinite rank calibration gradient')
                optimizer.step();count+=n;step+=1
                for name,value in [('ce',ce),('rps',rps),('domain',dl),('domain_accuracy',da)]:
                    totals[name]+=float(value.detach())*n
        model.eval();vm=validation_metrics(model,vx,val_scores,val_ranks,allowed,device)
        objective=vm['rps']+cfg['rank_nll_weight']*vm['rank_nll']
        if not np.isfinite(objective):
            raise FloatingPointError('Nonfinite source-Cp validation objective')
        if active and objective<best:
            best=objective;selected_epoch=ep+1
            save_checkpoint(out/'best.pt',dict(model=model.state_dict(),mean=mean,scale=scale,dimensions=fx.shape[-1],
                classes=classes,content_hidden=cfg['content_hidden'],quality_hidden=cfg['quality_hidden'],
                split=model.split,identity=identity,epoch=ep+1))
        history.append(dict(epoch=ep+1,phase='risk_fitting' if active else 'warmup',source_updates=step,
            **{'training_'+k:v/count for k,v in totals.items()},**vm,selection_objective=objective))
        save_checkpoint(out/'last.pt',dict(model=model.state_dict(),discriminator=discriminator.state_dict(),optimizer=optimizer.state_dict(),
            rng=rng_state(),history=history,epoch=ep+1,best=best,selected_epoch=selected_epoch,identity=identity))
        atomic_json(out/'history.json',history)
        if ep==0 or (ep+1)%10==0:
            log(f'{out}: epoch {ep+1}, source-Cp RPS={vm["rps"]:.4f}, rank NLL={vm["rank_nll"]:.4f}, domain={totals["domain"]/count:.4f}')
    record=read_json(meta);record.update(status='complete',epochs=len(history),selected_epoch=selected_epoch,
        best_sha256=file_hash(out/'best.pt'),best_source_objective=best,history=history,
        selection='source_Cp_validation_RPS_plus_0.01_rank_NLL_after_warmup')
    atomic_json(meta,record)
    del model,discriminator,optimizer,tx,ts,ty,tz,ta,az
    return out/'best.pt'
