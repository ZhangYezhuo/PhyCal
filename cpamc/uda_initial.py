"""Source supervised + target-unlabeled Deep CORAL and set calibration.

Target adaptation pool A, calibration inputs U and evaluation frames T are disjoint.
No waveform augmentation or hand-designed physical features are used.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import argparse
import hashlib
import time
import pickle
import numpy as np
import torch
from scipy.special import softmax, logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .models import build_model
from .training import seed_all
from .source_training import train_source
from .scores import conformal_quantile
from .unlabeled_calibration import weighted_quantile, mass_sets
from .calibration_label_ablation import nested_label_subsets
from .utils import atomic_npz, atomic_json, read_json, load_config, file_hash, digest, log, environment
from .array_utils import array_hash


def forward(model, x):
    h = model.pool(model.stages(model.stem(x))).flatten(1)
    return model.fc(h), h


def coral_loss(source, target):
    source, target = source.float(), target.float()
    s, t = source-source.mean(0), target-target.mean(0)
    cs, ct = s.T@s/(len(s)-1), t.T@t/(len(t)-1)
    return (cs-ct).square().mean()/4


def infer(model, iq, ids, cfg):
    zs, hs = [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(ids), cfg['inference_batch']):
            x = torch.from_numpy(np.asarray(iq[ids[start:start+cfg['inference_batch']]]).copy()).to(cfg['device'])
            z, h = forward(model, x)
            zs.append(z.cpu().numpy()); hs.append(h.cpu().numpy())
    return np.concatenate(zs), np.concatenate(hs)


def load_model(path, classes, cfg):
    model = build_model('resnet18', classes, 128).to(cfg['device'])
    model.load_state_dict(torch.load(path, map_location=cfg['device'], weights_only=False)['model'])
    return model


def adapt(initial, iq, train_ids, train_y, validation_ids, validation_y, target_ids, classes, cfg, out, align):
    out.mkdir(parents=True, exist_ok=True)
    meta = out/'training.json'
    if meta.exists() and read_json(meta)['status'] == 'complete':
        assert file_hash(out/'best.pt') == read_json(meta)['best_sha256']
        return out/'best.pt'
    seed_all(cfg['training_seed'])
    model = load_model(initial, classes, cfg)
    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['adapt_learning_rate'], weight_decay=cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    source_x = np.asarray(iq[train_ids]); target_x = np.asarray(iq[target_ids]) if align else None
    history, best, start = [], float('inf'), time.monotonic()
    for ep in range(cfg['adapt_epochs']):
        model.train(); order = np.random.default_rng(cfg['seed']+ep).permutation(len(train_ids))
        ce_sum, coral_sum, count = 0., 0., 0
        for offset in range(0, len(order), cfg['train_batch']):
            ix = order[offset:offset+cfg['train_batch']]
            if len(ix)<2: continue
            xs = torch.from_numpy(source_x[ix]).to(cfg['device'])
            ys = torch.from_numpy(train_y[ix].astype(np.int64)).to(cfg['device'])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                if align:
                    ti = np.random.default_rng(cfg['seed']+ep*10000+offset).choice(len(target_x), len(ix), False)
                    xt = torch.from_numpy(target_x[ti]).to(cfg['device'])
                    z, h = forward(model, torch.cat((xs, xt)))
                    ce = torch.nn.functional.cross_entropy(z[:len(ix)], ys)
                    cl = coral_loss(h[:len(ix)], h[len(ix):])
                else:
                    z, h = forward(model, xs)
                    ce = torch.nn.functional.cross_entropy(z, ys); cl = ce.new_tensor(0.)
                loss = ce + cfg['coral_weight']*cl
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            ce_sum += float(ce.detach())*len(ix); coral_sum += float(cl.detach())*len(ix); count += len(ix)
        vz, _ = infer(model, iq, validation_ids, cfg)
        val = float((logsumexp(vz.astype(float), axis=1)-vz[np.arange(len(vz)),validation_y]).mean())
        rec = dict(epoch=ep+1, source_ce=ce_sum/count, coral=coral_sum/count, source_validation_nll=val)
        history.append(rec)
        if val < best:
            best = val
            torch.save(dict(model=model.state_dict(), epoch=ep+1), out/'best.pt')
        log(f'{out}: adaptation epoch {ep+1}, source val NLL {val:.4f}, CORAL {coral_sum/count:.6f}')
    atomic_json(meta, dict(status='complete', history=history, selection='lowest source validation NLL among fixed three epochs',
        initial_sha256=file_hash(initial), best_sha256=file_hash(out/'best.pt'), seconds=time.monotonic()-start,
        target_labels_used=False, target_input_count=len(target_ids) if align else 0, target_evaluation_inputs_used=False))
    del model, optimizer; torch.cuda.empty_cache()
    return out/'best.pt'


def centroid_labels(training_features, training_probabilities, query_features):
    centers = training_probabilities.T@training_features / np.maximum(training_probabilities.sum(0)[:,None], 1e-12)
    centers /= np.maximum(np.linalg.norm(centers,axis=1,keepdims=True),1e-12)
    h = query_features/np.maximum(np.linalg.norm(query_features,axis=1,keepdims=True),1e-12)
    return np.argmax(h@centers.T, axis=1)


def weighted_source_thresholds(source_scores, source_weights, test_weights, nominal):
    order = np.argsort(source_scores, kind='stable')
    scores, weights = source_scores[order], source_weights[order]
    required = nominal*(weights.sum()+test_weights)
    ix = np.searchsorted(np.cumsum(weights), required, side='left')
    return np.where(ix<len(scores), scores[np.minimum(ix,len(scores)-1)], np.inf)


def calibrate(z, h, zs, hs, ys, zfit, hfit, za, ha, original_za, original_ha, original_h,
              temperature, batch, cfg, out):
    """Predict without any target label argument. All scores use stable -log p."""
    ids, u, t = batch['ids'], batch['u'], batch['t']
    scores = logsumexp(z.astype(float),axis=1,keepdims=True)-z
    p = softmax(z.astype(float),axis=1); qt = softmax(z.astype(float)/temperature,axis=1)
    ss = logsumexp(zs.astype(float),axis=1)-zs[np.arange(len(ys)),ys]
    pseudo = centroid_labels(original_ha, softmax(original_za.astype(float),axis=1), original_h)
    teacher = softmax(original_za.astype(float),axis=1)
    # Domain labels (source=0,target=1) are observable, not modulation labels.
    scaler = StandardScaler().fit(np.r_[hfit,ha])
    classifier = LogisticRegression(C=cfg['iw_regularization'], max_iter=300, class_weight='balanced', random_state=cfg['seed'])
    classifier.fit(scaler.transform(np.r_[hfit,ha]),np.r_[np.zeros(len(hfit)),np.ones(len(ha))])
    def ratio(features):
        prob = classifier.predict_proba(scaler.transform(features))[:,1]
        return np.clip(prob/np.maximum(1-prob,1e-12),1e-3,cfg['iw_max_weight'])
    weights_s, weights_t = ratio(hs), ratio(h[t])
    records, masks = [], []
    for nominal in cfg['coverages']:
        level = min(1.,nominal*(1+1/len(u)))
        thresholds = dict(
            source_lac=conformal_quantile(ss,1-nominal),
            hard_pseudo=conformal_quantile(scores[u].min(1),1-nominal),
            posterior_soft=weighted_quantile(scores[u],p[u],level),
            source_temp_soft=weighted_quantile(scores[u],qt[u],level),
            sfcp_shared_features=conformal_quantile(scores[u,np.asarray(pseudo)[u]],1-nominal),
            iw_source=weighted_source_thresholds(ss,weights_s,weights_t,nominal))
        for method, threshold in thresholds.items():
            mask = scores[t] <= np.asarray(threshold)[...,None] if np.ndim(threshold) else scores[t] <= threshold
            finite = np.isfinite(threshold)
            records.append(dict(method=method, nominal=nominal, budget=0,
                threshold=float(np.mean(threshold)) if np.all(finite) else None,
                threshold_min=float(np.min(threshold)) if np.any(finite) else None,
                threshold_max=float(np.max(threshold)) if np.all(finite) else None,
                infinite_threshold_count=int(np.sum(~finite))))
            masks.append(mask)
        records.append(dict(method='mass', nominal=nominal, budget=0, threshold=None))
        masks.append(mass_sets(p[t],nominal))
    atomic_npz(out, ids=ids,u=u,t=t,logits=z,p=p,posterior=qt,pseudo=pseudo,
               packed_sets=np.packbits(np.stack(masks),axis=2))
    atomic_json(out.with_suffix('.json'),dict(records=records,target_labels_used=False,temperature=temperature,
        density_weight_min=float(weights_s.min()),density_weight_max=float(weights_s.max()),
        source_weight_ess=float(weights_s.sum()**2/np.square(weights_s).sum())))


def run(cfg):
    root = Path(cfg['artifact_root']); root.mkdir(parents=True,exist_ok=True)
    sources = [Path(__file__),Path('scripts/prepare_uda_data.py'),Path('configs/uda_initial.yaml')]
    implementation = {str(p):file_hash(p) for p in sources}
    identity = digest(dict(config=cfg,implementation=implementation))
    if (root/'protocol.json').exists(): assert read_json(root/'protocol.json')['identity']==identity
    atomic_json(root/'protocol.json',dict(config=cfg,implementation=implementation,identity=identity,environment=environment()))
    for name, sha in read_json(root/'assignments_sealed.json')['hashes'].items():assert file_hash(root/name)==sha
    def state(status,**kw):atomic_json(root/'state.json',dict(status=status,**kw))
    torch.set_num_threads(cfg['threads']); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    for dataset in cfg['datasets']:
        base = root/dataset
        if (base/'predictions_sealed.json').exists():
            for name,sha in read_json(base/'predictions_sealed.json')['hashes'].items():assert file_hash(root/name)==sha
            continue
        prepared = Path(cfg['prepared_root'])/dataset
        manifest = read_json(prepared/'manifest.json'); c = len(manifest['classes'])
        iq = np.load(prepared/'iq.npy',mmap_mode='r')
        with np.load(prepared/'metadata.npz') as f:labels=f['labels']
        roles = {}
        for domain in ('low','high'):
            with np.load(base/'roles'/f'{domain}.npz') as f:roles[domain]={k:f[k] for k in f.files}
        seal = {}
        for source in ('low','high'):
            role = roles[source]; ty,vy=labels[role['train']],labels[role['validation']]
            if dataset=='rml22':
                initial = Path(read_json(Path('artifacts/native_transfer_v1/rml22')/source/'backbone.json')['path'])
            else:
                state('source_training',dataset=dataset,source=source)
                tc=dict(cfg,dataset=dataset,domains=cfg['dataset_domains'][dataset])
                training_identity=identity
                record_path=base/'models'/source/'training.json'
                if record_path.exists():
                    record=read_json(record_path)
                    if record['identity']!=identity:
                        prior=read_json(root/'protocol_before_source_sampling_fix.json')
                        assert prior['config']==cfg and record['identity']==prior['identity']
                        assert record['train_ids_sha256']==array_hash(role['train'])
                        assert record['validation_ids_sha256']==array_hash(role['validation'])
                        # Prediction-only fixes do not invalidate source training or its exact resume state.
                        training_identity=record['identity']
                train_source(source,roles,tc,base,training_identity,c)
                initial=base/'models'/source/'best.pt'
            atomic_json(base/source/'initial.json',dict(path=str(initial),sha256=file_hash(initial),target_labels_used=False))
            state('source_continuation',dataset=dataset,source=source)
            control = adapt(initial,iq,role['train'],ty,role['validation'],vy,np.array([],int),c,cfg,base/source/'continued',False)
            for target in ('low','high'):
                state('domain_adaptation',dataset=dataset,source=source,target=target)
                with np.load(base/'adaptation'/f'{target}.npz') as f:aid=f['ids']
                aligned = adapt(initial,iq,role['train'],ty,role['validation'],vy,aid,c,cfg,base/source/'coral'/target,True)
                batches = []
                for seed in cfg['seeds']:
                    with np.load(base/'batches'/target/f'{seed}.npz') as f:batches.append({k:f[k] for k in f.files})
                eval_ids = np.unique(np.concatenate([b['ids'] for b in batches]))
                iw_fit_ids=np.sort(np.random.default_rng(cfg['seed']+13).choice(role['train'],1024,replace=False))
                assert len(np.unique(labels[iw_fit_ids]))==c
                infer_ids = np.unique(np.r_[role['validation'],role['cp'],iw_fit_ids,aid,eval_ids])
                original = None
                for variant, checkpoint in [('original',initial),('continued',control),('coral',aligned)]:
                    state('predicting',dataset=dataset,source=source,target=target,variant=variant)
                    directory = base/source/variant/target
                    directory.mkdir(parents=True,exist_ok=True)
                    model = load_model(checkpoint,c,cfg)
                    start=time.monotonic();z,h=infer(model,iq,infer_ids,cfg)
                    del model;torch.cuda.empty_cache()
                    if variant=='original':original=(z.copy(),h.copy())
                    def ix(ids):return np.searchsorted(infer_ids,ids)
                    az,ah=z[ix(aid)],h[ix(aid)]
                    oz,oh=original;original_az,original_ah=oz[ix(aid)],oh[ix(aid)]
                    devz=z[ix(role['validation'])]
                    losses=[float((logsumexp(devz.astype(float)/temp,axis=1)-devz[np.arange(len(vy)),vy]/temp).mean()) for temp in cfg['temperatures']]
                    temperature=cfg['temperatures'][int(np.argmin(losses))]
                    atomic_npz(directory/'evidence.npz',ids=infer_ids,logits=z,embedding=h)
                    atomic_json(directory/'inference.json',dict(checkpoint_sha256=file_hash(checkpoint),seconds=time.monotonic()-start,
                        source_temperature=temperature,source_temperature_nll=losses,target_labels_used=False,
                        original_input_payload_sha256=hashlib.sha256(np.asarray(iq[eval_ids]).tobytes()).hexdigest(),
                        iw_fit_ids=iw_fit_ids.tolist()))
                    for seed,b in zip(cfg['seeds'],batches):
                        where=ix(b['ids']);path=directory/'predictions'/f'{seed}.npz'
                        calibrate(z[where],h[where],z[ix(role['cp'])],h[ix(role['cp'])],labels[role['cp']],
                            z[ix(iw_fit_ids)],h[ix(iw_fit_ids)],az,ah,original_az,original_ah,oh[where],
                            temperature,b,cfg,path)
                        for pth in (path,path.with_suffix('.json')):seal[str(pth.relative_to(root))]=file_hash(pth)
                    seal[str((directory/'evidence.npz').relative_to(root))]=file_hash(directory/'evidence.npz')
                    seal[str((directory/'inference.json').relative_to(root))]=file_hash(directory/'inference.json')
                    assert file_hash(checkpoint)==read_json(directory/'inference.json')['checkpoint_sha256']
        atomic_json(base/'predictions_sealed.json',dict(hashes=seal,target_labels_used=False))
    # No T labels until every prediction for both datasets is sealed.
    state('building_isolated_label_references')
    for dataset in cfg['datasets']:
        base=root/dataset
        with np.load(Path(cfg['prepared_root'])/dataset/'metadata.npz') as f:y=f['labels']
        refs={}
        for source in ('low','high'):
            for variant in ('original','continued','coral'):
                for target in ('low','high'):
                    for seed in cfg['seeds']:
                        directory=base/source/variant/target
                        with np.load(directory/'predictions'/f'{seed}.npz') as f:ids,u,t,z=f['ids'],f['u'],f['t'],f['logits']
                        scores=logsumexp(z.astype(float),axis=1,keepdims=True)-z
                        records=[];masks=[]
                        for budget,subset in nested_label_subsets(ids[u],cfg['label_budgets'],cfg['seed']+seed).items():
                            for nominal in cfg['coverages']:
                                threshold=conformal_quantile(scores[u][subset,y[ids[u]][subset]],1-nominal)
                                records.append(dict(method='target_lac',budget=budget,nominal=nominal,threshold=float(threshold)))
                                masks.append(scores[t]<=threshold)
                        p=directory/'references'/f'{seed}.npz'
                        atomic_npz(p,ids=ids[t],packed_sets=np.packbits(np.stack(masks),axis=2))
                        atomic_json(p.with_suffix('.json'),dict(records=records,T_labels_used=False))
                        for path in (p,p.with_suffix('.json')):refs[str(path.relative_to(root))]=file_hash(path)
        atomic_json(base/'references_sealed.json',dict(hashes=refs,T_labels_used=False))
    state('predictions_and_references_complete')
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--config',default='configs/uda_initial.yaml')
    cfg=load_config(parser.parse_args().config)
    with threadpool_limits(limits=cfg['threads']):print(run(cfg))
