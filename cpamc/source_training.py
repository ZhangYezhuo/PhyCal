"""Source-only SNR role selection, training, and classifier curves."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import trapezoid
from torch.utils.data import DataLoader

from .loading import RowStore
from .models import build_model
from .role_dataset import RoleDataset
from .coverage_frontier import threshold_frontier
from .training import epoch, seed_all, rng_state, restore_rng, save_checkpoint
from .array_utils import array_hash
from .utils import atomic_json, file_hash, log, read_json

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def select_snr_role(ids, snrs, bounds):
    ids = np.asarray(ids, np.int64)
    lo, hi = bounds
    if lo > hi:
        raise ValueError('Invalid SNR interval')
    return np.sort(ids[(snrs[ids] >= lo) & (snrs[ids] <= hi)])

def classifier_curves(p, labels):
    """Retrospective evaluator only: two independent no-external-N baselines.

    x is mean number of classes / C. AUC=integral coverage dx; AOC=1-AUC.
    T labels describe curves, never select a deployable threshold.
    """
    p, labels = np.asarray(p, float), np.asarray(labels)
    n, c = p.shape
    order = np.argsort(-p, axis=1, kind='stable')
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(c), order.shape), axis=1)
    true_rank = ranks[np.arange(n), labels]+1
    k = np.arange(c+1)
    topk = dict(ass=k.astype(float), coverage=np.array([(true_rank <= t).mean() for t in k]))
    threshold = threshold_frontier(p, labels)
    result = {}
    for name, curve in [('fixed_topk', topk), ('probability_threshold', threshold)]:
        auc = float(trapezoid(curve['coverage'], curve['ass']/c))
        result[name] = dict(**curve, normalized_auc=auc, normalized_aoc=1-auc)
    return result

def make_batches(ids, labels, store, size, shuffle=False, seed=0):
    return DataLoader(RoleDataset(ids, store, labels), batch_size=size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=True,
        drop_last=bool(shuffle and len(ids) % size == 1))

def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def train_source(domain, roles, cfg, root, identity, classes):
    out = root/'models'/domain; out.mkdir(parents=True, exist_ok=True)
    meta = out/'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        record = read_json(meta)
        if record['identity'] != identity or file_hash(out/'best.pt') != record['best_sha256']:
            raise RuntimeError('Source checkpoint mismatch')
        return
    seed_all(cfg['training_seed'])
    model = build_model('resnet18', classes, 128).to(cfg['device'])
    initial_hash = state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=cfg['scheduler_patience'], min_lr=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['device'].startswith('cuda'))
    start, best, bad, history, reference = 0, float('inf'), 0, [], float('inf')
    if (out/'last.pt').exists():
        saved = torch.load(out/'last.pt', map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise RuntimeError('Source resume mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); scaler.load_state_dict(saved['scaler'])
        start, best, bad, history, reference = (saved[k] for k in ('epoch', 'best', 'bad', 'history', 'reference'))
        restore_rng(saved['rng'])
    ids, val_ids = roles[domain]['train'], roles[domain]['validation']
    with np.load(Path(cfg['prepared_root'])/cfg['dataset']/'metadata.npz') as f:
        y, vy = f['labels'][ids], f['labels'][val_ids]
    assert set(y) == set(range(classes))
    store = RowStore(Path(cfg['prepared_root'])/cfg['dataset']/'iq.npy', np.sort(np.r_[ids, val_ids]), cfg, f'{domain} source only')
    atomic_json(meta, dict(identity=identity, status='running', initialization='random_from_scratch',
        initial_state_sha256=initial_hash, train_ids_sha256=array_hash(ids), validation_ids_sha256=array_hash(val_ids),
        source_snr_bounds=cfg['domains'][domain], target_inputs_or_labels_used=False))
    for current in range(start, cfg['max_epochs']):
        if bad >= cfg['patience']:
            break
        log(f'{domain} source epoch {current+1}/{cfg["max_epochs"]}')
        train = epoch(model, make_batches(ids, y, store, cfg['train_batch'], True, cfg['training_seed']+current),
                      torch.device(cfg['device']), optimizer, scaler, cfg['device'].startswith('cuda'))
        val = epoch(model, make_batches(val_ids, vy, store, cfg['train_batch']), torch.device(cfg['device']),
                    amp=cfg['device'].startswith('cuda'))
        scheduler.step(val['loss'])
        if val['loss'] < best:
            best = val['loss']
            save_checkpoint(out/'best.pt', dict(model=model.state_dict(), identity=identity, epoch=current+1, validation_loss=best))
        if val['loss'] < reference-cfg['min_delta']:
            reference, bad = val['loss'], 0
        else:
            bad += 1
        history.append(dict(epoch=current+1, train=train, validation=val, lr=optimizer.param_groups[0]['lr']))
        save_checkpoint(out/'last.pt', dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), rng=rng_state(), epoch=current+1,
            best=best, bad=bad, reference=reference, history=history))
        atomic_json(out/'history.json', history)
        log(f'{domain} source val NLL={val["loss"]:.4f} accuracy={val["accuracy"]:.3f}')
    record = read_json(meta)
    record.update(status='complete', best_sha256=file_hash(out/'best.pt'), best_loss=best, epochs=len(history),
                  stop_reason='early_stopping' if bad >= cfg['patience'] else 'max_epochs')
    atomic_json(meta, record)
    del model, optimizer, store
    torch.cuda.empty_cache()
