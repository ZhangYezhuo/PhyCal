"""A-only conditional adaptation of quality-aware calibration teachers."""
import math

import numpy as np
import torch
from torch import nn

from .cdan_sfcp import DomainDiscriminator, domain_loss
from .noise_calibration import QUALITY_NAMES, normalize_features, cdf_loss, validation_metrics
from .training import seed_all, save_checkpoint, rng_state, restore_rng
from .utils import atomic_json, read_json, file_hash, log

HEADS = ('split_source', 'joint_cdan', 'split_cdan', 'split_cdan_cdf')
POSTERIORS = HEADS + ('v5_quality_cdf',)


class QualityTeacher(nn.Module):
    def __init__(self, dimensions, classes, content_hidden, quality_hidden, split):
        super().__init__()
        self.split = split
        self.content = nn.Sequential(nn.Linear(dimensions, content_hidden), nn.ReLU())
        self.quality = nn.Sequential(nn.Linear(len(QUALITY_NAMES), quality_hidden), nn.ReLU())
        self.classifier = nn.Linear(content_hidden+quality_hidden, classes)

    def with_content(self, x):
        quality = x[:, -len(QUALITY_NAMES):]
        content_input = torch.cat((x[:, :-len(QUALITY_NAMES)], torch.zeros_like(quality)), dim=1) if self.split else x
        content = self.content(content_input)
        logits = self.classifier(torch.cat((content, self.quality(quality)), dim=1))
        return logits, content

    def forward(self, x):
        return self.with_content(x)[0]


def train_adapter(fit_x, fit_scores, fit_y, val_x, val_scores, val_y, a_x,
                  cfg, out, identity, seed, head):
    """Source supervision plus A features only; no U/T or target-label arguments."""
    if head not in HEADS or fit_x.ndim != 3 or fit_scores.shape[:2] != fit_x.shape[:2]:
        raise ValueError('Declared head and aligned source view arrays required')
    if a_x.ndim != 2 or a_x.shape[1] != fit_x.shape[-1] or len(a_x) < cfg['head_batch'] or not np.isfinite(a_x).all():
        raise ValueError('Finite independent A features with the same dimension required')
    if cfg['warmup_epochs'] >= cfg['head_epochs']:
        raise ValueError('At least one adaptation/selection epoch required')
    out.mkdir(parents=True, exist_ok=True); meta = out/'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        record = read_json(meta)
        assert record['identity'] == identity and file_hash(out/'best.pt') == record['best_sha256']
        return out/'best.pt'
    seed_all(seed)
    mean = fit_x.reshape(-1, fit_x.shape[-1]).mean(0)
    scale = np.maximum(fit_x.reshape(-1, fit_x.shape[-1]).std(0), .01)
    fx = normalize_features(fit_x, mean, scale, True)
    vx = normalize_features(val_x, mean, scale, True)
    ax = normalize_features(a_x, mean, scale, True)
    device = cfg['device']; classes = fit_scores.shape[-1]
    model = QualityTeacher(fx.shape[-1], classes, cfg['content_hidden'], cfg['quality_hidden'], head != 'joint_cdan').to(device)
    discriminator = DomainDiscriminator(cfg['content_hidden'], classes, cfg['domain_hidden']).to(device)
    optimizer = torch.optim.AdamW([dict(params=model.parameters(), lr=cfg['head_learning_rate']),
        dict(params=discriminator.parameters(), lr=cfg['domain_learning_rate'])], weight_decay=cfg['head_weight_decay'])
    tx = torch.as_tensor(fx, device=device); ts = torch.as_tensor(fit_scores, dtype=torch.float32, device=device)
    ty = torch.as_tensor(fit_y, dtype=torch.long, device=device); ta = torch.as_tensor(ax, device=device)
    levels = torch.tensor(cfg['cdf_levels'], device=device)
    history = []; start = 0; best = float('inf'); selected_epoch = None
    if (out/'last.pt').exists():
        saved = torch.load(out/'last.pt', map_location='cpu', weights_only=False)
        assert saved['identity'] == identity
        model.load_state_dict(saved['model']); discriminator.load_state_dict(saved['discriminator'])
        optimizer.load_state_dict(saved['optimizer']); restore_rng(saved['rng'])
        history = saved['history']; start = saved['epoch']; best = saved['best']; selected_epoch = saved['selected_epoch']
    atomic_json(meta, dict(status='running', identity=identity, head=head, seed=seed,
        source_only=head == 'split_source', target_A_inputs_used=head != 'split_source',
        target_labels_used=False, target_U_T_inputs_used=False, fit_base_frames=len(fit_y),
        validation_base_frames=len(val_y), A_frames=len(a_x), noise_views=len(fit_x)))
    steps_per_epoch = len(fx)*math.ceil(len(fit_y)/cfg['head_batch'])
    for ep in range(start, cfg['head_epochs']):
        active = ep >= cfg['warmup_epochs']; adapt = active and head != 'split_source'
        model.train(); discriminator.train()
        rng = np.random.default_rng(seed+ep); arng = np.random.default_rng(seed+1000000+ep)
        totals = dict(ce=0., cdf=0., domain=0., domain_accuracy=0.); count = 0; step = 0
        for v in rng.permutation(len(fx)):
            order = rng.permutation(len(fit_y))
            for offset in range(0, len(order), cfg['head_batch']):
                ix = torch.as_tensor(order[offset:offset+cfg['head_batch']], device=device)
                sx = tx[v, ix]; y = ty[ix]; n = len(ix)
                if adapt:
                    ai = torch.as_tensor(arng.choice(len(a_x), n, replace=False), device=device)
                    z, content = model.with_content(torch.cat((sx, ta[ai]), dim=0))
                    progress = ((ep-cfg['warmup_epochs'])*steps_per_epoch+step+1)/((cfg['head_epochs']-cfg['warmup_epochs'])*steps_per_epoch)
                    coefficient = 2/(1+math.exp(-cfg['grl_gamma']*progress))-1
                    dl, da = domain_loss(discriminator, content, z, n, coefficient)
                else:
                    z = model(sx); dl = z.new_zeros(()); da = z.new_zeros(())
                ce = nn.functional.cross_entropy(z[:n], y)
                cf = cdf_loss(z[:n], ts[v, ix], y, levels, cfg['cdf_smoothing']) if active and head == 'split_cdan_cdf' else ce.new_zeros(())
                loss = ce+cfg['cdf_weight']*cf+cfg['domain_weight']*dl
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite teacher adaptation objective')
                optimizer.zero_grad(set_to_none=True); loss.backward()
                if any(not torch.isfinite(p.grad).all() for group in optimizer.param_groups for p in group['params'] if p.grad is not None):
                    raise FloatingPointError('Nonfinite teacher adaptation gradient')
                optimizer.step(); count += n; step += 1
                for name, value in [('ce', ce), ('cdf', cf), ('domain', dl), ('domain_accuracy', da)]:
                    totals[name] += float(value.detach())*n
        model.eval(); vm = validation_metrics(model, vx, val_scores, val_y, cfg['cdf_levels'], device)
        objective = vm['cdf_mae']+cfg['selection_nll_weight']*vm['nll']
        if not np.isfinite(objective):
            raise FloatingPointError('Nonfinite source validation objective')
        if active and objective < best:
            best = objective; selected_epoch = ep+1
            save_checkpoint(out/'best.pt', dict(model=model.state_dict(), mean=mean, scale=scale,
                dimensions=fx.shape[-1], classes=classes, content_hidden=cfg['content_hidden'], quality_hidden=cfg['quality_hidden'],
                split=model.split, identity=identity, epoch=ep+1))
        history.append(dict(epoch=ep+1, phase='adaptation' if active else 'warmup',
            **{k:v/count for k,v in totals.items()}, **vm, selection_objective=objective))
        save_checkpoint(out/'last.pt', dict(model=model.state_dict(), discriminator=discriminator.state_dict(),
            optimizer=optimizer.state_dict(), rng=rng_state(), history=history, epoch=ep+1,
            best=best, selected_epoch=selected_epoch, identity=identity))
        atomic_json(out/'history.json', history)
        if ep == 0 or (ep+1) % 10 == 0:
            log(f'{out}: epoch {ep+1}, source CDF={vm["cdf_mae"]:.4f}, NLL={vm["nll"]:.4f}, domain={totals["domain"]/count:.4f}')
    record = read_json(meta)
    record.update(status='complete', epochs=len(history), selected_epoch=selected_epoch,
        best_sha256=file_hash(out/'best.pt'), best_source_objective=best, history=history,
        selection='source_validation_CDF_plus_0.01_NLL_after_warmup_only')
    atomic_json(meta, record)
    del model, discriminator, optimizer, tx, ts, ty, ta
    return out/'best.pt'


def predict_adapter(checkpoint, features, device='cpu'):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = QualityTeacher(saved['dimensions'], saved['classes'], saved['content_hidden'], saved['quality_hidden'], saved['split']).to(device)
    model.load_state_dict(saved['model']); model.eval()
    x = normalize_features(features, saved['mean'], saved['scale'], True)
    result = []
    with torch.inference_mode():
        for offset in range(0, len(x), 4096):
            result.append(model(torch.as_tensor(x[offset:offset+4096], device=device)).softmax(1).cpu().numpy())
    result = np.concatenate(result).astype(float)
    if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1, atol=1e-6):
        raise FloatingPointError('Invalid adapted posterior')
    return result/result.sum(1, keepdims=True)
