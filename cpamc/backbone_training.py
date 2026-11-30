"""Array-only training routines for phycal_backbones_v1:
  1) Clean source-only backbone training (MCLDNN-Src and independent teacher MCLDNN-IndTeacher).
  2) 3-epoch A-only CDAN student adaptation (Stage 1 of MCLDNN-Adapt and CSPMNet-Adapt, matching ResNet18-Adapt).
  3) Budget-matched CSPMNet domain adaptation baselines (CDAN-m, DANN-m, MCC-m) without physical priors
     for direct comparison against CSPMNet-PhyAdapt.

Strictly zero target labels, zero U/T waveforms, and zero dataset handles accepted.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from scipy.special import logsumexp

from .backbone_registry import get_backbone_spec
from .cdan_sfcp import DomainDiscriminator, Reverse, domain_loss
from .source_training import state_hash
from .training import restore_rng, rng_state, save_checkpoint, seed_all
from .utils import atomic_json, file_hash, log, read_json


class UnconditionalDomainDiscriminator(nn.Module):
    """DANN unconditional domain discriminator on d-dimensional feature representations (Ganin et al., JMLR 2016)."""

    def __init__(self, dimensions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(dimensions), int(hidden)),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(int(hidden), int(hidden)),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(int(hidden), 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values).flatten()


def dann_domain_loss(
    discriminator: UnconditionalDomainDiscriminator,
    features: torch.Tensor,
    source_count: int,
    coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DANN adversarial domain loss with Gradient Reversal Layer on unconditional features."""
    if len(features) != source_count * 2:
        raise ValueError('Equal source and target batch sizes required for DANN')
    reversed_features = Reverse.apply(features.float(), float(coefficient))
    values = discriminator(reversed_features)
    labels = torch.cat((
        torch.ones(source_count, device=values.device),
        torch.zeros(source_count, device=values.device),
    ))
    loss = nn.functional.binary_cross_entropy_with_logits(values, labels)
    accuracy = ((values.detach() >= 0) == labels.bool()).float().mean()
    return loss, accuracy


def mcc_confusion_loss(
    target_logits: torch.Tensor,
    temperature: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimum Class Confusion (MCC) loss on unlabeled target predictions (Jin et al., ECCV 2020).

    Computes temperature-scaled target class probabilities, applies entropy-based uncertainty reweighting,
    normalizes columns, and minimizes the off-diagonal inter-class confusion matrix entries.
    Returns (mcc_loss, mean_diagonal_purity).
    """
    if target_logits.ndim != 2 or len(target_logits) < 2:
        raise ValueError('2D target logits batch of size >= 2 required for MCC')
    b_size, num_classes = target_logits.shape
    scaled = target_logits.float() / float(temperature)
    probs = torch.softmax(scaled, dim=1)
    log_probs = torch.log_softmax(scaled, dim=1)

    # Entropy reweighting: w_i = b * (1 + exp(-H(p_i))) / sum_j (1 + exp(-H(p_j)))
    entropy = -(probs * log_probs).sum(dim=1)
    weights = 1.0 + torch.exp(-entropy).detach()
    weights = (weights * float(b_size) / torch.clamp(weights.sum(), min=1e-12)).unsqueeze(1)

    weighted_probs = probs * weights
    # Class correlation matrix C_kl = sum_i p_ik * w_i * p_il
    corr = torch.matmul(probs.t(), weighted_probs)
    col_sum = torch.clamp(corr.sum(dim=1, keepdim=True), min=1e-6)
    norm_corr = corr / col_sum

    diag_sum = torch.trace(norm_corr)
    off_diag_loss = (norm_corr.sum() - diag_sum) / float(num_classes)
    purity = (diag_sum / float(num_classes)).detach()
    return off_diag_loss, purity


def train_backbone_source(
    backbone_name: str,
    source_x: np.ndarray,
    source_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    cfg: dict,
    out: Path,
    identity: str,
    training_seed: int,
    classes: int,
    length: int,
    role_record: dict | None = None,
) -> Path:
    """Clean source-only supervised training for any registered backbone (e.g., MCLDNN-Src and MCLDNN-IndTeacher)."""
    spec = get_backbone_spec(backbone_name)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / 'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        rec = read_json(meta)
        assert rec['identity'] == identity and rec['training_seed'] == int(training_seed)
        assert file_hash(out / 'best.pt') == rec['best_sha256']
        return out / 'best.pt'

    device = cfg['device']
    batch_size = int(cfg[f'{backbone_name}_batch'])
    inf_b = int(cfg['inference_batch'])
    max_epochs = int(cfg[f'{backbone_name}_max_epochs'])
    patience = int(cfg[f'{backbone_name}_patience'])
    min_delta = float(cfg[f'{backbone_name}_min_delta'])
    lr = float(cfg[f'{backbone_name}_lr'])
    wd = float(cfg[f'{backbone_name}_weight_decay'])
    sched_patience = int(cfg[f'{backbone_name}_sched_patience'])

    seed_all(int(training_seed))
    model = spec.build_fn(int(classes), int(length), device)
    initial_state = state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=sched_patience, min_lr=1e-5,
    )

    history = []
    best = float('inf')
    reference = float('inf')
    bad = 0
    start_epoch = 0
    selected_epoch = None
    started = time.monotonic()

    if (out / 'last.pt').exists():
        saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        assert saved['identity'] == identity
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history = saved['history']
        best = saved['best']
        reference = saved['reference']
        bad = saved['bad']
        start_epoch = saved['epoch']
        selected_epoch = saved['selected_epoch']
        initial_state = saved['initial_state']
        restore_rng(saved['rng'])

    atomic_json(meta, dict(
        identity=identity,
        status='running',
        training_seed=int(training_seed),
        architecture=backbone_name,
        length=int(length),
        classes=int(classes),
        initialization='random_from_scratch',
        initial_state_sha256=initial_state,
        source_only=True,
        target_A_used=False,
        target_labels_used=False,
        target_U_T_inputs_used=False,
        source_samples=int(len(source_y)),
        source_validation_samples=int(len(val_y)),
        parameter_count=int(sum(p.numel() for p in model.parameters())),
        role_hashes=role_record,
    ))

    for ep in range(start_epoch, max_epochs):
        if bad >= patience:
            break
        model.train()
        order = np.random.default_rng(int(training_seed) + ep).permutation(len(source_y))
        ce_sum, correct, count = 0.0, 0, 0
        for off in range(0, len(order), batch_size):
            ix = order[off:off + batch_size]
            if len(ix) < 2:
                continue
            xs = torch.from_numpy(np.ascontiguousarray(source_x[ix], dtype=np.float32)).to(device)
            ys = torch.from_numpy(np.asarray(source_y[ix], dtype=np.int64)).to(device)
            optimizer.zero_grad(set_to_none=True)
            z, _ = spec.forward_fn(model, xs)
            loss = nn.functional.cross_entropy(z, ys)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite {backbone_name} source CE loss')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f'Nonfinite {backbone_name} source gradient')
            optimizer.step()
            ce_sum += float(loss.detach()) * len(ix)
            correct += int((z.detach().argmax(1) == ys).sum())
            count += len(ix)

        vz, _ = spec.infer_fn(model, val_x, device, inf_b)
        nll = float((logsumexp(vz.astype(np.float64), axis=1) - vz[np.arange(len(vz)), val_y]).mean())
        val_acc = float((vz.argmax(1) == val_y).mean())
        if not np.isfinite(nll):
            raise FloatingPointError(f'Nonfinite {backbone_name} validation NLL')
        scheduler.step(nll)
        if nll < best:
            best = nll
            selected_epoch = ep + 1
            save_checkpoint(out / 'best.pt', dict(
                model=model.state_dict(),
                epoch=ep + 1,
                identity=identity,
                source_validation_nll=nll,
                source_validation_accuracy=val_acc,
            ))
        if nll < reference - min_delta:
            reference = nll
            bad = 0
        else:
            bad += 1
        rec = dict(
            epoch=ep + 1,
            train_ce=ce_sum / max(count, 1),
            train_accuracy=correct / max(count, 1),
            source_validation_nll=nll,
            source_validation_accuracy=val_acc,
            lr=float(optimizer.param_groups[0]['lr']),
            bad_epochs=bad,
        )
        history.append(rec)
        save_checkpoint(out / 'last.pt', dict(
            identity=identity,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            epoch=ep + 1,
            history=history,
            best=best,
            reference=reference,
            bad=bad,
            selected_epoch=selected_epoch,
            rng=rng_state(),
            initial_state=initial_state,
        ))
        atomic_json(out / 'history.json', history)
        if ep == 0 or (ep + 1) % 5 == 0 or bad >= patience or ep + 1 == max_epochs:
            log(f'{out}: ep {ep + 1}/{max_epochs}, val_nll={nll:.4f}, val_acc={val_acc:.4f}')

    record = read_json(meta)
    record.update(
        status='complete',
        best_sha256=file_hash(out / 'best.pt'),
        selected_epoch=selected_epoch,
        best_source_validation_nll=best,
        epochs=len(history),
        seconds=time.monotonic() - started,
        selection='lowest_source_validation_NLL_only',
        stop_reason='source_early_stopping' if bad >= patience else 'max_epochs',
        history=history,
    )
    atomic_json(meta, record)
    del model, optimizer, scheduler
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return out / 'best.pt'


def train_backbone_cdan_student(
    backbone_name: str,
    source_x: np.ndarray,
    source_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    adaptation_x: np.ndarray,
    initial_ckpt: Path,
    cfg: dict,
    out: Path,
    identity: str,
    training_seed: int,
    classes: int,
    length: int,
    role_record: dict | None = None,
) -> Path:
    """Stage-1 3-epoch A-only CDAN student adaptation for any backbone (matching ResNet18-Adapt Stage 1)."""
    spec = get_backbone_spec(backbone_name)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / 'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        rec = read_json(meta)
        assert rec['identity'] == identity and rec['training_seed'] == int(training_seed)
        assert file_hash(out / 'best.pt') == rec['best_sha256']
        return out / 'best.pt'

    device = cfg['device']
    batch_size = int(cfg[f'{backbone_name}_batch'])
    inf_b = int(cfg['inference_batch'])
    if adaptation_x is None or len(adaptation_x) < batch_size:
        raise ValueError('Independent A adaptation pool of size >= batch_size required')

    epochs = int(cfg['cdan_adapt_epochs'])
    adapt_lr = float(cfg['cdan_adapt_lr'])
    dom_lr = float(cfg['cdan_domain_lr'])
    dom_weight = float(cfg['cdan_domain_weight'])
    dom_hidden = int(cfg['cdan_domain_hidden'])
    grl_gamma = float(cfg['cdan_grl_gamma'])
    wd = float(cfg[f'{backbone_name}_weight_decay'])
    cdan_seed = int(cfg['cdan_seed'])

    seed_all(int(training_seed))
    model = spec.load_fn(Path(initial_ckpt), int(classes), int(length), device)
    initial_state = state_hash(model)
    domain = DomainDiscriminator(spec.embedding_dim, int(classes), dom_hidden).to(device)
    optimizer = torch.optim.AdamW(
        [
            dict(params=model.parameters(), lr=adapt_lr),
            dict(params=domain.parameters(), lr=dom_lr),
        ],
        weight_decay=wd,
    )

    steps = math.ceil(len(source_y) / batch_size)
    history = []
    best = float('inf')
    selected_epoch = None
    start_epoch = 0
    started = time.monotonic()

    if (out / 'last.pt').exists():
        saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        assert saved['identity'] == identity
        model.load_state_dict(saved['model'])
        domain.load_state_dict(saved['domain'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        best = saved['best']
        selected_epoch = saved['selected_epoch']
        start_epoch = saved['epoch']
        initial_state = saved['initial_state']
        restore_rng(saved['rng'])

    atomic_json(meta, dict(
        identity=identity,
        status='running',
        training_seed=int(training_seed),
        architecture=backbone_name,
        length=int(length),
        classes=int(classes),
        stage='cdan_student_3ep',
        initial_checkpoint=str(initial_ckpt),
        initial_checkpoint_sha256=file_hash(Path(initial_ckpt)),
        initial_state_sha256=initial_state,
        source_only=False,
        physics_augmentation=False,
        target_A_used=True,
        target_labels_used=False,
        target_U_T_inputs_used=False,
        source_samples=int(len(source_y)),
        source_validation_samples=int(len(val_y)),
        adaptation_samples=int(len(adaptation_x)),
        role_hashes=role_record,
    ))

    for ep in range(start_epoch, epochs):
        model.train()
        domain.train()
        order = np.random.default_rng(int(training_seed) + ep).permutation(len(source_y))
        ce_sum, dl_sum, da_sum, count = 0.0, 0.0, 0.0, 0
        for b_idx, off in enumerate(range(0, len(order), batch_size)):
            ix = order[off:off + batch_size]
            if len(ix) < 2:
                continue
            ti = np.random.default_rng(cdan_seed + int(training_seed) + ep * 10000 + off).choice(
                len(adaptation_x), len(ix), replace=False
            )
            xs = torch.from_numpy(np.ascontiguousarray(source_x[ix], dtype=np.float32)).to(device)
            xt = torch.from_numpy(np.ascontiguousarray(adaptation_x[ti], dtype=np.float32)).to(device)
            ys = torch.from_numpy(np.asarray(source_y[ix], dtype=np.int64)).to(device)
            prog = (ep * steps + b_idx + 1) / float(max(epochs * steps, 1))
            coeff = 2.0 / (1.0 + math.exp(-grl_gamma * prog)) - 1.0

            optimizer.zero_grad(set_to_none=True)
            z_all, h_all = spec.forward_fn(model, torch.cat((xs, xt), dim=0))
            ce = nn.functional.cross_entropy(z_all[:len(ix)], ys)
            dl, da = domain_loss(domain, h_all.float(), z_all.float(), len(ix), coeff)
            loss = ce + dom_weight * dl
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite {backbone_name} CDAN student loss')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g['params'] if p.grad is not None],
                max_norm=5.0,
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f'Nonfinite {backbone_name} CDAN student gradient')
            optimizer.step()
            ce_sum += float(ce.detach()) * len(ix)
            dl_sum += float(dl.detach()) * len(ix)
            da_sum += float(da.detach()) * len(ix)
            count += len(ix)
            del xs, xt, ys, z_all, h_all, ce, dl, da, loss

        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
        vz, _ = spec.infer_fn(model, val_x, device, min(inf_b, batch_size))
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
        nll = float((logsumexp(vz.astype(np.float64), axis=1) - vz[np.arange(len(vz)), val_y]).mean())
        val_acc = float((vz.argmax(1) == val_y).mean())
        if not np.isfinite(nll):
            raise FloatingPointError(f'Nonfinite {backbone_name} CDAN student val NLL')
        if nll < best:
            best = nll
            selected_epoch = ep + 1
            save_checkpoint(out / 'best.pt', dict(
                model=model.state_dict(),
                epoch=ep + 1,
                identity=identity,
                source_validation_nll=nll,
                source_validation_accuracy=val_acc,
            ))
        rec = dict(
            epoch=ep + 1,
            train_ce=ce_sum / max(count, 1),
            domain_loss=dl_sum / max(count, 1),
            domain_accuracy=da_sum / max(count, 1),
            source_validation_nll=nll,
            source_validation_accuracy=val_acc,
        )
        history.append(rec)
        save_checkpoint(out / 'last.pt', dict(
            identity=identity,
            model=model.state_dict(),
            domain=domain.state_dict(),
            optimizer=optimizer.state_dict(),
            epoch=ep + 1,
            history=history,
            best=best,
            selected_epoch=selected_epoch,
            rng=rng_state(),
            initial_state=initial_state,
        ))
        atomic_json(out / 'history.json', history)
        log(f'{out}: cdan ep {ep + 1}/{epochs}, val_nll={nll:.4f}, val_acc={val_acc:.4f}, dom={rec["domain_loss"]:.4f}')

    record = read_json(meta)
    record.update(
        status='complete',
        best_sha256=file_hash(out / 'best.pt'),
        selected_epoch=selected_epoch,
        best_source_validation_nll=best,
        epochs=len(history),
        seconds=time.monotonic() - started,
        selection='lowest_source_validation_NLL_only',
        stop_reason='fixed_three_epochs',
        history=history,
    )
    atomic_json(meta, record)
    del model, domain, optimizer
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return out / 'best.pt'


def train_cspmnet_da_matched(
    da_method: str,
    source_x: np.ndarray,
    source_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    adaptation_x: np.ndarray,
    initial_ckpt: Path,
    cfg: dict,
    out: Path,
    identity: str,
    training_seed: int,
    classes: int,
    length: int,
    epochs_override: int | None = None,
    use_cosine_sched: bool = True,
    role_record: dict | None = None,
) -> Path:
    """Budget-matched CSPMNet domain adaptation baseline (da_method in {'cdan_m', 'dann_m', 'mcc_m'}).

    Uses the EXACT optimizer, learning rate, weight decay, epoch budget, batch ordering, and clean source
    validation NLL selection as CSPMNet-PhyAdapt, but with ZERO U(1) phase rotation and ZERO forward
    channel-bridge augmentation.
    """
    if da_method not in ('cdan_m', 'dann_m', 'mcc_m'):
        raise ValueError(f'Unknown budget-matched DA baseline: {da_method}')
    spec = get_backbone_spec('cspmnet')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / 'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        rec = read_json(meta)
        assert rec['identity'] == identity and rec['training_seed'] == int(training_seed)
        assert file_hash(out / 'best.pt') == rec['best_sha256']
        return out / 'best.pt'

    device = cfg['device']
    batch_size = int(cfg['cspmnet_batch'])
    inf_b = int(cfg['inference_batch'])
    if adaptation_x is None or len(adaptation_x) < batch_size:
        raise ValueError('Independent unlabeled target A pool of size >= batch_size required')

    epochs = int(epochs_override if epochs_override is not None else cfg['cspmnet_adapt_epochs'])
    adapt_lr = float(cfg['cspmnet_adapt_lr'])
    dom_lr = float(cfg['cspmnet_domain_lr'])
    dom_weight = float(cfg['cspmnet_domain_weight'])
    dom_hidden = int(cfg['cspmnet_domain_hidden'])
    grl_gamma = float(cfg['cspmnet_grl_gamma'])
    wd = float(cfg['cspmnet_weight_decay'])
    mcc_temp = float(cfg.get('mcc_temperature', 2.5))
    mcc_weight = float(cfg.get('mcc_weight', 1.0))

    seed_all(int(training_seed))
    model = spec.load_fn(Path(initial_ckpt), int(classes), int(length), device)
    initial_state = state_hash(model)

    if da_method == 'cdan_m':
        domain: nn.Module | None = DomainDiscriminator(64, int(classes), dom_hidden).to(device)
    elif da_method == 'dann_m':
        domain = UnconditionalDomainDiscriminator(64, dom_hidden).to(device)
    else:
        domain = None

    param_groups = [dict(params=model.parameters(), lr=adapt_lr)]
    if domain is not None:
        param_groups.append(dict(params=domain.parameters(), lr=dom_lr))
    optimizer = torch.optim.AdamW(param_groups, weight_decay=wd)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=adapt_lr * 0.1)
        if use_cosine_sched else None
    )

    steps = math.ceil(len(source_y) / batch_size)
    history = []
    best = float('inf')
    selected_epoch = None
    start_epoch = 0
    started = time.monotonic()

    if (out / 'last.pt').exists():
        saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        assert saved['identity'] == identity
        model.load_state_dict(saved['model'])
        if domain is not None and saved.get('domain') is not None:
            domain.load_state_dict(saved['domain'])
        optimizer.load_state_dict(saved['optimizer'])
        if scheduler is not None and saved.get('scheduler') is not None:
            scheduler.load_state_dict(saved['scheduler'])
        history = saved['history']
        best = saved['best']
        selected_epoch = saved['selected_epoch']
        start_epoch = saved['epoch']
        initial_state = saved['initial_state']
        restore_rng(saved['rng'])

    atomic_json(meta, dict(
        identity=identity,
        status='running',
        training_seed=int(training_seed),
        architecture='cspmnet',
        da_method=da_method,
        length=int(length),
        classes=int(classes),
        initial_checkpoint=str(initial_ckpt),
        initial_checkpoint_sha256=file_hash(Path(initial_ckpt)),
        initial_state_sha256=initial_state,
        source_only=False,
        physics_augmentation=False,
        target_A_used=True,
        target_labels_used=False,
        target_U_T_inputs_used=False,
        source_samples=int(len(source_y)),
        source_validation_samples=int(len(val_y)),
        adaptation_samples=int(len(adaptation_x)),
        role_hashes=role_record,
    ))

    for ep in range(start_epoch, epochs):
        model.train()
        if domain is not None:
            domain.train()
        order = np.random.default_rng(int(training_seed) + 1000 + ep).permutation(len(source_y))
        totals = dict(source_ce=0.0, align_loss=0.0, align_metric=0.0)
        count = 0
        for batch_num, offset in enumerate(range(0, len(order), batch_size)):
            ix = order[offset:offset + batch_size]
            if len(ix) < 2:
                continue
            ti = np.random.default_rng(int(training_seed) + 90000 + ep * 10000 + batch_num).choice(
                len(adaptation_x), len(ix), replace=False
            )
            xs = torch.from_numpy(np.ascontiguousarray(source_x[ix], dtype=np.float32)).to(device)
            ys = torch.from_numpy(np.asarray(source_y[ix], dtype=np.int64)).to(device)
            xt = torch.from_numpy(np.ascontiguousarray(adaptation_x[ti], dtype=np.float32)).to(device)

            progress = (ep * steps + batch_num + 1) / float(max(epochs * steps, 1))
            coeff = 2.0 / (1.0 + math.exp(-grl_gamma * progress)) - 1.0

            optimizer.zero_grad(set_to_none=True)
            z_all, h_all = spec.forward_fn(model, torch.cat((xs, xt), dim=0))
            ce = nn.functional.cross_entropy(z_all[:len(ix)], ys)

            if da_method == 'cdan_m':
                al_loss, al_metric = domain_loss(domain, h_all, z_all, len(ix), coeff)
                loss = ce + dom_weight * al_loss
            elif da_method == 'dann_m':
                al_loss, al_metric = dann_domain_loss(domain, h_all, len(ix), coeff)
                loss = ce + dom_weight * al_loss
            else:
                al_loss, al_metric = mcc_confusion_loss(z_all[len(ix):], temperature=mcc_temp)
                loss = ce + mcc_weight * coeff * al_loss

            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite CSPMNet {da_method} loss')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g['params'] if p.grad is not None],
                max_norm=5.0,
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f'Nonfinite CSPMNet {da_method} gradient')
            optimizer.step()

            totals['source_ce'] += float(ce.detach()) * len(ix)
            totals['align_loss'] += float(al_loss.detach()) * len(ix)
            totals['align_metric'] += float(al_metric.detach()) * len(ix)
            count += len(ix)
            del xs, xt, ys, z_all, h_all, ce, al_loss, al_metric, loss

        if scheduler is not None:
            scheduler.step()
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
        vz, _ = spec.infer_fn(model, val_x, device, min(inf_b, batch_size))
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
        nll = float((logsumexp(vz.astype(np.float64), axis=1) - vz[np.arange(len(vz)), val_y]).mean())
        val_acc = float((vz.argmax(1) == val_y).mean())
        if not np.isfinite(nll):
            raise FloatingPointError(f'Nonfinite CSPMNet {da_method} validation NLL')
        if nll < best:
            best = nll
            selected_epoch = ep + 1
            save_checkpoint(out / 'best.pt', dict(
                model=model.state_dict(),
                epoch=ep + 1,
                identity=identity,
                source_validation_nll=nll,
                source_validation_accuracy=val_acc,
            ))
        rec = dict(
            epoch=ep + 1,
            **{k: v / max(count, 1) for k, v in totals.items()},
            source_validation_nll=nll,
            source_validation_accuracy=val_acc,
            lr=float(optimizer.param_groups[0]['lr']),
        )
        history.append(rec)
        save_checkpoint(out / 'last.pt', dict(
            identity=identity,
            model=model.state_dict(),
            domain=domain.state_dict() if domain is not None else None,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict() if scheduler is not None else None,
            epoch=ep + 1,
            history=history,
            best=best,
            selected_epoch=selected_epoch,
            rng=rng_state(),
            initial_state=initial_state,
        ))
        atomic_json(out / 'history.json', history)
        if ep == 0 or (ep + 1) % 4 == 0 or ep + 1 == epochs:
            log(f'{out}: {da_method} ep {ep + 1}/{epochs}, val_nll={nll:.4f}, val_acc={val_acc:.4f}, align={rec["align_loss"]:.4f}')

    record = read_json(meta)
    record.update(
        status='complete',
        best_sha256=file_hash(out / 'best.pt'),
        selected_epoch=selected_epoch,
        best_source_validation_nll=best,
        epochs=len(history),
        seconds=time.monotonic() - started,
        selection='lowest_source_validation_NLL_only',
        stop_reason='fixed_adapt_epochs',
        history=history,
    )
    atomic_json(meta, record)
    del model, domain, optimizer, scheduler
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return out / 'best.pt'
