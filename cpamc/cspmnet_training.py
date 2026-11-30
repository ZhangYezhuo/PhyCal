"""Array-only CSPMNet training boundaries: clean source supervision, independent
source teacher, and physics-aware (U(1) + forward channel-bridge + A-only CDAN) adaptation.

Strictly keeps CSPMNet.py and cpamc/models.py untouched. Never accepts target labels,
target U/T waveforms, or global dataset handles.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp

from .cdan_sfcp import DomainDiscriminator, domain_loss
from .models import build_model
from .source_training import state_hash
from .training import seed_all, save_checkpoint, rng_state, restore_rng
from .utils import atomic_json, file_hash, log, read_json


def cspmnet_forward(model: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified (logits, feat_64) forward pass through untouched CSPMClassifier/CSPMNet."""
    feat, logits = model.model(x, return_feature=True)
    return logits, feat


def load_cspmnet(checkpoint: Path, classes: int, device: str) -> torch.nn.Module:
    model = build_model('cspmnet', int(classes), 128).to(device)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved['model'])
    model.eval()
    return model


def infer_cspmnet(
    model: torch.nn.Module,
    x: np.ndarray,
    device: str,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic float32 inference returning (logits, feat_64)."""
    model.eval()
    zs, hs = [], []
    with torch.inference_mode():
        for offset in range(0, len(x), int(batch_size)):
            tensor = torch.from_numpy(np.ascontiguousarray(x[offset:offset + int(batch_size)], dtype=np.float32)).to(device)
            z, h = cspmnet_forward(model, tensor)
            zs.append(z.float().cpu().numpy())
            hs.append(h.float().cpu().numpy())
    logits = np.concatenate(zs, axis=0)
    feats = np.concatenate(hs, axis=0)
    if not np.isfinite(logits).all() or not np.isfinite(feats).all():
        raise FloatingPointError('Nonfinite CSPMNet inference output')
    return logits, feats


def augment_source_batch_physics(
    x: np.ndarray,
    rng: np.random.Generator,
    p_clean: float = 0.50,
    p_awgn: float = 0.35,
    awgn_min: float = 0.05,
    awgn_max: float = 1.50,
    tap_min: float = 0.10,
    tap_max: float = 0.35,
    cfo_max: float = 0.008,
    fading_power: float = 0.03,
) -> np.ndarray:
    """Source-train-only wireless physical channel augmentation preserving joint IQ RMS.

    Applies:
      1) Per-frame random U(1) global carrier phase rotation phi ~ Uniform[0, 2*pi).
      2) Forward channel-bridge mixture:
         - p_clean: phase-rotated clean source frame
         - p_awgn: log-uniform AWGN semigroup eta in [awgn_min, awgn_max]
         - 1 - p_clean - p_awgn: mild 2-tap Rician multipath fading + CFO + mild AWGN
    Never applied to validation, Cp, A, U, or T frames.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != 2 or not np.isfinite(arr).all():
        raise ValueError('Finite (B, 2, L) source IQ batch required')
    n, _, length = arr.shape
    z = arr[:, 0].astype(np.float64) + 1j * arr[:, 1].astype(np.float64)

    # 1) Global U(1) carrier phase rotation (strictly energy-preserving).
    phi = rng.uniform(0.0, 2.0 * math.pi, size=n)
    z = z * np.exp(1j * phi)[:, None]

    # 2) Forward channel-bridge mixture.
    u = rng.random(size=n)
    awgn_mask = (u >= float(p_clean)) & (u < float(p_clean) + float(p_awgn))
    fade_mask = u >= float(p_clean) + float(p_awgn)

    if np.any(awgn_mask):
        idx = np.flatnonzero(awgn_mask)
        m = len(idx)
        log_eta = rng.uniform(math.log(float(awgn_min)), math.log(float(awgn_max)), size=m)
        eta = np.exp(log_eta)
        obs_pow = np.maximum(np.mean(np.abs(z[idx]) ** 2, axis=1), 1e-12)
        sigma = np.sqrt(eta * obs_pow / 2.0)[:, None]
        noise = rng.normal(size=(m, length)) + 1j * rng.normal(size=(m, length))
        z[idx] = z[idx] + sigma * noise

    if np.any(fade_mask):
        idx = np.flatnonzero(fade_mask)
        m = len(idx)
        zf = z[idx].copy()
        delays = rng.integers(1, 4, size=m)
        amps = rng.uniform(float(tap_min), float(tap_max), size=m)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=m)
        taps = amps * np.exp(1j * phases)
        yf = zf.copy()
        for d in (1, 2, 3):
            sel = delays == d
            if np.any(sel):
                yf[sel, d:] = yf[sel, d:] + taps[sel, None] * zf[sel, :-d]
        cfo = rng.uniform(-float(cfo_max), float(cfo_max), size=m)
        t = np.arange(length, dtype=np.float64)[None, :]
        yf = yf * np.exp(1j * 2.0 * math.pi * cfo[:, None] * t)
        sig_pow = np.maximum(np.mean(np.abs(yf) ** 2, axis=1), 1e-12)
        yf = yf / np.sqrt(sig_pow)[:, None]
        if float(fading_power) > 0.0:
            sigma = math.sqrt(float(fading_power) / 2.0)
            yf = yf + sigma * (rng.normal(size=(m, length)) + 1j * rng.normal(size=(m, length)))
        z[idx] = yf

    out = np.stack((z.real, z.imag), axis=1)
    rms = np.sqrt(np.mean(np.sum(out * out, axis=1), axis=1))
    result = np.asarray(out / np.maximum(rms, 1e-8)[:, None, None], dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite physics-augmented source IQ batch')
    return result


def train_cspmnet_source(
    source_x: np.ndarray,
    source_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    cfg: dict,
    out: Path,
    identity: str,
    training_seed: int,
    classes: int,
    role_record: dict | None = None,
) -> Path:
    """Clean source-only supervised CSPMNet training (pure float32, deterministic)."""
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
    max_epochs = int(cfg['cspmnet_max_epochs'])
    patience = int(cfg['cspmnet_patience'])
    min_delta = float(cfg['cspmnet_min_delta'])

    seed_all(int(training_seed))
    model = build_model('cspmnet', int(classes), 128).to(device)
    initial_state = state_hash(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg['cspmnet_lr']),
        weight_decay=float(cfg['cspmnet_weight_decay']),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.5,
        patience=int(cfg.get('cspmnet_sched_patience', 3)),
        min_lr=1e-5,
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
        architecture='cspmnet',
        initialization='random_from_scratch',
        initial_state_sha256=initial_state,
        source_only=True,
        physics_augmentation=False,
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
        ce_sum = 0.0
        correct = 0
        count = 0
        for offset in range(0, len(order), batch_size):
            ix = order[offset:offset + batch_size]
            if len(ix) < 2:
                continue
            xs = torch.from_numpy(np.ascontiguousarray(source_x[ix], dtype=np.float32)).to(device)
            ys = torch.from_numpy(np.asarray(source_y[ix], dtype=np.int64)).to(device)
            optimizer.zero_grad(set_to_none=True)
            z, _ = cspmnet_forward(model, xs)
            loss = torch.nn.functional.cross_entropy(z, ys)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite CSPMNet source CE loss')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError('Nonfinite CSPMNet source gradient')
            optimizer.step()
            ce_sum += float(loss.detach()) * len(ix)
            correct += int((z.detach().argmax(1) == ys).sum())
            count += len(ix)

        vz, _ = infer_cspmnet(model, val_x, device, int(cfg.get('inference_batch', 1024)))
        nll = float((logsumexp(vz.astype(np.float64), axis=1) - vz[np.arange(len(vz)), val_y]).mean())
        val_acc = float((vz.argmax(1) == val_y).mean())
        if not np.isfinite(nll):
            raise FloatingPointError('Nonfinite CSPMNet validation NLL')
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
        if (ep + 1) % 5 == 0 or ep == 0 or bad >= patience or ep + 1 == max_epochs:
            log(f'{out}: epoch {ep + 1}/{max_epochs}, val_nll={nll:.4f}, val_acc={val_acc:.4f}')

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


def train_cspmnet_phy_cdan(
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
    role_record: dict | None = None,
) -> Path:
    """Physics-aware CSPMNet retraining + A-only CDAN warm-started from cspmnet_source.

    Uses ONLY source train (with U(1) + forward channel-bridge aug), clean source val (selection),
    and unlabeled target adaptation pool A (CDAN alignment on 64-d features). Never touches U/T or target labels.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / 'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        rec = read_json(meta)
        assert rec['identity'] == identity and rec['training_seed'] == int(training_seed)
        assert file_hash(out / 'best.pt') == rec['best_sha256']
        return out / 'best.pt'

    batch_size = int(cfg['cspmnet_batch'])
    if adaptation_x is None or len(adaptation_x) < batch_size:
        raise ValueError('Independent unlabeled target A pool of size >= batch_size required')

    device = cfg['device']
    epochs = int(cfg['cspmnet_adapt_epochs'])
    adapt_lr = float(cfg['cspmnet_adapt_lr'])
    dom_lr = float(cfg['cspmnet_domain_lr'])
    dom_weight = float(cfg['cspmnet_domain_weight'])
    grl_gamma = float(cfg['cspmnet_grl_gamma'])

    seed_all(int(training_seed))
    model = load_cspmnet(Path(initial_ckpt), classes, device)
    initial_state = state_hash(model)
    domain = DomainDiscriminator(64, int(classes), int(cfg['cspmnet_domain_hidden'])).to(device)
    optimizer = torch.optim.AdamW(
        [
            dict(params=model.parameters(), lr=adapt_lr),
            dict(params=domain.parameters(), lr=dom_lr),
        ],
        weight_decay=float(cfg['cspmnet_weight_decay']),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=adapt_lr * 0.1)

    history = []
    best = float('inf')
    selected_epoch = None
    start_epoch = 0
    steps = math.ceil(len(source_y) / batch_size)
    started = time.monotonic()

    if (out / 'last.pt').exists():
        saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        assert saved['identity'] == identity
        model.load_state_dict(saved['model'])
        domain.load_state_dict(saved['domain'])
        optimizer.load_state_dict(saved['optimizer'])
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
        initialization='cspmnet_source_checkpoint',
        initial_checkpoint=str(initial_ckpt),
        initial_checkpoint_sha256=file_hash(Path(initial_ckpt)),
        initial_state_sha256=initial_state,
        source_only=False,
        physics_augmentation=True,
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
        order = np.random.default_rng(int(training_seed) + 1000 + ep).permutation(len(source_y))
        totals = dict(source_ce=0.0, domain_loss=0.0, domain_accuracy=0.0)
        count = 0
        for batch_num, offset in enumerate(range(0, len(order), batch_size)):
            ix = order[offset:offset + batch_size]
            if len(ix) < 2:
                continue
            aug_rng = np.random.default_rng(int(training_seed) + 50000 + ep * 10000 + batch_num)
            xs_aug = augment_source_batch_physics(
                source_x[ix],
                aug_rng,
                p_clean=float(cfg.get('phy_aug_p_clean', 0.50)),
                p_awgn=float(cfg.get('phy_aug_p_awgn', 0.35)),
                awgn_min=float(cfg.get('phy_aug_awgn_min', 0.05)),
                awgn_max=float(cfg.get('phy_aug_awgn_max', 1.50)),
            )
            ti = np.random.default_rng(int(training_seed) + 90000 + ep * 10000 + batch_num).choice(len(adaptation_x), len(ix), replace=False)
            xs = torch.from_numpy(xs_aug).to(device)
            ys = torch.from_numpy(np.asarray(source_y[ix], dtype=np.int64)).to(device)
            xt = torch.from_numpy(np.ascontiguousarray(adaptation_x[ti], dtype=np.float32)).to(device)

            progress = (ep * steps + batch_num + 1) / float(max(epochs * steps, 1))
            coeff = 2.0 / (1.0 + math.exp(-grl_gamma * progress)) - 1.0

            optimizer.zero_grad(set_to_none=True)
            z, h = cspmnet_forward(model, torch.cat((xs, xt), dim=0))
            ce = torch.nn.functional.cross_entropy(z[:len(ix)], ys)
            dl, da = domain_loss(domain, h, z, len(ix), coeff)
            loss = ce + dom_weight * dl
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite CSPMNet physics-CDAN loss')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g['params'] if p.grad is not None],
                max_norm=5.0,
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError('Nonfinite CSPMNet physics-CDAN gradient')
            optimizer.step()

            totals['source_ce'] += float(ce.detach()) * len(ix)
            totals['domain_loss'] += float(dl.detach()) * len(ix)
            totals['domain_accuracy'] += float(da.detach()) * len(ix)
            count += len(ix)

        scheduler.step()
        vz, _ = infer_cspmnet(model, val_x, device, int(cfg.get('inference_batch', 1024)))
        nll = float((logsumexp(vz.astype(np.float64), axis=1) - vz[np.arange(len(vz)), val_y]).mean())
        val_acc = float((vz.argmax(1) == val_y).mean())
        if not np.isfinite(nll):
            raise FloatingPointError('Nonfinite CSPMNet adaptation validation NLL')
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
            domain=domain.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            epoch=ep + 1,
            history=history,
            best=best,
            selected_epoch=selected_epoch,
            rng=rng_state(),
            initial_state=initial_state,
        ))
        atomic_json(out / 'history.json', history)
        log(f'{out}: adapt ep {ep + 1}/{epochs}, val_nll={nll:.4f}, val_acc={val_acc:.4f}, dom_loss={rec["domain_loss"]:.4f}')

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
