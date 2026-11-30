"""Strictly J-invariant 1D blind-spot self-supervised signal-noise decomposition.

Uses split causal-left and causal-right dilated 1D convolutions fused strictly
via 1x1 convolutions so output s_hat[t] never observes input x[t] (exact
d s_hat[t] / d x[t] == 0). Trained purely on unlabeled source + target A I/Q
frames; original test waveforms are never replaced by denoised reconstructions.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .training import seed_all, save_checkpoint, rng_state, restore_rng
from .utils import atomic_json, read_json, file_hash, log

BLINDSPOT_NAMES: tuple[str, ...] = (
    'blind_snr_log',
    'blind_resid_power',
    'blind_resid_whiteness_lag1',
    'blind_resid_whiteness_lag2',
    'blind_resid_spec_flatness',
    'blind_pred_corr',
)


class _CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class _DirectionalBranch(nn.Module):
    """Strictly causal branch whose output at t depends ONLY on x[0..t-1]."""

    def __init__(self, channels: int = 32):
        super().__init__()
        self.c1 = _CausalConv1d(2, channels, kernel_size=3, dilation=1)
        self.c2 = _CausalConv1d(channels, channels, kernel_size=3, dilation=2)
        self.c3 = _CausalConv1d(channels, channels, kernel_size=3, dilation=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shift right by 1 so index t sees only indices < t.
        shifted = F.pad(x[..., :-1], (1, 0))
        h = F.silu(self.c1(shifted))
        h = h + F.silu(self.c2(h))
        h = h + F.silu(self.c3(h))
        return h


class CausalBlindSpot1D(nn.Module):
    """Strictly J-invariant 1D blind-spot denoiser for (B, 2, L) baseband I/Q."""

    def __init__(self, channels: int = 32):
        super().__init__()
        self.channels = int(channels)
        self.left = _DirectionalBranch(channels)
        self.right = _DirectionalBranch(channels)
        self.head = nn.Sequential(
            nn.Conv1d(2 * channels, channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(channels, 2, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1] != 2:
            raise ValueError(f'Expected (B,2,L) IQ tensor, got {tuple(x.shape)}')
        hl = self.left(x)
        hr = torch.flip(self.right(torch.flip(x, dims=(-1,))), dims=(-1,))
        return self.head(torch.cat((hl, hr), dim=1))


def _random_phase_augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    angles = torch.rand((len(x), 1), generator=generator, device=x.device, dtype=x.dtype) * (2.0 * math.pi)
    c = torch.cos(angles)
    s = torch.sin(angles)
    i = c * x[:, 0, :] - s * x[:, 1, :]
    q = s * x[:, 0, :] + c * x[:, 1, :]
    return torch.stack((i, q), dim=1)


def train_blindspot(
    source_unlabeled_x: np.ndarray,
    target_a_x: np.ndarray,
    cfg: dict,
    out: Path,
    identity: str,
    seed: int,
) -> Path:
    """Self-supervised unlabeled training on source subset + independent target A."""
    sx = np.asarray(source_unlabeled_x, dtype=np.float32)
    ax = np.asarray(target_a_x, dtype=np.float32)
    if sx.ndim != 3 or sx.shape[1] != 2 or ax.ndim != 3 or ax.shape[1] != 2:
        raise ValueError('Unlabeled (N,2,L) source and target A IQ arrays required')
    if not np.isfinite(sx).all() or not np.isfinite(ax).all():
        raise ValueError('Finite IQ arrays required for blind-spot training')

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / 'training.json'
    if meta.exists() and read_json(meta).get('status') == 'complete':
        record = read_json(meta)
        assert record['identity'] == identity and file_hash(out / 'best.pt') == record['best_sha256']
        return out / 'best.pt'

    seed_all(seed)
    device = cfg['device']
    channels = int(cfg.get('blindspot_channels', 32))
    epochs = int(cfg.get('blindspot_epochs', 30))
    batch_size = int(cfg.get('blindspot_batch', 128))
    lr = float(cfg.get('blindspot_lr', 2e-3))
    wd = float(cfg.get('blindspot_weight_decay', 1e-4))

    model = CausalBlindSpot1D(channels=channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # Balanced pool: 85% fit / 15% unlabeled self-prediction validation split.
    rng_split = np.random.default_rng(seed + 77)
    s_perm = rng_split.permutation(len(sx))
    a_perm = rng_split.permutation(len(ax))
    s_val_n = max(1, int(0.15 * len(sx)))
    a_val_n = max(1, int(0.15 * len(ax)))
    fit_x = np.concatenate((sx[s_perm[s_val_n:]], ax[a_perm[a_val_n:]]), axis=0)
    val_x = np.concatenate((sx[s_perm[:s_val_n]], ax[a_perm[:a_val_n]]), axis=0)
    tfit = torch.as_tensor(fit_x, device=device)
    tval = torch.as_tensor(val_x, device=device)

    history = []
    start = 0
    best = float('inf')
    selected = None
    if (out / 'last.pt').exists():
        saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        assert saved['identity'] == identity
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'])
        history = saved['history']
        start = saved['epoch']
        best = saved['best']
        selected = saved['selected_epoch']

    atomic_json(meta, dict(
        status='running',
        identity=identity,
        seed=seed,
        channels=channels,
        source_unlabeled_frames=len(sx),
        target_A_frames=len(ax),
        labels_used=False,
        target_U_T_inputs_used=False,
        strictly_j_invariant=True,
    ))

    margin = 4
    for ep in range(start, epochs):
        model.train()
        order = np.random.default_rng(seed + ep).permutation(len(fit_x))
        gen = torch.Generator(device=device).manual_seed(seed + 5000 + ep)
        train_loss = 0.0
        count = 0
        for offset in range(0, len(order), batch_size):
            ix = torch.as_tensor(order[offset:offset + batch_size], device=device)
            xb = _random_phase_augment(tfit[ix], gen)
            pred = model(xb)
            loss = F.mse_loss(pred[..., margin:-margin], xb[..., margin:-margin])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite blind-spot training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError('Nonfinite blind-spot gradient')
            optimizer.step()
            train_loss += float(loss.detach()) * len(ix)
            count += len(ix)

        model.eval()
        val_loss = 0.0
        vcount = 0
        with torch.inference_mode():
            for offset in range(0, len(val_x), 512):
                xb = tval[offset:offset + 512]
                pred = model(xb)
                vl = F.mse_loss(pred[..., margin:-margin], xb[..., margin:-margin])
                val_loss += float(vl) * len(xb)
                vcount += len(xb)
        val_mse = val_loss / vcount
        if not np.isfinite(val_mse):
            raise FloatingPointError('Nonfinite blind-spot validation MSE')
        if val_mse < best:
            best = val_mse
            selected = ep + 1
            save_checkpoint(out / 'best.pt', dict(
                model=model.state_dict(),
                channels=channels,
                identity=identity,
                epoch=ep + 1,
                val_mse=val_mse,
            ))
        history.append(dict(epoch=ep + 1, train_mse=train_loss / count, val_mse=val_mse))
        save_checkpoint(out / 'last.pt', dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            rng=rng_state(),
            history=history,
            epoch=ep + 1,
            best=best,
            selected_epoch=selected,
            identity=identity,
        ))
        atomic_json(out / 'history.json', history)
        if ep == 0 or (ep + 1) % 15 == 0:
            log(f'{out}: epoch {ep + 1}/{epochs}, blind-spot val MSE={val_mse:.5f}')

    record = read_json(meta)
    record.update(
        status='complete',
        epochs=len(history),
        selected_epoch=selected,
        best_val_mse=best,
        best_sha256=file_hash(out / 'best.pt'),
        history=history,
    )
    atomic_json(meta, record)
    del model, optimizer, tfit, tval
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return out / 'best.pt'


def load_blindspot(checkpoint: Path, device: str) -> CausalBlindSpot1D:
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = CausalBlindSpot1D(channels=int(saved['channels'])).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    return model


def blindspot_features(checkpoint_or_model, x: np.ndarray, device: str = 'cpu', batch_size: int = 1024) -> np.ndarray:
    """Extract 6-d label-free signal-noise decomposition & residual whiteness features."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 2 or x.shape[2] < 16 or not np.isfinite(x).all():
        raise ValueError('Finite (N,2,L), L>=16 IQ array required')
    if isinstance(checkpoint_or_model, (str, Path)):
        model = load_blindspot(Path(checkpoint_or_model), device)
        owned = True
    else:
        model = checkpoint_or_model
        model.eval()
        owned = False

    preds = []
    with torch.inference_mode():
        for offset in range(0, len(x), batch_size):
            xb = torch.as_tensor(x[offset:offset + batch_size], device=device)
            preds.append(model(xb).cpu().numpy())
    if owned:
        del model
    s_hat = np.concatenate(preds, axis=0)

    margin = 4
    z = x[:, 0, margin:-margin].astype(np.float64) + 1j * x[:, 1, margin:-margin].astype(np.float64)
    s = s_hat[:, 0, margin:-margin].astype(np.float64) + 1j * s_hat[:, 1, margin:-margin].astype(np.float64)
    w = z - s

    pz = np.maximum(np.mean(np.abs(z) ** 2, axis=1), 1e-12)
    ps = np.mean(np.abs(s) ** 2, axis=1)
    pw = np.mean(np.abs(w) ** 2, axis=1)

    blind_snr_log = np.log((ps + 1e-6) / (pw + 1e-6))
    blind_resid_power = pw / pz
    w_denom = np.maximum(pw, 1e-8)
    whiteness_1 = np.abs(np.mean(w[:, 1:] * np.conj(w[:, :-1]), axis=1)) / w_denom
    whiteness_2 = np.abs(np.mean(w[:, 2:] * np.conj(w[:, :-2]), axis=1)) / w_denom
    spec_w = np.abs(np.fft.fft(w, axis=1)) ** 2
    spec_flatness = np.exp(np.mean(np.log(spec_w + 1e-12), axis=1)) / np.maximum(np.mean(spec_w, axis=1), 1e-12)
    pred_corr = np.mean(np.real(z * np.conj(s)), axis=1) / np.sqrt(np.maximum(pz * ps, 1e-12))

    out = np.column_stack((
        blind_snr_log,
        blind_resid_power,
        whiteness_1,
        whiteness_2,
        spec_flatness,
        pred_corr,
    )).astype(np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite blind-spot decomposition features')
    return out
