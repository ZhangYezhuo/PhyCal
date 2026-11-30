"""Deterministic wireless-signal channel bridges and active physical probes.

All probes are strictly order-invariant (keyed by canonical sample IDs) and
operate purely as internal scoring/calibration operators without altering
original evaluation waveforms.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.special import softmax

from .noise_calibration import noise_view

# 8-view source physical channel bridge:
# Views 0..5 match the sealed v8/v9 AWGN semigroup exactly.
# Views 6..7 introduce mild/moderate multipath fading + CFO + mild AWGN
# to provide physical support for real OTA impairments (e.g. MIGOU 1m <-> 6m).
CHANNEL_VIEWS: tuple[dict, ...] = (
    dict(name='clean', kind='awgn', power=0.0),
    dict(name='awgn_0p1', kind='awgn', power=0.1),
    dict(name='awgn_0p316', kind='awgn', power=0.316227766),
    dict(name='awgn_1', kind='awgn', power=1.0),
    dict(name='awgn_2', kind='awgn', power=2.0),
    dict(name='awgn_4', kind='awgn', power=4.0),
    dict(name='fading_mild', kind='fading_cfo', power=0.03, tap_min=0.10, tap_max=0.35, cfo_max=0.008),
    dict(name='fading_mod', kind='fading_cfo', power=0.25, tap_min=0.20, tap_max=0.50, cfo_max=0.015),
)

DEFAULT_NRT_ETAS: tuple[float, ...] = (0.1, 0.316227766, 1.0, 3.16227766)
DEFAULT_PHASE_ANGLES: tuple[float, ...] = (
    math.pi / 4.0,
    math.pi / 2.0,
    3.0 * math.pi / 4.0,
    math.pi,
)

SUBSPACE_NAMES: tuple[str, ...] = (
    'toep_noise_floor',
    'toep_snr_proxy',
    'toep_cond_ratio',
    'toep_eff_rank',
    'psd_floor_q10',
    'psd_floor_q25',
    'inst_freq_std',
    'inst_freq_coherence',
    'envelope_iqr_ratio',
)

PHASE_PROBE_NAMES: tuple[str, ...] = (
    'phase_orbit_js',
    'phase_orbit_flip',
    'phase_orbit_score_std',
    'phase_orbit_mi',
)


def nrt_probe_names(eta_grid: tuple[float, ...] = DEFAULT_NRT_ETAS) -> tuple[str, ...]:
    names = []
    for i in range(len(eta_grid)):
        names.extend((f'nrt_ent_{i}', f'nrt_js_{i}', f'nrt_top1_drop_{i}', f'nrt_mc_var_{i}'))
    names.extend(('nrt_slope_ent', 'nrt_auc_js', 'nrt_crit_eta'))
    return tuple(names)


NRT_PROBE_NAMES: tuple[str, ...] = nrt_probe_names(DEFAULT_NRT_ETAS)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over='ignore'):
        x = x.astype(np.uint64, copy=True)
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _id_keyed_standard_normal(ids: np.ndarray, length: int, seed: int, tag: int) -> np.ndarray:
    """Vectorized Box-Muller Gaussian draws keyed solely by canonical sample ID."""
    ids_u64 = np.asarray(ids, dtype=np.uint64)
    if ids_u64.ndim != 1 or not len(ids_u64):
        raise ValueError('Nonempty 1D sample IDs required')
    t = np.arange(length, dtype=np.uint64)[None, :]
    with np.errstate(over='ignore'):
        base = (
            ids_u64[:, None] * np.uint64(0x9E3779B185EBCA87)
            + t * np.uint64(0xC2B2AE3D27D4EB4F)
            + np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF) * np.uint64(0x165667B19E3779F9)
            + np.uint64(int(tag) & 0xFFFFFFFFFFFFFFFF) * np.uint64(0xD6E8FEB86659FD93)
        )
    h1 = _splitmix64(base)
    h2 = _splitmix64(base ^ np.uint64(0xA0761D6478BD642F))
    u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * math.pi * u2
    out = np.empty((len(ids_u64), 2, length), dtype=np.float64)
    out[:, 0, :] = radius * np.cos(angle)
    out[:, 1, :] = radius * np.sin(angle)
    return out


def id_keyed_noise_view(x: np.ndarray, ids: np.ndarray, power: float, seed: int, tag: int) -> np.ndarray:
    """Order- and batch-invariant AWGN probe operator on (N,2,L) IQ frames."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 2 or not np.isfinite(x).all() or power < 0:
        raise ValueError('Finite (N,2,L) frames and nonnegative power required')
    if len(x) != len(ids):
        raise ValueError('Aligned frames and sample IDs required')
    if power == 0.0:
        return x.copy()
    xf = x.astype(np.float64)
    observed = np.mean(np.sum(xf * xf, axis=1), axis=1)
    noise = _id_keyed_standard_normal(ids, x.shape[2], seed, tag)
    scaled = noise * np.sqrt(power * observed / 2.0)[:, None, None]
    out = xf + scaled
    rms = np.sqrt(np.mean(np.sum(out * out, axis=1), axis=1))
    result = np.asarray(out / np.maximum(rms, 1e-8)[:, None, None], dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite noise probe frame')
    return result


def phase_rotate(x: np.ndarray, angle: float) -> np.ndarray:
    """Exact U(1) carrier phase rotation z -> exp(j * angle) * z on (N,2,L)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError('Finite (N,2,L) frames required')
    c, s = math.cos(float(angle)), math.sin(float(angle))
    out = np.empty_like(x, dtype=np.float32)
    out[:, 0, :] = c * x[:, 0, :] - s * x[:, 1, :]
    out[:, 1, :] = s * x[:, 0, :] + c * x[:, 1, :]
    return out


def channel_view(x: np.ndarray, spec: dict, seed: int) -> np.ndarray:
    """Source-only physical channel intervention preserving joint IQ RMS."""
    kind = spec['kind']
    if kind == 'awgn':
        return noise_view(x, float(spec['power']), seed)
    if kind != 'fading_cfo':
        raise ValueError(f'Unknown channel view kind: {kind}')
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 2 or x.shape[2] < 8 or not np.isfinite(x).all():
        raise ValueError('Finite (N,2,L), L>=8 source frames required')
    n, _, length = x.shape
    rng = np.random.default_rng(seed)
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    # Causal 2-tap Rician multipath channel: h[0] = 1, h[delay] = amp * exp(j * phase).
    delays = rng.integers(1, 4, size=n)
    amps = rng.uniform(float(spec['tap_min']), float(spec['tap_max']), size=n)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=n)
    taps = amps * np.exp(1j * phases)
    y = z.copy()
    for d in (1, 2, 3):
        sel = delays == d
        if np.any(sel):
            y[sel, d:] = y[sel, d:] + taps[sel, None] * z[sel, :-d]
    # Bounded carrier frequency offset.
    cfo = rng.uniform(-float(spec['cfo_max']), float(spec['cfo_max']), size=n)
    t = np.arange(length, dtype=np.float64)[None, :]
    y = y * np.exp(1j * 2.0 * math.pi * cfo[:, None] * t)
    # Re-normalize signal power before adding complex Gaussian noise of relative power.
    sig_power = np.maximum(np.mean(np.abs(y) ** 2, axis=1), 1e-12)
    y = y / np.sqrt(sig_power)[:, None]
    power = float(spec['power'])
    if power > 0.0:
        sigma = math.sqrt(power / 2.0)
        y = y + sigma * (rng.normal(size=(n, length)) + 1j * rng.normal(size=(n, length)))
    out = np.stack((y.real, y.imag), axis=1)
    rms = np.sqrt(np.mean(np.sum(out * out, axis=1), axis=1))
    result = np.asarray(out / np.maximum(rms, 1e-8)[:, None, None], dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite fading/CFO source view')
    return result


def subspace_physics_features(x: np.ndarray, order: int = 8) -> np.ndarray:
    """Strictly U(1) phase-invariant Toeplitz subspace & differential-phase features (9-d)."""
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1] != 2 or x.shape[2] <= order or not np.isfinite(x).all():
        raise ValueError(f'Finite (N,2,L) frames with L>{order} required')
    n, _, length = x.shape
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    p = np.maximum(np.mean(np.abs(z) ** 2, axis=1), 1e-12)
    z = z / np.sqrt(p)[:, None]

    # Biased autocorrelation ensures every sample Toeplitz matrix is Hermitian PSD.
    lags = np.empty((n, order), dtype=np.complex128)
    lags[:, 0] = 1.0 + 0.0j
    for k in range(1, order):
        lags[:, k] = np.sum(z[:, k:] * np.conj(z[:, :-k]), axis=1) / float(length)
    idx = np.arange(order)
    diff = idx[:, None] - idx[None, :]
    abs_diff = np.abs(diff)
    toeplitz = lags[:, abs_diff]
    upper = diff < 0
    toeplitz[:, upper] = np.conj(toeplitz[:, upper])
    eigvals = np.maximum(np.linalg.eigvalsh(toeplitz), 0.0)  # ascending: eigvals[:,0] <= ... <= eigvals[:,-1]

    lam_mean = np.maximum(eigvals.mean(axis=1), 1e-12)
    lam_low = 0.5 * (eigvals[:, 0] + eigvals[:, 1])
    lam_high = 0.5 * (eigvals[:, -1] + eigvals[:, -2])
    toep_noise_floor = lam_low / lam_mean
    toep_snr_proxy = np.log((lam_high + 1e-8) / (lam_low + 1e-8))
    toep_cond_ratio = np.log((eigvals[:, -1] + 1e-8) / (eigvals[:, 0] + 1e-8))
    ep = eigvals / np.maximum(eigvals.sum(axis=1, keepdims=True), 1e-12)
    toep_eff_rank = np.exp(-np.sum(ep * np.log(np.maximum(ep, 1e-12)), axis=1)) / float(order)

    spec = np.abs(np.fft.fft(z, axis=1)) ** 2
    spec /= np.maximum(spec.sum(axis=1, keepdims=True), 1e-12)
    psd_floor_q10 = np.quantile(spec, 0.10, axis=1) * float(length)
    psd_floor_q25 = np.quantile(spec, 0.25, axis=1) * float(length)

    # Strictly U(1)-invariant lag-1 phase difference.
    dprod = z[:, 1:] * np.conj(z[:, :-1])
    dphi = np.angle(dprod)
    inst_freq_std = np.std(dphi, axis=1)
    inst_freq_coherence = np.abs(np.mean(np.exp(1j * dphi), axis=1))

    amp = np.abs(z)
    q25, q50, q75 = np.quantile(amp, (0.25, 0.50, 0.75), axis=1)
    envelope_iqr_ratio = (q75 - q25) / np.maximum(q50, 1e-6)

    out = np.column_stack((
        toep_noise_floor,
        toep_snr_proxy,
        toep_cond_ratio,
        toep_eff_rank,
        psd_floor_q10,
        psd_floor_q25,
        inst_freq_std,
        inst_freq_coherence,
        envelope_iqr_ratio,
    )).astype(np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite subspace physics features')
    return out


def _entropy(p: np.ndarray) -> np.ndarray:
    return -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(np.maximum(p, 1e-12) / np.maximum(m, 1e-12)), axis=1)
    kl_qm = np.sum(q * np.log(np.maximum(q, 1e-12) / np.maximum(m, 1e-12)), axis=1)
    return np.maximum(0.5 * (kl_pm + kl_qm), 0.0)


def classifier_probes(
    x: np.ndarray,
    ids: np.ndarray,
    base_logits: np.ndarray,
    score_fn: Callable[[np.ndarray], np.ndarray],
    eta_grid: tuple[float, ...] = DEFAULT_NRT_ETAS,
    phase_angles: tuple[float, ...] = DEFAULT_PHASE_ANGLES,
    mc_draws: int = 2,
    probe_seed: int = 20261120,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute U(1) Phase-Orbit (4-d) and Forward Noise-Response Trajectory (19-d) probes.

    Strictly order- and batch-invariant for any deterministic score_fn.
    """
    x = np.asarray(x, dtype=np.float32)
    ids = np.asarray(ids, dtype=np.int64)
    z0 = np.asarray(base_logits, dtype=np.float64)
    n = len(x)
    if len(ids) != n or len(z0) != n:
        raise ValueError('Aligned frames, IDs, and base logits required')
    if mc_draws < 1 or not len(eta_grid) or not len(phase_angles):
        raise ValueError('Positive mc_draws, eta_grid and phase_angles required')

    p0 = softmax(z0, axis=1)
    top0 = np.argmax(p0, axis=1)
    rows = np.arange(n)
    p0_top = p0[rows, top0]
    h0 = _entropy(p0)

    # 1) U(1) Phase-Orbit probe across deterministic carrier phase rotations.
    orbit_probs = [p0]
    orbit_scores = [-np.log(np.maximum(p0_top, 1e-12))]
    js_list = []
    flip_list = []
    for angle in phase_angles:
        zp = np.asarray(score_fn(phase_rotate(x, angle)), dtype=np.float64)
        pm = softmax(zp, axis=1)
        orbit_probs.append(pm)
        orbit_scores.append(-np.log(np.maximum(pm[rows, top0], 1e-12)))
        js_list.append(_js_divergence(p0, pm))
        flip_list.append((np.argmax(pm, axis=1) != top0).astype(np.float64))
    orbit_stack = np.stack(orbit_probs, axis=0)  # (M+1, N, C)
    p_bar = orbit_stack.mean(axis=0)
    mean_ent = np.mean([_entropy(pm) for pm in orbit_probs], axis=0)
    phase_feats = np.column_stack((
        np.mean(js_list, axis=0),
        np.mean(flip_list, axis=0),
        np.std(np.stack(orbit_scores, axis=0), axis=0),
        np.maximum(_entropy(p_bar) - mean_ent, 0.0),
    )).astype(np.float32)

    # 2) Forward Noise-Response Trajectory (NRT) probe along AWGN semigroup.
    nrt_cols = []
    ent_curve = [h0]
    js_curve = []
    ret_curve = [np.ones(n, dtype=np.float64)]
    for e_idx, eta in enumerate(eta_grid):
        draw_probs = []
        for k in range(mc_draws):
            tag = e_idx * 100 + k + 1
            xp = id_keyed_noise_view(x, ids, float(eta), probe_seed, tag)
            zk = np.asarray(score_fn(xp), dtype=np.float64)
            draw_probs.append(softmax(zk, axis=1))
        ent_k = np.mean([_entropy(pk) for pk in draw_probs], axis=0)
        js_k = np.mean([_js_divergence(p0, pk) for pk in draw_probs], axis=0)
        top1_k = np.mean([pk[rows, top0] for pk in draw_probs], axis=0)
        drop_k = p0_top - top1_k
        if mc_draws >= 2:
            # Mean pairwise TV spread across draws at fixed eta.
            spread = np.zeros(n, dtype=np.float64)
            pairs = 0
            for a in range(mc_draws):
                for b in range(a + 1, mc_draws):
                    spread += 0.5 * np.sum(np.abs(draw_probs[a] - draw_probs[b]), axis=1)
                    pairs += 1
            mc_var = spread / float(pairs)
        else:
            mc_var = np.zeros(n, dtype=np.float64)
        nrt_cols.extend((ent_k, js_k, drop_k, mc_var))
        ent_curve.append(ent_k)
        js_curve.append(js_k)
        ret_curve.append(top1_k / np.maximum(p0_top, 1e-6))

    # Curve summaries: entropy slope vs log(1+eta), integrated JS, and soft critical margin.
    xs = np.log1p(np.r_[0.0, np.asarray(eta_grid, dtype=np.float64)])
    xc = xs - xs.mean()
    denom = float(np.sum(xc * xc))
    ent_mat = np.stack(ent_curve, axis=1)  # (N, 1+M)
    slope_ent = ((ent_mat - ent_mat.mean(axis=1, keepdims=True)) @ xc) / max(denom, 1e-12)
    auc_js = np.mean(np.stack(js_curve, axis=1), axis=1)

    # Interpolated log(1 + eta_half) where retention crosses 0.5 (smooth physical dB margin).
    ret_mat = np.stack(ret_curve, axis=1)  # (N, 1+M)
    max_margin = math.log1p(2.0 * float(max(eta_grid)))
    crit_eta = np.full(n, max_margin, dtype=np.float64)
    found = np.zeros(n, dtype=bool)
    for j in range(1, ret_mat.shape[1]):
        crossed = (~found) & (ret_mat[:, j] <= 0.5)
        if np.any(crossed):
            r_prev = ret_mat[crossed, j - 1]
            r_curr = ret_mat[crossed, j]
            frac = np.clip((r_prev - 0.5) / np.maximum(r_prev - r_curr, 1e-8), 0.0, 1.0)
            crit_eta[crossed] = xs[j - 1] + frac * (xs[j] - xs[j - 1])
            found[crossed] = True

    nrt_cols.extend((slope_ent, auc_js, crit_eta))
    nrt_feats = np.column_stack(nrt_cols).astype(np.float32)

    if not np.isfinite(phase_feats).all() or not np.isfinite(nrt_feats).all():
        raise FloatingPointError('Nonfinite classifier physical probe features')
    return phase_feats, nrt_feats
