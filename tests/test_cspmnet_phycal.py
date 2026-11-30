"""Unit tests for Phase 4 CSPMNet training, physics augmentation, and calibration boundaries."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cpamc.cspmnet_training import (
    cspmnet_forward,
    infer_cspmnet,
    augment_source_batch_physics,
    train_cspmnet_source,
    train_cspmnet_phy_cdan,
)
from cpamc.cspmnet_phyadapt import cspm_baseline_records, CSPM_BASELINES
from cpamc.models import build_model
from cpamc.training import seed_all
from cpamc.unlabeled_cdf import scores_from_logits


def _synthetic_iq(n: int, classes: int = 11, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(128, dtype=np.float64)[None, :]
    y = rng.integers(0, classes, size=n, dtype=np.int64)
    freq = 0.02 + 0.03 * y[:, None]
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1))
    z = np.exp(1j * (2.0 * np.pi * freq * t + phase)) + 0.35 * (
        rng.normal(size=(n, 128)) + 1j * rng.normal(size=(n, 128))
    )
    iq = np.stack((z.real, z.imag), axis=1)
    rms = np.sqrt(np.mean(np.sum(iq * iq, axis=1), axis=1))
    return (iq / rms[:, None, None]).astype(np.float32), y


def test_cspmnet_forward_and_deterministic_inference():
    seed_all(123)
    x, _ = _synthetic_iq(12, classes=11, seed=1)
    model = build_model('cspmnet', 11, 128)
    model.eval()
    z1, h1 = infer_cspmnet(model, x, device='cpu', batch_size=5)
    z2, h2 = infer_cspmnet(model, x, device='cpu', batch_size=12)
    assert z1.shape == (12, 11) and h1.shape == (12, 64)
    np.testing.assert_allclose(z1, z2, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(h1, h2, atol=1e-5, rtol=1e-5)


def test_physics_source_augmentation_preserves_rms_and_determinism():
    x, _ = _synthetic_iq(64, classes=11, seed=2)
    x_copy = x.copy()
    out1 = augment_source_batch_physics(x, np.random.default_rng(77))
    out2 = augment_source_batch_physics(x, np.random.default_rng(77))
    np.testing.assert_array_equal(x, x_copy)
    np.testing.assert_array_equal(out1, out2)
    rms = np.sqrt(np.mean(np.sum(out1.astype(np.float64) ** 2, axis=1), axis=1))
    np.testing.assert_allclose(rms, np.ones(64), atol=1e-5)
    assert np.isfinite(out1).all()


def test_train_cspmnet_source_and_phy_cdan_tiny_cpu(tmp_path: Path):
    sx, sy = _synthetic_iq(48, classes=11, seed=10)
    vx, vy = _synthetic_iq(24, classes=11, seed=11)
    ax, _ = _synthetic_iq(32, classes=11, seed=12)
    cfg = dict(
        device='cpu',
        cspmnet_batch=16,
        inference_batch=32,
        cspmnet_lr=1e-3,
        cspmnet_weight_decay=1e-4,
        cspmnet_max_epochs=2,
        cspmnet_patience=2,
        cspmnet_min_delta=1e-4,
        cspmnet_sched_patience=1,
        cspmnet_adapt_epochs=2,
        cspmnet_adapt_lr=3e-4,
        cspmnet_domain_lr=3e-4,
        cspmnet_domain_hidden=64,
        cspmnet_domain_weight=0.5,
        cspmnet_grl_gamma=10.0,
    )
    src_ckpt = train_cspmnet_source(sx, sy, vx, vy, cfg, tmp_path / 'src', 'test_id', 42, 11)
    assert src_ckpt.exists()
    phy_ckpt = train_cspmnet_phy_cdan(sx, sy, vx, vy, ax, src_ckpt, cfg, tmp_path / 'phy', 'test_id', 43, 11)
    assert phy_ckpt.exists()
    # Reuse path must pass hash checks without retraining.
    assert train_cspmnet_source(sx, sy, vx, vy, cfg, tmp_path / 'src', 'test_id', 42, 11) == src_ckpt
    assert train_cspmnet_phy_cdan(sx, sy, vx, vy, ax, src_ckpt, cfg, tmp_path / 'phy', 'test_id', 43, 11) == phy_ckpt


def test_cspm_baseline_records_valid():
    rng = np.random.default_rng(5)
    src_z = rng.normal(size=(64, 11))
    src_s = scores_from_logits(src_z)
    src_y = rng.integers(0, 11, size=64)
    src_ids = np.arange(64, dtype=np.int64)
    u_z = rng.normal(size=(48, 11))
    u_s = scores_from_logits(u_z)
    sfcp_u = rng.integers(0, 11, size=48)
    recs = cspm_baseline_records('cspmnet_phy_cdan', src_s, src_y, src_ids, u_z, u_s, sfcp_u, [0.8, 0.9, 0.95])
    assert len(recs) == len(CSPM_BASELINES) * 3
    assert {r['method'] for r in recs} == set(CSPM_BASELINES)
    assert all(r['scorer'] == 'cspmnet_phy_cdan' and r['budget'] == 0 for r in recs)
