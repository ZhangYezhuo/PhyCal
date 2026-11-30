"""Unit tests for native L=1024 Multipath OTA compatibility across backbones and physical probes."""
from __future__ import annotations

import numpy as np
import torch

from cpamc.blindspot_denoiser import CausalBlindSpot1D, blindspot_features
from cpamc.cspmnet_training import cspmnet_forward
from cpamc.models import build_model
from cpamc.noise_calibration import quality_signature
from cpamc.uda_initial import forward as resnet_forward
from cpamc.wireless_probes import CHANNEL_VIEWS, channel_view, subspace_physics_features


def test_native_l1024_models_and_physical_probes():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 2, 1024)).astype(np.float32)
    rms = np.sqrt(np.mean(np.sum(x * x, axis=1), axis=1))
    x = x / rms[:, None, None]

    # ResNet18 & CSPMNet at native L=1024, 7 classes
    rn = build_model('resnet18', 7, 1024).eval()
    cs = build_model('cspmnet', 7, 1024).eval()
    bs = CausalBlindSpot1D(channels=16).eval()
    with torch.inference_mode():
        t = torch.from_numpy(x)
        zr, hr = resnet_forward(rn, t)
        zc, hc = cspmnet_forward(cs, t)
        assert zr.shape == (8, 7) and hr.shape == (8, 512)
        assert zc.shape == (8, 7) and hc.shape == (8, 64)

    q15 = quality_signature(x)
    sub9 = subspace_physics_features(x)
    bs6 = blindspot_features(bs, x, device='cpu', batch_size=4)
    assert q15.shape == (8, 15) and np.isfinite(q15).all()
    assert sub9.shape == (8, 9) and np.isfinite(sub9).all()
    assert bs6.shape == (8, 6) and np.isfinite(bs6).all()

    # Channel views preserve shape and unit RMS at L=1024
    for v_idx, spec in enumerate(CHANNEL_VIEWS):
        xv = channel_view(x, spec, 100 + v_idx)
        assert xv.shape == x.shape and np.isfinite(xv).all()
        v_rms = np.sqrt(np.mean(np.sum(xv.astype(np.float64) ** 2, axis=1), axis=1))
        assert np.allclose(v_rms, 1.0, atol=1e-4)
