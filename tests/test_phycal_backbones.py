"""Backbone, domain adaptation loss, and target-label boundary tests."""
from __future__ import annotations

import inspect

import numpy as np
import torch

from cpamc.backbone_training import (
    UnconditionalDomainDiscriminator,
    dann_domain_loss,
    mcc_confusion_loss,
    train_backbone_cdan_student,
    train_backbone_source,
    train_cspmnet_da_matched,
)
from cpamc.mcldnn import MCLDNN, infer_mcldnn, mcldnn_forward
from cpamc.phycal_backbones import (
    prepare_context_gpu,
    prepare_source_base,
    seal_backbone_context,
)


def test_mcldnn_shapes_and_gradients_l128_and_l1024():
    rng = np.random.default_rng(42)
    for length, classes in ((128, 11), (1024, 7)):
        x = rng.normal(size=(6, 2, length)).astype(np.float32)
        rms = np.sqrt(np.mean(np.sum(x * x, axis=1), axis=1))
        x = x / rms[:, None, None]

        model = MCLDNN(classes=classes, length=length)
        model.train()
        t = torch.from_numpy(x)
        y = torch.arange(6, dtype=torch.long) % classes
        z, h = mcldnn_forward(model, t)
        assert z.shape == (6, classes) and h.shape == (6, 128)
        loss = torch.nn.functional.cross_entropy(z, y)
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(np.isfinite(g) and g > 0.0 for g in grad_norms)

        logits_np, feats_np = infer_mcldnn(model, x, device='cpu', batch_size=3)
        assert logits_np.shape == (6, classes) and feats_np.shape == (6, 128)
        assert np.isfinite(logits_np).all() and np.isfinite(feats_np).all()


def test_dann_and_mcc_losses():
    torch.manual_seed(7)
    disc = UnconditionalDomainDiscriminator(dimensions=64, hidden=32)
    feats = torch.randn(16, 64, requires_grad=True)
    dl, da = dann_domain_loss(disc, feats, source_count=8, coefficient=0.5)
    assert torch.isfinite(dl) and 0.0 <= float(da) <= 1.0
    dl.backward()
    assert feats.grad is not None and torch.isfinite(feats.grad).all()

    # MCC loss: lower when target predictions are sharp & orthogonal across classes vs high inter-class confusion
    logits_confused = torch.zeros(16, 7, requires_grad=True)
    loss_conf, purity_conf = mcc_confusion_loss(logits_confused, temperature=2.5)
    assert torch.isfinite(loss_conf) and float(loss_conf.detach()) > 0.5
    loss_conf.backward()
    assert logits_confused.grad is not None and torch.isfinite(logits_confused.grad).all()

    eye_logits = 20.0 * torch.eye(7)[torch.arange(14) % 7]
    loss_pure, purity_pure = mcc_confusion_loss(eye_logits, temperature=2.5)
    assert float(loss_pure.detach()) < float(loss_conf.detach()) and float(purity_pure) > float(purity_conf)


def test_air_gapped_data_contract_signatures():
    """Ensure training and sealing entrypoints do not accept target labels or SNR."""
    forbidden = {'target_y', 'u_labels', 't_labels', 'target_labels', 'target_snr', 'u_snr', 't_snr'}
    for fn in (
        train_backbone_source,
        train_backbone_cdan_student,
        train_cspmnet_da_matched,
        prepare_source_base,
        prepare_context_gpu,
        seal_backbone_context,
    ):
        params = set(inspect.signature(fn).parameters)
        assert not (params & forbidden), f'Forbidden target-label parameter in {fn.__name__}: {params & forbidden}'
