"""Comprehensive unit and synthetic integration tests for PhyCal-CP (closed-set v10)."""
import math
import numpy as np
import pytest
import torch
from scipy.special import softmax

from cpamc.wireless_probes import (
    CHANNEL_VIEWS,
    channel_view,
    id_keyed_noise_view,
    phase_rotate,
    subspace_physics_features,
    classifier_probes,
)
from cpamc.blindspot_denoiser import CausalBlindSpot1D, train_blindspot, blindspot_features
from cpamc.phycal_conformal import (
    HEADS,
    TOTAL_PHYS_DIM,
    head_spec,
    select_head_inputs,
    kfold_base_splits,
    PhyCalRankHead,
    tail_weighted_rps,
    blackwell_monotonicity_loss,
    train_fold_head,
    predict_fold_rank_probs,
    fit_physical_weights,
    pivotal_scores,
    phycal_calibration_records,
)
from cpamc.rank_calibration import true_ranks, rank_to_class
from cpamc.unlabeled_cdf import scores_from_logits, cdf_mass
from cpamc.uda_shift_baselines import decode_threshold


def _make_iq(n: int = 32, length: int = 128, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 6 * math.pi, length)[None, :]
    freq = rng.uniform(0.5, 2.0, size=(n, 1))
    phase = rng.uniform(0, 2 * math.pi, size=(n, 1))
    sig = np.exp(1j * (freq * t + phase)) + 0.15 * (rng.normal(size=(n, length)) + 1j * rng.normal(size=(n, length)))
    x = np.stack((sig.real, sig.imag), axis=1)
    rms = np.sqrt(np.mean(np.sum(x * x, axis=1), axis=1))
    return (x / rms[:, None, None]).astype(np.float32)


def test_blindspot_is_strictly_j_invariant():
    torch.manual_seed(0)
    model = CausalBlindSpot1D(channels=16).eval()
    x = torch.randn(4, 2, 64)
    with torch.inference_mode():
        y_base = model(x)
        for pos in (0, 1, 17, 31, 62, 63):
            x_pert = x.clone()
            x_pert[:, :, pos] += 1000.0
            y_pert = model(x_pert)
            # Output at pos must NOT change at all when input at pos is perturbed by +1000.
            assert torch.max(torch.abs(y_pert[:, :, pos] - y_base[:, :, pos])).item() < 1e-6
            # Neighbor outputs SHOULD respond to the perturbation (non-trivial network).
            neighbor = pos + 1 if pos < 63 else pos - 1
            assert torch.max(torch.abs(y_pert[:, :, neighbor] - y_base[:, :, neighbor])).item() > 1e-3


def test_subspace_features_are_strictly_u1_phase_invariant():
    x = _make_iq(24, 128, seed=11)
    base = subspace_physics_features(x)
    assert base.shape == (24, 9) and np.isfinite(base).all()
    for angle in (0.37, math.pi / 2, 2.13, -1.41):
        rot = subspace_physics_features(phase_rotate(x, angle))
        np.testing.assert_allclose(rot, base, atol=1e-5, rtol=1e-5)


def test_channel_views_preserve_clean_and_rms():
    x = _make_iq(20, 128, seed=19)
    v0 = channel_view(x, CHANNEL_VIEWS[0], seed=123)
    np.testing.assert_array_equal(v0, x)
    for idx, spec in enumerate(CHANNEL_VIEWS[1:], 1):
        xv = channel_view(x, spec, seed=123 + idx)
        assert xv.shape == x.shape and xv.dtype == np.float32 and np.isfinite(xv).all()
        rms = np.sqrt(np.mean(np.sum(xv.astype(np.float64) ** 2, axis=1), axis=1))
        np.testing.assert_allclose(rms, np.ones(len(x)), atol=1e-5)


def test_classifier_probes_are_strictly_order_and_batch_invariant():
    x = _make_iq(16, 128, seed=23)
    ids = np.arange(500, 516, dtype=np.int64)
    w = np.random.default_rng(3).normal(size=(256, 5)).astype(np.float32)

    def score_fn(arr):
        return arr.reshape(len(arr), -1) @ w

    z0 = score_fn(x)
    ph1, nrt1 = classifier_probes(x, ids, z0, score_fn, probe_seed=999)
    assert ph1.shape == (16, 4) and nrt1.shape == (16, 19)

    perm = np.random.default_rng(5).permutation(16)
    ph2, nrt2 = classifier_probes(x[perm], ids[perm], z0[perm], score_fn, probe_seed=999)
    np.testing.assert_allclose(ph2, ph1[perm], atol=1e-6)
    np.testing.assert_allclose(nrt2, nrt1[perm], atol=1e-6)

    # Single-frame slicing must match full-batch values.
    ph_single, nrt_single = classifier_probes(x[3:4], ids[3:4], z0[3:4], score_fn, probe_seed=999)
    np.testing.assert_allclose(ph_single[0], ph1[3], atol=1e-6)
    np.testing.assert_allclose(nrt_single[0], nrt1[3], atol=1e-6)


def test_kfold_splits_are_disjoint_exhaustive_and_order_invariant():
    cp = np.arange(1000, 2024, dtype=np.int64)
    s1 = kfold_base_splits(cp, n_folds=5, seed=42)
    s2 = kfold_base_splits(cp[::-1], n_folds=5, seed=42)
    assert len(s1) == 5
    oofs = []
    for a, b in zip(s1, s2):
        for key in ('fit_ids', 'selection_ids', 'oof_ids'):
            np.testing.assert_array_equal(a[key], b[key])
        assert not np.intersect1d(a['fit_ids'], a['oof_ids']).size
        assert not np.intersect1d(a['selection_ids'], a['oof_ids']).size
        assert not np.intersect1d(a['fit_ids'], a['selection_ids']).size
        oofs.append(a['oof_ids'])
    np.testing.assert_array_equal(np.sort(np.concatenate(oofs)), cp)


def test_tail_weighted_rps_is_strictly_proper():
    rng = np.random.default_rng(31)
    n, c = 20000, 6
    s = np.sort(rng.uniform(0.05, 5.0, size=(n, c)), axis=1)
    true_p = softmax(-0.7 * s, axis=1)
    # Sample ranks from true_p.
    u = rng.uniform(size=n)
    ranks = np.argmax(np.cumsum(true_p, axis=1) >= u[:, None], axis=1)
    ts = torch.as_tensor(s, dtype=torch.float64)
    tr = torch.as_tensor(ranks, dtype=torch.long)
    true_logits = torch.log(torch.as_tensor(true_p, dtype=torch.float64).clamp(min=1e-12))
    loss_true = float(tail_weighted_rps(true_logits, ts, tr, tail_weight=3.0))
    for scale in (0.5, 1.5, 2.5):
        loss_wrong = float(tail_weighted_rps(true_logits * scale, ts, tr, tail_weight=3.0))
        assert loss_true < loss_wrong


def test_blackwell_monotonicity_loss_zero_when_ordered_positive_when_inverted():
    # Clean has higher mass on rank 0 than noisy -> ordered -> loss == 0.
    z_clean = torch.tensor([[3.0, 0.5, -1.0, -2.0], [2.5, 0.2, -0.5, -1.5]], requires_grad=True)
    z_noisy = torch.tensor([[0.5, 0.4, 0.3, 0.2], [0.2, 0.3, 0.4, 0.5]], requires_grad=True)
    loss_ok = blackwell_monotonicity_loss(z_clean, z_noisy, margin=0.02)
    assert float(loss_ok.detach()) == 0.0
    # Swap clean and noisy -> violates stochastic dominance -> loss > 0 with finite gradients.
    loss_bad = blackwell_monotonicity_loss(z_noisy, z_clean, margin=0.02)
    assert float(loss_bad.detach()) > 0.01
    loss_bad.backward()
    assert torch.isfinite(z_clean.grad).all() and torch.isfinite(z_noisy.grad).all()


def test_ess_tempered_pbdr_weights_respect_base_ess_floor():
    rng = np.random.default_rng(42)
    n_base, n_views, d = 128, 4, 8
    # Construct shifted source views where view 3 matches target A while views 0-2 are far away.
    z_views = np.concatenate([rng.normal(loc=v * 2.0, scale=0.8, size=(n_base, d)) for v in range(n_views)], axis=0)
    z_a = rng.normal(loc=6.0, scale=0.8, size=(128, d))
    base_idx = np.tile(np.arange(n_base), n_views)
    w, diag = fit_physical_weights(z_views, base_idx, z_a, n_views=n_views, min_ess_base=64.0, seed=42)
    assert np.isclose(w.sum(), 1.0, atol=1e-12) and (w >= 0).all()
    assert diag['ess_base'] >= 64.0 - 1e-3
    # Target A matches view 3, so view 3 must receive the largest weight share.
    assert diag['view_weights'][3] > diag['view_weights'][0]


def test_pivotal_scores_achieve_conditional_uniformity_across_heteroscedastic_snrs():
    rng = np.random.default_rng(101)
    n_low, n_high, c = 2500, 2500, 6
    # Low-SNR frames have flatter true posteriors; high-SNR frames have sharp posteriors.
    z_low = rng.normal(scale=0.6, size=(n_low, c))
    z_high = rng.normal(scale=3.5, size=(n_high, c))
    z = np.concatenate((z_low, z_high), axis=0)
    s = scores_from_logits(z)
    q = softmax(z, axis=1)
    u = rng.uniform(size=len(z))
    y = np.argmax(np.cumsum(q, axis=1) >= u[:, None], axis=1)
    ids = np.arange(len(z), dtype=np.int64)

    piv = pivotal_scores(s, q, ids, seed=77)
    assert (piv >= 0.0).all() and (piv <= 1.0).all()
    cov_low = float(np.mean(piv[:n_low][np.arange(n_low), y[:n_low]] <= 0.90))
    cov_high = float(np.mean(piv[n_low:][np.arange(n_high), y[n_low:]] <= 0.90))
    # Both heteroscedastic regimes achieve ~90% conditional coverage under the exact same threshold 0.90!
    assert abs(cov_low - 0.90) < 0.02 and abs(cov_high - 0.90) < 0.02


def test_blindspot_training_and_fold_resume_and_calibration_boundary(tmp_path):
    torch.set_num_threads(1)
    sx = _make_iq(48, 64, seed=1)
    ax = _make_iq(32, 64, seed=2)
    cfg = dict(
        device='cpu',
        blindspot_channels=8,
        blindspot_epochs=3,
        blindspot_batch=16,
        blindspot_lr=1e-3,
        blindspot_weight_decay=1e-4,
        head_epochs=5,
        minimum_epochs=3,
        warmup_epochs=1,
        source_patience=2,
        source_min_delta=1e-5,
        head_batch=16,
        head_learning_rate=2e-3,
        head_weight_decay=1e-4,
        content_hidden=16,
        phys_hidden=8,
        rank_nll_weight=0.01,
        mono_weight=0.5,
        mono_margin=0.02,
    )
    bs_ckpt = train_blindspot(sx, ax, cfg, tmp_path / 'bs', 'id1', seed=42)
    bf = blindspot_features(bs_ckpt, ax, device='cpu')
    assert bf.shape == (32, 6) and np.isfinite(bf).all()

    # Verify fold head training, cf_v5feat A-invariance, and phycal_calibration_records output structure.
    rng = np.random.default_rng(13)
    n_fit, n_val, n_a, c = 24, 12, 24, 4
    fc = rng.normal(size=(8, n_fit, 16)).astype(np.float32)
    fp = rng.normal(size=(8, n_fit, TOTAL_PHYS_DIM)).astype(np.float32)
    fs = np.stack([scores_from_logits(rng.normal(size=(n_fit, c))) for _ in range(8)]).astype(np.float32)
    fy = rng.integers(0, c, size=n_fit)
    fr = np.stack([true_ranks(fs[v], fy) for v in range(8)])

    vc = rng.normal(size=(8, n_val, 16)).astype(np.float32)
    vp = rng.normal(size=(8, n_val, TOTAL_PHYS_DIM)).astype(np.float32)
    vs = np.stack([scores_from_logits(rng.normal(size=(n_val, c))) for _ in range(8)]).astype(np.float32)
    vy = rng.integers(0, c, size=n_val)
    vr = np.stack([true_ranks(vs[v], vy) for v in range(8)])

    ac = rng.normal(size=(n_a, 16)).astype(np.float32)
    ap = rng.normal(size=(n_a, TOTAL_PHYS_DIM)).astype(np.float32)
    anc = rng.normal(size=(2, n_a, 16)).astype(np.float32)
    anp = rng.normal(size=(2, n_a, TOTAL_PHYS_DIM)).astype(np.float32)

    # cf_v5feat must be strictly invariant to target A and extra views 6..7.
    fc0, fp0 = select_head_inputs(fc, fp, 'cf_v5feat')
    vc0, vp0 = select_head_inputs(vc, vp, 'cf_v5feat')
    ac0, ap0 = select_head_inputs(ac, ap, 'cf_v5feat')
    anc0, anp0 = select_head_inputs(anc, anp, 'cf_v5feat')
    p1 = train_fold_head(fc0, fp0, fs, fr, vc0, vp0, vs, vr, ac0, ap0, anc0, anp0, cfg, tmp_path / 'h1', 'id1', 42, 'cf_v5feat')
    fc0_mod, fp0_mod = fc0.copy(), fp0.copy()
    fc0_mod[6:] *= 100.0
    fp0_mod[6:] *= 100.0
    p2 = train_fold_head(fc0_mod, fp0_mod, fs, fr, vc0, vp0, vs, vr, ac0 * 50.0, ap0 * 50.0, anc0 * 50.0, anp0 * 50.0, cfg, tmp_path / 'h2', 'id1', 42, 'cf_v5feat')
    w1 = torch.load(p1, map_location='cpu', weights_only=False)['model']
    w2 = torch.load(p2, map_location='cpu', weights_only=False)['model']
    for k in w1:
        assert torch.equal(w1[k], w2[k])

    # phy_full training & prediction + calibration records check.
    fcf, fpf = select_head_inputs(fc, fp, 'phy_full')
    vcf, vpf = select_head_inputs(vc, vp, 'phy_full')
    acf, apf = select_head_inputs(ac, ap, 'phy_full')
    ancf, anpf = select_head_inputs(anc, anp, 'phy_full')
    pf_ckpt = train_fold_head(fcf, fpf, fs, fr, vcf, vpf, vs, vr, acf, apf, ancf, anpf, cfg, tmp_path / 'hf', 'id1', 42, 'phy_full')
    q_pred = predict_fold_rank_probs(pf_ckpt, acf, apf, device='cpu')
    assert q_pred.shape == (n_a, c) and np.allclose(q_pred.sum(1), 1.0, atol=1e-6)

    # Check calibration_records outputs 4 heads x 4 variants x 3 nominals = 48 records.
    u_s = scores_from_logits(rng.normal(size=(n_a, c)))
    u_ids = np.arange(100, 100 + n_a, dtype=np.int64)
    u_q = {h: rank_to_class(q_pred, u_s) for h in HEADS}
    c_s = fs[0].astype(np.float64)
    c_ids = np.arange(n_fit, dtype=np.int64)
    c_q = {h: softmax(rng.normal(size=(n_fit, c)), axis=1) for h in HEADS}
    all_s = {h: np.tile(c_s, (2, 1)) for h in HEADS}
    all_y = {h: np.tile(fy, 2) for h in HEADS}
    all_id = {h: np.tile(c_ids, 2) for h in HEADS}
    all_q = {h: np.tile(c_q[h], (2, 1)) for h in HEADS}
    pw = {h: np.full(2 * n_fit, 1.0 / (2 * n_fit)) for h in HEADS}
    pd = {h: dict(tau=1.0, ess_base=float(n_fit), n_views=2) for h in HEADS}
    recs, _ = phycal_calibration_records(
        'split_cdan', u_s, u_ids, u_q, c_s, fy, c_ids, c_q,
        all_s, all_y, all_id, all_q, pw, pd, [0.8, 0.9, 0.95], pivotal_seed=123,
    )
    assert len(recs) == 4 * 4 * 3
    assert sum(r['score_space'] == 'pivotal' for r in recs) == 4 * 3
    assert all(np.isfinite(decode_threshold(r)) or r['threshold_kind'] == 'positive_infinity' for r in recs)
