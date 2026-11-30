"""Unit tests for PhyCal-CP v11: Semigroup View-Simplex PB-DR, nested OOF pure-RPS
view recalibration, and signal-physics SNR-Adaptive LAC.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import softmax

from cpamc.phycal_conformal import kfold_base_splits, TOTAL_PHYS_DIM
from cpamc.view_mixture import (
    v11_head_spec,
    compute_snr_shift_delta,
    fit_view_classifier,
    predict_view_posterior,
    solve_view_simplex_em,
    fit_semigroup_simplex_weights,
    nested_oof_rps_recalibrate,
    fit_snr_quantile_oof,
    snr_adaptive_scores,
    v11_calibration_records,
)
from cpamc.rank_calibration import rank_to_class, true_ranks


def _synthetic_phys(n_views: int = 8, n_base: int = 120, seed: int = 7) -> np.ndarray:
    """Create synthetic (V, N, 53) physical arrays with monotonic SNR across views."""
    rng = np.random.default_rng(seed)
    phys = rng.normal(0.0, 0.3, size=(n_views, n_base, TOTAL_PHYS_DIM)).astype(np.float64)
    # Place clear view-separated signal in subspace (15..23) and blindspot (47..52), monotonic SNR in col 16 & 47.
    for v in range(n_views):
        snr_level = 4.0 - 0.8 * v
        phys[v, :, 15:24] += snr_level * 0.6
        phys[v, :, 47:53] += snr_level * 0.8
        phys[v, :, 16] = snr_level + rng.normal(0.0, 0.25, size=n_base)
        phys[v, :, 47] = snr_level + rng.normal(0.0, 0.25, size=n_base)
        # Also give v5_quality cols 9 & 13 monotonic trend.
        phys[v, :, 9] = snr_level + rng.normal(0.0, 0.25, size=n_base)
        phys[v, :, 13] = -snr_level + rng.normal(0.0, 0.25, size=n_base)
    return phys


def test_semigroup_projection_same_and_upward_vs_downward():
    phys = _synthetic_phys(n_views=8, n_base=160, seed=11)
    rng = np.random.default_rng(12)

    # 1) Same-domain target A == clean view 0 -> delta_snr ~ 0 >= -0.25 -> exact e_0!
    a_same = phys[0] + rng.normal(0.0, 0.05, size=phys[0].shape)
    w_same, d_same, _ = fit_semigroup_simplex_weights(phys, a_same, 'phy_full', seed=101, device='cpu')
    assert d_same['semigroup_projected_clean'] is True
    assert d_same['view_weights'][0] == pytest.approx(1.0)
    assert sum(d_same['view_weights'][1:]) == pytest.approx(0.0)
    assert d_same['ess_base'] == pytest.approx(160.0)
    assert float(w_same.sum()) == pytest.approx(1.0)

    # 2) Upward extrapolation target A cleaner than view 0 -> delta_snr >> 0 -> exact e_0!
    a_up = phys[0].copy()
    a_up[:, 16] += 3.0
    a_up[:, 47] += 3.0
    w_up, d_up, _ = fit_semigroup_simplex_weights(phys, a_up, 'phy_full', seed=102, device='cpu')
    assert d_up['delta_snr_sd'] > 2.0
    assert d_up['semigroup_projected_clean'] is True
    assert d_up['view_weights'][0] == pytest.approx(1.0)

    # 3) Downward mixture target A = 50% view 2 + 50% view 4 -> EM recovers mixture without leaking to view 0!
    a_down = np.concatenate((phys[2, :80], phys[4, :80]), axis=0)
    w_down, d_down, _ = fit_semigroup_simplex_weights(phys, a_down, 'phy_full', seed=103, device='cpu')
    assert d_down['delta_snr_sd'] < -1.0
    assert d_down['semigroup_projected_clean'] is False
    assert d_down['view_weights'][0] < 0.05
    assert d_down['view_weights'][2] + d_down['view_weights'][4] > 0.75
    assert d_down['ess_base'] == pytest.approx(160.0)
    assert float(w_down.sum()) == pytest.approx(1.0)


def test_view_simplex_em_exact_consistency():
    # Synthetic posterior table with known mixture [0.0, 0.3, 0.7, 0.0].
    rng = np.random.default_rng(19)
    true_pi = np.array([0.0, 0.3, 0.7, 0.0])
    n = 4000
    views = rng.choice(4, size=n, p=true_pi)
    # Sharp but noisy posteriors per view.
    p = np.full((n, 4), 0.02)
    p[np.arange(n), views] = 0.94
    p /= p.sum(axis=1, keepdims=True)
    est = solve_view_simplex_em(p, max_iter=300)
    np.testing.assert_allclose(est, true_pi, atol=0.025)


def test_nested_oof_rps_recalibration_removes_view_bias_and_zero_leakage():
    rng = np.random.default_rng(23)
    n_views, n_base, classes = 8, 200, 11
    phys = _synthetic_phys(n_views=n_views, n_base=n_base, seed=24)
    cp_ids = np.arange(1000, 1000 + n_base, dtype=np.int64)
    folds = kfold_base_splits(cp_ids, 5, seed=25)
    labels = rng.integers(0, classes, size=n_base)

    # Create synthetic scores & intentionally biased rank posteriors (conservative on v=0..2, aggressive on v=5..7).
    scores = np.empty((n_views, n_base, classes), dtype=np.float64)
    ranks = np.empty((n_views, n_base), dtype=np.int64)
    biased_oof = np.empty((n_views, n_base, classes), dtype=np.float64)
    for v in range(n_views):
        scale = 4.0 / (1.0 + 0.5 * v)
        logits = rng.normal(0.0, 1.0, size=(n_base, classes))
        logits[np.arange(n_base), labels] += scale
        s = -np.log(np.clip(softmax(logits, axis=1), 1e-12, 1.0))
        scores[v] = s
        ranks[v] = true_ranks(s, labels)
        # True-ish empirical distribution per view, then inject strong opposite bias on v=0 vs v=5.
        hist = np.bincount(ranks[v], minlength=classes).astype(np.float64) + 1.0
        hist /= hist.sum()
        tilt = 2.0 if v <= 2 else (-2.0 if v >= 5 else 0.0)
        r_grid = np.linspace(0.0, 1.0, classes)
        base_p = softmax(np.log(hist)[None, :] + tilt * r_grid[None, :] + rng.normal(0, 0.1, size=(n_base, classes)), axis=1)
        biased_oof[v] = base_p

    tgt_rp = biased_oof[0, :50].copy()
    cal_oof, cal_tgt, diag = nested_oof_rps_recalibrate(
        biased_oof, tgt_rp, scores, ranks, phys, phys[0, :50], cp_ids, folds, 'phy_full', seed=26, device='cpu',
    )
    assert cal_oof.shape == biased_oof.shape
    assert cal_tgt.shape == tgt_rp.shape
    np.testing.assert_allclose(cal_oof.sum(axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(cal_tgt.sum(axis=-1), 1.0, atol=1e-6)

    # Verify view 0 and view 5 OOF top-1 bias shrunk dramatically!
    err_before = abs(float((ranks[0] == 0).mean() - biased_oof[0, :, 0].mean())) + abs(float((ranks[5] == 0).mean() - biased_oof[5, :, 0].mean()))
    err_after = abs(float((ranks[0] == 0).mean() - cal_oof[0, :, 0].mean())) + abs(float((ranks[5] == 0).mean() - cal_oof[5, :, 0].mean()))
    assert err_after < 0.4 * err_before


def test_snr_adaptive_scores_preserves_class_ranking_and_pinball_monotonic():
    rng = np.random.default_rng(31)
    n_views, n_base, classes = 8, 150, 11
    phys = _synthetic_phys(n_views=n_views, n_base=n_base, seed=32)
    cp_ids = np.arange(2000, 2000 + n_base, dtype=np.int64)
    folds = kfold_base_splits(cp_ids, 5, seed=33)
    labels = rng.integers(0, classes, size=n_base)
    scores = np.empty((n_views, n_base, classes), dtype=np.float64)
    for v in range(n_views):
        logits = rng.normal(0.0, 1.0, size=(n_base, classes))
        logits[np.arange(n_base), labels] += 4.5 / (1.0 + 0.6 * v)
        scores[v] = -np.log(np.clip(softmax(logits, axis=1), 1e-12, 1.0))

    coverages = [0.8, 0.9, 0.95]
    oof_q, tgt_q = fit_snr_quantile_oof(
        phys, phys[0, :40], scores, labels, cp_ids, folds, 'phy_full', coverages,
        epochs=40, seed=34, device='cpu',
    )
    assert oof_q.shape == (3, n_views, n_base)
    assert tgt_q.shape == (3, 40)
    # Non-crossing across nominal levels: q_80 <= q_90 <= q_95.
    assert np.all(oof_q[0] <= oof_q[1] + 1e-9)
    assert np.all(oof_q[1] <= oof_q[2] + 1e-9)
    # Predicted quantile grows with noise level (view 5 > view 0).
    assert float(oof_q[1, 5].mean()) > float(oof_q[1, 0].mean())

    # Strictly preserves within-frame class ranking of -log p!
    snrs = snr_adaptive_scores(scores[0, :40], tgt_q[1])
    np.testing.assert_array_equal(np.argsort(snrs, axis=1, kind='stable'), np.argsort(scores[0, :40], axis=1, kind='stable'))


def test_v11_calibration_records_boundary_and_variants():
    rng = np.random.default_rng(41)
    n_base, n_u, classes = 80, 60, 11
    cp_ids = np.arange(n_base, dtype=np.int64)
    u_ids = np.arange(1000, 1000 + n_u, dtype=np.int64)
    cp_y = rng.integers(0, classes, size=n_base)
    s_clean = np.abs(rng.normal(1.0, 0.4, size=(n_base, classes)))
    s_u = np.abs(rng.normal(1.0, 0.4, size=(n_u, classes)))
    q_clean = softmax(-s_clean, axis=1)
    q_u = softmax(-s_u, axis=1)
    coverages = [0.8, 0.9]

    s_all = {h: np.tile(s_clean, (len(v11_head_spec(h)['allowed_views']), 1)) for h in ('phy_full',)}
    y_all = {h: np.tile(cp_y, len(v11_head_spec(h)['allowed_views'])) for h in ('phy_full',)}
    id_all = {h: np.tile(cp_ids, len(v11_head_spec(h)['allowed_views'])) for h in ('phy_full',)}
    q_all = {h: np.tile(q_clean, (len(v11_head_spec(h)['allowed_views']), 1)) for h in ('phy_full',)}
    sq_all = {h: np.full((2, len(s_all[h])), 0.5) for h in ('phy_full',)}
    sq_u = {h: np.full((2, n_u), 0.5) for h in ('phy_full',)}
    w_sx = {'phy_full': np.full(len(s_all['phy_full']), 1.0 / len(s_all['phy_full']))}
    d_sx = {'phy_full': dict(n_views=8, delta_snr_sd=0.0, ess_base=float(n_base))}

    recs, ests = v11_calibration_records(
        'split_cdan', s_u, u_ids,
        {'phy_full': q_u}, {'phy_full': q_u}, sq_u,
        s_clean, cp_y, cp_ids, {'phy_full': q_clean},
        s_all, y_all, id_all, q_all, sq_all,
        w_sx, d_sx, coverages, pivotal_seed=99, heads=('phy_full',),
    )
    # 5 variants x 2 coverages = 10 records.
    assert len(recs) == 10
    spaces = {r['method']: r['score_space'] for r in recs}
    assert spaces['phy_full_simplex_pbdr_marginal'] == 'marginal'
    assert spaces['phy_full_snr_adaptive'] == 'snr_adaptive'
    assert spaces['phy_full_simplex_pivotal'] == 'pivotal'
    assert all(np.isfinite(r['threshold']) or r['threshold'] == 'inf' for r in recs)
