"""Unit tests for PhyCal-CP multi-alpha nominal coverage evaluation."""
from __future__ import annotations

import numpy as np

from cpamc.cdan_sfcp import calibrate as cdan_calibrate
from cpamc.phycal_multi_coverage import multialpha_baseline_records
from cpamc.view_mixture import fit_snr_quantile_oof, snr_adaptive_scores, v11_calibration_records
from cpamc.uda_shift_baselines import decode_threshold
from cpamc.unlabeled_cdf import scores_from_logits


def test_multialpha_baselines_match_cdan_sfcp_exact():
    rng = np.random.default_rng(123)
    n_s, n_u, c = 256, 256, 11
    src_z = rng.normal(size=(n_s, c))
    src_y = rng.integers(0, c, size=n_s)
    src_ids = np.arange(n_s, dtype=np.int64)
    u_z = rng.normal(size=(n_u, c))
    sfcp_u = rng.integers(0, c, size=n_u)
    covs = [0.75, 0.80, 0.85, 0.90, 0.95, 0.99]

    recs = multialpha_baseline_records(
        'original', src_z, scores_from_logits(src_z), src_y, src_ids, u_z, scores_from_logits(u_z), sfcp_u, covs,
    )
    pseudo = {'sfcp_shared_features': sfcp_u, 'sfcp_independent': sfcp_u, 'independent_argmax': sfcp_u}
    ref_recs, _ = cdan_calibrate(src_ids, src_z, src_y, np.ones(n_s), u_z, pseudo, covs)

    for method in ('source_lac', 'raw_soft', 'qtc', 'sfcp_independent'):
        thrs = []
        for nom in covs:
            r1 = next(r for r in recs if r['method'] == method and abs(r['nominal'] - nom) < 1e-9)
            r2 = next(r for r in ref_recs if r['method'] == method and abs(r['nominal'] - nom) < 1e-9)
            assert np.isclose(decode_threshold(r1), decode_threshold(r2), rtol=0.0, atol=1e-12)
            thrs.append(decode_threshold(r1))
        # Monotone non-decreasing threshold with nominal coverage
        assert all(thrs[i] <= thrs[i + 1] + 1e-12 for i in range(len(thrs) - 1))


def test_multialpha_pinball_noncrossing_and_monotone_sets():
    rng = np.random.default_rng(42)
    n_views, n_base, classes = 8, 60, 11
    phys_src = rng.normal(size=(n_views, n_base, 53))
    phys_tgt = rng.normal(size=(80, 53))
    src_scores = np.abs(rng.normal(loc=1.2, scale=0.6, size=(n_views, n_base, classes)))
    cp_y = rng.integers(0, classes, size=n_base)
    cp_ids = np.arange(n_base, dtype=np.int64)
    folds = []
    for k in range(5):
        oo = cp_ids[k::5]
        rem = np.setdiff1d(cp_ids, oo)
        folds.append(dict(fold=k, fit_ids=rem[:36], selection_ids=rem[36:], oof_ids=oo))
    covs = [0.75, 0.80, 0.85, 0.90, 0.95, 0.99]

    oq, tq = fit_snr_quantile_oof(
        phys_src, phys_tgt, src_scores, cp_y, cp_ids, folds, 'phy_full', covs,
        epochs=10, batch_size=64, seed=7, device='cpu',
    )
    assert oq.shape == (len(covs), n_views, n_base)
    assert tq.shape == (len(covs), 80)
    assert np.all(np.diff(oq, axis=0) >= -1e-12)
    assert np.all(np.diff(tq, axis=0) >= -1e-12)

    # Verify PhyCal-Marg & PhyCal-Piv threshold monotonicity across all 6 nominal levels.
    u_scores = np.abs(rng.normal(loc=1.2, scale=0.6, size=(40, classes)))
    u_ids = np.arange(1000, 1040, dtype=np.int64)
    q_u = np.full((40, classes), 1.0 / classes)
    q_src_all = np.full((n_views * n_base, classes), 1.0 / classes)
    s_all = src_scores.reshape(-1, classes)
    y_all = np.tile(cp_y, n_views)
    id_all = np.tile(cp_ids, n_views)
    sq_all = oq.reshape(len(covs), -1)
    w_sx = np.full(n_views * n_base, 1.0 / (n_views * n_base))
    recs, _ = v11_calibration_records(
        'split_cdan', u_scores, u_ids,
        {'phy_full': q_u}, {'phy_full': q_u}, {'phy_full': tq[:, :40]},
        src_scores[0], cp_y, cp_ids, {'phy_full': np.full((n_base, classes), 1.0 / classes)},
        {'phy_full': s_all}, {'phy_full': y_all}, {'phy_full': id_all},
        {'phy_full': q_src_all}, {'phy_full': sq_all},
        {'phy_full': w_sx}, {'phy_full': dict(n_views=n_views)},
        covs, 20261120, heads=('phy_full',),
    )
    for m in ('phy_full_simplex_pbdr_marginal', 'phy_full_simplex_pivotal'):
        thrs = [decode_threshold(next(r for r in recs if r['method'] == m and abs(r['nominal'] - c) < 1e-9)) for c in covs]
        assert all(thrs[i] <= thrs[i + 1] + 1e-12 for i in range(len(thrs) - 1))

    # Verify zero-randomization within-frame ranking preservation for PhyCal-SNR at every nominal level.
    for ci in range(len(covs)):
        s_snr = snr_adaptive_scores(u_scores, tq[ci, :40])
        np.testing.assert_array_equal(np.argsort(s_snr, axis=1), np.argsort(u_scores, axis=1))
