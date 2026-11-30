"""Unit tests for PhyCal-CP unified baseline suite (phycal_baselines_v1)."""
from __future__ import annotations

import numpy as np

from cpamc.phycal_baselines import (
    UNLABELED_BASELINE_METHODS,
    aps_raps_scores,
    compute_batch_baselines,
    fit_wcp_density_ratio,
)
from cpamc.shift_calibrators import fit_ot_cdf
from cpamc.unlabeled_cdf import scores_from_logits


def test_wcp_density_ratio_and_baseline_monotonicity():
    rng = np.random.default_rng(7)
    n_s, n_u, n_t, d, c = 160, 120, 140, 16, 11
    h_fit = rng.normal(0.0, 1.0, size=(n_s, d))
    h_a = rng.normal(0.8, 1.0, size=(n_u, d))
    h_cp = rng.normal(0.0, 1.0, size=(n_s, d))
    h_t = rng.normal(0.8, 1.0, size=(n_t, d))

    w_all, wcp_diag = fit_wcp_density_ratio(h_fit, h_a, np.concatenate((h_cp, h_t), axis=0), seed=42)
    w_cp, w_t = w_all[:n_s], w_all[n_s:]
    assert np.all(w_cp >= 1e-3 - 1e-12) and np.all(w_cp <= 100.0 + 1e-12)
    assert wcp_diag['domain_train_acc'] > 0.7

    src_z = rng.normal(size=(n_s, c))
    src_y = rng.integers(0, c, size=n_s)
    src_ids = np.arange(n_s, dtype=np.int64)
    u_z = rng.normal(size=(n_u, c))
    t_z = rng.normal(size=(n_t, c))
    t_ids = np.arange(1000, 1000 + n_t, dtype=np.int64)

    src_actual = scores_from_logits(src_z)[np.arange(n_s), src_y]
    ot_w, ot_diag = fit_ot_cdf(
        src_actual, scores_from_logits(u_z),
        dict(bandwidth_scale=0.1, max_iterations=100, function_tolerance=1e-9, gradient_tolerance=1e-6),
        seed=123,
    )
    covs = [0.75, 0.80, 0.85, 0.90, 0.95, 0.99]
    recs, masks = compute_batch_baselines(
        'original', src_z, src_y, src_ids, w_cp, u_z, t_z, t_ids, w_t,
        ot_w, ot_diag, dict(available=True, temperature=1.4), wcp_diag,
        covs, aps_seed=99, raps_k=2, raps_reg=0.05,
    )
    assert len(recs) == len(UNLABELED_BASELINE_METHODS) * len(covs)
    assert masks.shape == (len(recs), n_t, c)

    # Every baseline must produce monotonically nested sets as nominal coverage rises!
    for method in UNLABELED_BASELINE_METHODS:
        m_list = [masks[i] for i, r in enumerate(recs) if r['method'] == method]
        assert len(m_list) == len(covs)
        for a, b in zip(m_list[:-1], m_list[1:]):
            assert np.all(a <= b), f'Non-monotone sets for {method}'


def test_aps_raps_order_invariance_and_bounds():
    rng = np.random.default_rng(19)
    z = rng.normal(size=(64, 11))
    ids = np.arange(500, 564, dtype=np.int64)
    perm = rng.permutation(64)

    s_aps = aps_raps_scores(z, ids, 20261124, 'aps')
    s_aps_p = aps_raps_scores(z[perm], ids[perm], 20261124, 'aps')
    np.testing.assert_allclose(s_aps[perm], s_aps_p, rtol=0.0, atol=1e-12)
    assert np.all((s_aps >= -1e-12) & (s_aps <= 1.0 + 1e-12))

    s_raps = aps_raps_scores(z, ids, 20261124, 'raps', raps_k=2, raps_reg=0.05)
    s_raps_p = aps_raps_scores(z[perm], ids[perm], 20261124, 'raps', raps_k=2, raps_reg=0.05)
    np.testing.assert_allclose(s_raps[perm], s_raps_p, rtol=0.0, atol=1e-12)
    assert np.all(s_raps >= s_aps - 1e-12)
