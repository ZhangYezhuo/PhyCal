"""Unit tests for PhyCal-Lite complexity-accuracy Pareto ablation."""
from __future__ import annotations

import numpy as np

from cpamc.phycal_lite import (
    LITE_HEADS,
    fit_lite_simplex_weights,
    fit_lite_snr_quantile_oof,
    lite_calibration_records,
    lite_head_spec,
    nested_lite_rps_recalibrate,
)
from cpamc.rank_calibration import rank_to_class
from cpamc.uda_shift_baselines import decode_threshold


def test_lite_head_specs_and_pipeline_consistency():
    assert len(lite_head_spec('phy_analytic_lite')['phys_cols']) == 9
    assert len(lite_head_spec('phy_zero_probe')['phys_cols']) == 15
    assert len(lite_head_spec('phy_no_stat')['phys_cols']) == 38
    assert lite_head_spec('phy_analytic_lite')['extra_backbone_forwards'] == 0
    assert lite_head_spec('phy_zero_probe')['extra_backbone_forwards'] == 0

    rng = np.random.default_rng(11)
    n_views, n_base, classes = 8, 60, 11
    phys_src = rng.normal(size=(n_views, n_base, 53))
    phys_tgt = rng.normal(size=(80, 53))
    src_scores = np.abs(rng.normal(loc=1.2, scale=0.6, size=(n_views, n_base, classes)))
    cp_y = rng.integers(0, classes, size=n_base)
    cp_ids = np.arange(n_base, dtype=np.int64)
    src_ranks = np.argmin(np.abs(np.argsort(src_scores, axis=2) - cp_y[None, :, None]), axis=2)
    oof_rp = np.full((n_views, n_base, classes), 1.0 / classes)
    tgt_rp = np.full((80, classes), 1.0 / classes)
    folds = []
    for k in range(5):
        oo = cp_ids[k::5]
        rem = np.setdiff1d(cp_ids, oo)
        folds.append(dict(fold=k, fit_ids=rem[:36], selection_ids=rem[36:], oof_ids=oo))
    covs = [0.75, 0.80, 0.85, 0.90, 0.95, 0.99]

    sx_w, sx_d, cal_oof, cal_tgt, oq, tq = {}, {}, {}, {}, {}, {}
    for h in LITE_HEADS:
        w, d = fit_lite_simplex_weights(phys_src, phys_tgt[:30], h, seed=42, device='cpu')
        assert abs(w.sum() - 1.0) < 1e-12
        assert abs(d['ess_base'] - n_base) < 1e-9
        sx_w[h], sx_d[h] = w, d
        co, ct = nested_lite_rps_recalibrate(oof_rp, tgt_rp, src_scores, src_ranks, phys_src, phys_tgt, cp_ids, folds, h, seed=42, device='cpu')
        assert np.allclose(co.sum(axis=-1), 1.0, atol=1e-6)
        assert np.allclose(ct.sum(axis=-1), 1.0, atol=1e-6)
        cal_oof[h], cal_tgt[h] = co, ct
        oq[h], tq[h] = fit_lite_snr_quantile_oof(phys_src, phys_tgt, src_scores, cp_y, cp_ids, folds, h, covs, epochs=6, batch_size=64, seed=42, device='cpu')
        assert np.all(np.diff(oq[h], axis=0) >= -1e-12)
        assert np.all(np.diff(tq[h], axis=0) >= -1e-12)

    u_scores = np.abs(rng.normal(loc=1.2, scale=0.6, size=(40, classes)))
    u_ids = np.arange(1000, 1040, dtype=np.int64)
    recs = lite_calibration_records(
        'original', u_scores, u_ids,
        {h: rank_to_class(cal_tgt[h][:40], u_scores) for h in LITE_HEADS},
        {h: tq[h][:, :40] for h in LITE_HEADS},
        {h: src_scores.reshape(-1, classes) for h in LITE_HEADS},
        {h: np.tile(cp_y, n_views) for h in LITE_HEADS},
        {h: np.tile(cp_ids, n_views) for h in LITE_HEADS},
        {h: np.concatenate([rank_to_class(cal_oof[h][v], src_scores[v]) for v in range(n_views)], axis=0) for h in LITE_HEADS},
        {h: oq[h].reshape(len(covs), -1) for h in LITE_HEADS},
        sx_w, sx_d, covs, 20261123, heads=LITE_HEADS,
    )
    for h in LITE_HEADS:
        for suf in ('simplex_pbdr_marginal', 'simplex_pivotal'):
            thrs = [decode_threshold(next(r for r in recs if r['method'] == f'{h}_{suf}' and abs(r['nominal'] - c) < 1e-9)) for c in covs]
            assert all(thrs[i] <= thrs[i + 1] + 1e-12 for i in range(len(thrs) - 1))
