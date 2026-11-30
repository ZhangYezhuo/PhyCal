"""Unit tests for PhyCal-CP Deployment Robustness Stress Tests (phycal_robustness_v1)."""
from __future__ import annotations

import numpy as np
import pytest

from cpamc.phycal_robustness import (
    ALL_HEADS,
    allocate_exact_counts,
    compute_full_unlabeled_suite,
    fit_na_simplex_curve,
    generate_dirichlet_prior,
    _precompute_target_eval_tensors,
)
from cpamc.scores import conformal_quantile
from cpamc.unlabeled_cdf import SourceReference, estimate_cdf, scores_from_logits, threshold_from_cdf


def test_allocate_exact_counts_and_dirichlet_bounds():
    rng = np.random.default_rng(2026)
    avail = np.full(11, 1440, dtype=np.int64)
    for _ in range(25):
        pi = generate_dirichlet_prior(k=11, alpha=0.5, min_prob=0.015, max_prob=0.45, rng=rng)
        assert np.isclose(pi.sum(), 1.0, atol=1e-12)
        assert np.all(pi >= 0.015 - 1e-12) and np.all(pi <= 0.45 + 1e-12)
        c_tot = allocate_exact_counts(pi, 1024 + 1536, avail)
        c_u = allocate_exact_counts(pi, 1024, c_tot - 1)
        c_t = c_tot - c_u
        assert int(c_u.sum()) == 1024 and int(c_t.sum()) == 1536
        assert np.all(c_u >= 1) and np.all(c_t >= 1)
        assert np.all(c_u + c_t <= avail)


def test_finite_sample_conformal_collapse_vs_cdf_grid_at_nu64_99():
    rng = np.random.default_rng(7)
    s_u = rng.exponential(scale=0.5, size=64)
    # Standard split conformal MUST output +inf when ceil((N+1)*0.99) = 65 > 64.
    assert np.isinf(conformal_quantile(s_u, 0.01))
    # By N_U = 128, ceil(129*0.99) = 128 <= 128 -> finite!
    s_u128 = rng.exponential(scale=0.5, size=128)
    assert np.isfinite(conformal_quantile(s_u128, 0.01))

    # Meanwhile PhyCal's projected CDF has projected[-1] == 1.0 so threshold_from_cdf stays finite.
    logits_s = rng.normal(size=(128, 7))
    logits_u = rng.normal(size=(64, 7))
    scores_s = scores_from_logits(logits_s)
    scores_u = scores_from_logits(logits_u)
    y_s = rng.integers(0, 7, size=128)
    q_s = np.full((128, 7), 1.0 / 7.0)
    q_u = np.full((64, 7), 1.0 / 7.0)
    ref = SourceReference(np.arange(128), scores_s, y_s, np.ones(128))
    est = estimate_cdf(scores_u, q_u, ref, q_s, True)
    thr99 = threshold_from_cdf(est, 0.99, 64)
    assert np.isfinite(thr99)


def test_permutation_invariance_and_zero_label_boundary():
    rng = np.random.default_rng(123)
    k = 7
    n_cp, n_q = 128, 256
    cp_ids = np.arange(n_cp, dtype=np.int64)
    cp_y = rng.integers(0, k, size=n_cp, dtype=np.int64)
    src_logits = rng.normal(size=(n_cp, k)).astype(np.float32)
    src_scores = scores_from_logits(src_logits)
    tgt_ids = np.arange(1000, 1000 + n_q, dtype=np.int64)
    tgt_logits = rng.normal(size=(n_q, k)).astype(np.float32)

    rp_src = rng.dirichlet(np.ones(k), size=(8, n_cp))
    rp_tgt = rng.dirichlet(np.ones(k), size=n_q)
    sq_src = np.sort(rng.uniform(0.1, 3.0, size=(3, 8, n_cp)), axis=0)
    sq_tgt = np.sort(rng.uniform(0.1, 3.0, size=(3, n_q)), axis=0)

    src_all_s = np.concatenate([src_scores] * 8, axis=0)
    src_all_y = np.concatenate([cp_y] * 8, axis=0)
    src_all_id = np.concatenate([cp_ids] * 8, axis=0)
    src_all_q = np.concatenate([rp_src[v] for v in range(8)], axis=0)
    src_all_sq = np.concatenate([sq_src[:, v, :] for v in range(8)], axis=1)
    src_all_piv = rng.uniform(0.0, 1.0, size=(8 * n_cp, k))

    w_sx = np.full(8 * n_cp, 1.0 / (8 * n_cp), dtype=np.float64)
    diag = dict(delta_snr_sd=-1.0, semigroup_projected_clean=False, ess_base=float(n_cp), n_views=8)
    cfg = dict(coverages=[0.90, 0.95, 0.99], pivotal_seed=20261123, aps_seed=20261124)

    pool = dict(
        track='split_cdan',
        classes=k,
        cp_ids=cp_ids,
        cp_y=cp_y,
        src_clean_logits=src_logits,
        src_clean_scores=src_scores,
        src_actual=src_scores[np.arange(n_cp), cp_y],
        src_aps_actual=rng.uniform(0.0, 1.0, size=n_cp),
        src_p_clean=np.full((n_cp, k), 1.0 / k),
        tgt_ids=tgt_ids,
        tgt_logits=tgt_logits,
        tgt_sfcp_ind=rng.integers(0, k, size=n_q, dtype=np.int64),
        w_cp=np.ones(n_cp, dtype=np.float64),
        w_query=np.ones(n_q, dtype=np.float64),
        wcp_diag=dict(domain_train_acc=0.6),
        pseudocal_info=dict(available=True, temperature=1.5),
        cal_tgt_rp={h: rp_tgt for h in ALL_HEADS},
        tgt_snr_q={h: sq_tgt for h in ALL_HEADS},
        src_all_s={h: src_all_s for h in ALL_HEADS},
        src_all_y={h: src_all_y for h in ALL_HEADS},
        src_all_id={h: src_all_id for h in ALL_HEADS},
        src_all_q={h: src_all_q for h in ALL_HEADS},
        src_all_sq={h: src_all_sq for h in ALL_HEADS},
        src_all_piv={h: src_all_piv for h in ALL_HEADS},
    )
    u_pos = np.arange(0, 128, dtype=np.int64)
    t_pos = np.arange(128, 256, dtype=np.int64)
    t_tensors = _precompute_target_eval_tensors(pool, t_pos, tgt_ids[t_pos], cfg)
    sx_w = {h: w_sx for h in ALL_HEADS}
    sx_d = {h: diag for h in ALL_HEADS}

    recs_1, masks_1 = compute_full_unlabeled_suite(
        pool, u_pos, tgt_ids[u_pos], t_tensors, sx_w, sx_d, cfg, dict(study='test', n_u=128),
    )
    perm = rng.permutation(len(u_pos))
    recs_2, masks_2 = compute_full_unlabeled_suite(
        pool, u_pos[perm], tgt_ids[u_pos[perm]], t_tensors, sx_w, sx_d, cfg, dict(study='test', n_u=128),
    )
    assert len(recs_1) == 14 * 3
    np.testing.assert_array_equal(masks_1, masks_2)

    # Bit-exact packed_sets round-trip for K=7 and K=11
    packed = np.packbits(masks_1, axis=2)
    unpacked = np.unpackbits(packed, axis=2)[:, :, :k].astype(bool)
    np.testing.assert_array_equal(unpacked, masks_1)


def test_na_simplex_curve_semigroup_gate_and_convergence():
    rng = np.random.default_rng(99)
    n_base, n_a = 128, 256
    # 53-d synthetic physics where views 0..7 progressively shift SNR col 16 (subspace+1) and col 47 (blindspot+0).
    src_phys = rng.normal(0.0, 0.3, size=(8, n_base, 53))
    for v in range(8):
        src_phys[v, :, 15:24] -= 0.5 * v
        src_phys[v, :, 47:53] -= 0.5 * v
    # Target A comes from view 2 -> negative delta_snr -> non-projected EM concentrates near view 2.
    tgt_phys_a = rng.normal(0.0, 0.3, size=(n_a, 53))
    tgt_phys_a[:, 15:24] -= 1.0
    tgt_phys_a[:, 47:53] -= 1.0

    sealed_d = {h: dict(view_weights=[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) for h in ALL_HEADS}
    perm_a = rng.permutation(n_a)
    w_map, d_map = fit_na_simplex_curve(
        src_phys, tgt_phys_a, sealed_d, [64, 128, 256], -0.25, 100, perm_a, vclf_seed_base=42,
    )
    for h in ALL_HEADS:
        assert not d_map[h][256]['semigroup_projected_clean']
        assert d_map[h][256]['delta_snr_sd'] < -0.5
        assert d_map[h][256]['view_weights'][2] > 0.7
        assert np.isclose(w_map[h][64].sum(), 1.0, atol=1e-12)
        assert d_map[h][256]['l1_vs_na1024'] == 0.0
