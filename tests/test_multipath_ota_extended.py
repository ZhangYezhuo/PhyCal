"""Unit tests for the zero-retraining 10-batch Multipath OTA parity extension."""
from __future__ import annotations

import numpy as np

from cpamc.multipath_ota_extended import configuration, merge_sorted_by_ids
from cpamc.wireless_probes import DEFAULT_NRT_ETAS, DEFAULT_PHASE_ANGLES, classifier_probes, subspace_physics_features


def test_merge_sorted_by_ids_exact() -> None:
    old_ids = np.array([10, 20, 40, 60], dtype=np.int64)
    new_ids = np.array([5, 30, 50], dtype=np.int64)
    merged_ids = np.union1d(old_ids, new_ids)

    old_arr = np.arange(len(old_ids) * 3, dtype=np.float32).reshape(len(old_ids), 3)
    new_arr = (100 + np.arange(len(new_ids) * 3, dtype=np.float32)).reshape(len(new_ids), 3)
    merged = merge_sorted_by_ids(old_ids, old_arr, new_ids, new_arr, merged_ids)

    assert merged.shape == (len(merged_ids), 3)
    assert merged.dtype == np.float32
    p_old = np.searchsorted(merged_ids, old_ids)
    p_new = np.searchsorted(merged_ids, new_ids)
    np.testing.assert_array_equal(merged[p_old], old_arr)
    np.testing.assert_array_equal(merged[p_new], new_arr)


def test_incremental_probes_match_full_batch() -> None:
    rng = np.random.default_rng(12345)
    n = 16
    ids = np.sort(rng.choice(10000, size=n, replace=False).astype(np.int64))
    x = rng.normal(size=(n, 2, 128)).astype(np.float32)
    rms = np.sqrt(np.mean(np.sum(x.astype(np.float64) ** 2, axis=1), axis=1))
    x = (x / rms[:, None, None]).astype(np.float32)

    w = rng.normal(size=(256, 7)).astype(np.float32)

    def det_score_fn(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(len(arr), -1) @ w

    z_full = det_score_fn(x)
    sub_full = subspace_physics_features(x)
    ph_full, nrt_full = classifier_probes(x, ids, z_full, det_score_fn, DEFAULT_NRT_ETAS, DEFAULT_PHASE_ANGLES, 2, 20261122)

    old_mask = np.zeros(n, dtype=bool)
    old_mask[::2] = True
    new_mask = ~old_mask

    sub_old = subspace_physics_features(x[old_mask])
    sub_new = subspace_physics_features(x[new_mask])
    sub_merged = merge_sorted_by_ids(ids[old_mask], sub_old, ids[new_mask], sub_new, ids)
    np.testing.assert_allclose(sub_merged, sub_full, rtol=0.0, atol=1e-6)

    ph_old, nrt_old = classifier_probes(x[old_mask], ids[old_mask], z_full[old_mask], det_score_fn, DEFAULT_NRT_ETAS, DEFAULT_PHASE_ANGLES, 2, 20261122)
    ph_new, nrt_new = classifier_probes(x[new_mask], ids[new_mask], z_full[new_mask], det_score_fn, DEFAULT_NRT_ETAS, DEFAULT_PHASE_ANGLES, 2, 20261122)
    ph_merged = merge_sorted_by_ids(ids[old_mask], ph_old, ids[new_mask], ph_new, ids)
    nrt_merged = merge_sorted_by_ids(ids[old_mask], nrt_old, ids[new_mask], nrt_new, ids)
    np.testing.assert_allclose(ph_merged, ph_full, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(nrt_merged, nrt_full, rtol=0.0, atol=1e-6)


def test_config_10b_parity() -> None:
    cfg = configuration()
    assert cfg['seeds'] == list(range(100, 110))
    assert cfg['old_seeds'] == list(range(100, 105))
    assert len(cfg['ota_tracks']) == 4
    assert len(cfg['backbone_tracks']) == 3
    assert cfg['coverages'] == [0.75, 0.80, 0.85, 0.90, 0.95, 0.99]
