import inspect

import numpy as np
import pytest
import torch

from cpamc.noise_calibration import (HEADS, QUALITY_NAMES, TeacherHead, noise_view,
    quality_signature, teacher_features, normalize_features, cdf_loss,
    calibration_records, train_head, predict_head)
from cpamc.scores import conformal_quantile
from cpamc.uda_shift_baselines import decode_threshold
from cpamc.unlabeled_cdf import scores_from_logits


def test_source_noise_preserves_original_and_zero_view_bits():
    x = np.random.default_rng(1).normal(size=(8, 2, 128)).astype(np.float32)
    before = x.copy()
    np.testing.assert_array_equal(noise_view(x, 0, 2).view(np.uint32), x.view(np.uint32))
    noisy = noise_view(x, .3, 2)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(noisy, noise_view(x, .3, 2))
    np.testing.assert_allclose(np.mean(np.sum(noisy**2, axis=1), axis=1), 1, atol=2e-7)
    assert not np.array_equal(noisy, x)
    with pytest.raises(ValueError):
        noise_view(x, -1, 2)


def test_quality_is_finite_phase_scale_invariant_and_not_an_snr_label():
    rng = np.random.default_rng(3); x = rng.normal(size=(12, 2, 128)).astype(np.float32)
    z = (x[:, 0]+1j*x[:, 1])*np.exp(.4j)*2.3
    rotated = np.stack((z.real, z.imag), axis=1)
    q = quality_signature(x)
    assert q.shape == (len(x), len(QUALITY_NAMES))
    np.testing.assert_allclose(q, quality_signature(rotated), atol=1e-6)
    assert np.isfinite(quality_signature(np.zeros_like(x))).all()
    assert 'snr' not in inspect.signature(quality_signature).parameters


def test_feature_centers_and_quality_mask_are_query_independent():
    rng = np.random.default_rng(2)
    h = rng.normal(size=(6, 4)); z = rng.normal(size=(6, 3)); centers = rng.normal(size=(3, 4))
    quality = rng.normal(size=(6, len(QUALITY_NAMES)))
    x = teacher_features(h, z, z, centers, quality)
    perm = [3, 0, 5, 2, 1, 4]
    np.testing.assert_allclose(x[perm], teacher_features(h[perm], z[perm], z[perm], centers, quality[perm]))
    mean = x.mean(0); scale = np.maximum(x.std(0), .01)
    a = normalize_features(x, mean, scale, False)
    changed = x.copy(); changed[:, -len(QUALITY_NAMES):] += 1000
    np.testing.assert_array_equal(a, normalize_features(changed, mean, scale, False))


def test_cdf_objective_matches_true_posterior_and_has_finite_gradients():
    scores = torch.tensor([[.1, 2.], [2., .1], [.3, 1.], [1., .3]])
    y = torch.tensor([0, 1, 0, 1]); levels = torch.tensor([.5, .8, .9])
    perfect = torch.nn.functional.one_hot(y, 2).float()*80
    assert cdf_loss(perfect, scores, y, levels, .15) < 1e-10
    z = torch.zeros_like(scores, requires_grad=True)
    loss = cdf_loss(z, scores, y, levels, .15)
    assert loss > 0
    loss.backward()
    assert torch.isfinite(z.grad).all() and torch.count_nonzero(z.grad) > 0


def test_soft_one_hot_recovers_known_label_threshold_and_permutation():
    rng = np.random.default_rng(12); z = rng.normal(size=(50, 3))
    scores = scores_from_logits(z); y = rng.integers(0, 3, len(z)); q = np.eye(3)[y]
    source = rng.uniform(0, 4, 30)
    posteriors = {h:q for h in HEADS}; posteriors['student'] = np.full_like(q, 1/3)
    records = calibration_records(scores, posteriors, source, y, [.8, .9, .95])
    assert len(records) == 33
    for rec in records:
        if rec['method'] in [h+suffix for h in HEADS for suffix in ('_soft', '_hard')]:
            assert decode_threshold(rec) == conformal_quantile(scores[np.arange(len(y)), y], 1-rec['nominal'])
    ix = rng.permutation(len(y))
    again = calibration_records(scores[ix], {k:v[ix] for k,v in posteriors.items()}, source[::-1], y[ix], [.8, .9, .95])
    assert records == again
    with pytest.raises(ValueError):
        calibration_records(scores, {'student':q*2}, source, y, [.9])
    assert set(inspect.signature(calibration_records).parameters) == {'u_scores', 'u_posteriors', 'source_actual', 'sfcp_labels', 'coverages'}


def tiny_cfg():
    return dict(device='cpu', head_hidden=8, head_learning_rate=.001, head_weight_decay=.0001,
        head_epochs=2, head_patience=6, head_batch=8, cdf_weight=10., cdf_smoothing=.15,
        cdf_levels=[.5, .8, .9], selection_nll_weight=.01)


def test_source_head_training_resume_and_frozen_prediction(tmp_path, monkeypatch):
    from cpamc import noise_calibration as module
    torch.set_num_threads(1)
    rng = np.random.default_rng(7); dimensions = 6+len(QUALITY_NAMES)
    fx = rng.normal(size=(2, 16, dimensions)).astype(np.float32)
    vx = rng.normal(size=(2, 10, dimensions)).astype(np.float32)
    fs = scores_from_logits(rng.normal(size=(32, 2))).reshape(2, 16, 2)
    vs = scores_from_logits(rng.normal(size=(20, 2))).reshape(2, 10, 2)
    fy = np.arange(16)%2; vy = np.arange(10)%2; cfg = tiny_cfg()
    full = train_head(fx, fs, fy, vx, vs, vy, cfg, tmp_path/'full', 'test', 2, 'quality_cdf')
    original_save = module.save_checkpoint
    def interrupt(path, value):
        original_save(path, value)
        if path.name == 'last.pt':
            raise InterruptedError('Test epoch-boundary recovery')
    monkeypatch.setattr(module, 'save_checkpoint', interrupt)
    with pytest.raises(InterruptedError):
        train_head(fx, fs, fy, vx, vs, vy, cfg, tmp_path/'resume', 'test', 2, 'quality_cdf')
    monkeypatch.setattr(module, 'save_checkpoint', original_save)
    resumed = train_head(fx, fs, fy, vx, vs, vy, cfg, tmp_path/'resume', 'test', 2, 'quality_cdf')
    a = torch.load(full, weights_only=False); b = torch.load(resumed, weights_only=False)
    for name in a['model']:
        torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0, atol=0)
    q = predict_head(full, vx[0]); np.testing.assert_allclose(q.sum(1), 1)
    ix = np.array([3, 1, 8]); np.testing.assert_allclose(predict_head(full, vx[0, ix]), q[ix], atol=1e-7)
    records = calibration_records(vs[0], {h:q for h in HEADS}, fs[0, np.arange(len(fy)), fy], q.argmax(1), [.9])
    assert all(np.isfinite(decode_threshold(r)) for r in records)


def test_fixed_source_subsets_are_disjoint_and_do_not_use_labels():
    from cpamc.confidence_teachers import source_ids
    role = dict(train=np.arange(100), validation=np.arange(100, 150))
    cfg = dict(source_subset_seed=11, center_samples=10, fit_samples=30, validation_samples=20)
    a = source_ids(role, cfg, 0, 'low'); b = source_ids(role, cfg, 0, 'low')
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
    joined = np.concatenate(list(a.values()))
    assert len(joined) == len(np.unique(joined))


def test_postseal_evaluator_on_synthetic_predictions(tmp_path, monkeypatch):
    from scripts import evaluate_confidence_teachers as ev
    from cpamc.utils import atomic_npz, atomic_json, read_json
    from cpamc.uda_shift_baselines import threshold_record
    from scipy.special import softmax
    root = tmp_path/'run'; baseline = tmp_path/'baseline'; prepared = tmp_path/'prepared'
    dataset = 'toy'; old = baseline/'seed_42'/dataset/'low/cdan/high'
    directory = root/'seed_42'/dataset/'low/high'
    rng = np.random.default_rng(32); ids = np.arange(110); u = np.arange(50); t = np.arange(50, 110)
    source_ids = np.arange(110, 130); labels = rng.integers(0, 2, 130)
    z = rng.normal(size=(110, 2)); source_z = rng.normal(size=(20, 2))
    q = np.stack([softmax(rng.normal(size=(110, 2)), axis=1) for _ in HEADS])
    sfcp = rng.integers(0, 2, len(ids)); scores = scores_from_logits(z)
    ss = scores_from_logits(source_z); actual = ss[np.arange(20), labels[source_ids]]
    records = calibration_records(scores[u], {'student':softmax(z[u], axis=1), **{h:q[i, u] for i,h in enumerate(HEADS)}}, actual, sfcp[u], [.8, .9, .95])
    masks = np.stack([scores[t] <= decode_threshold(r) for r in records])
    atomic_npz(directory/'predictions/100.npz', ids=ids, u=u, t=t, logits=z, posteriors=q,
               sfcp_labels=sfcp, packed_sets=np.packbits(masks, axis=2))
    atomic_json(directory/'predictions/100.json', dict(records=records))
    atomic_npz(old/'predictions/100.npz', teacher_logits=z)
    atomic_npz(old/'source_reference.npz', source_logits=source_z, source_ids=source_ids)
    ref_records = []; ref_masks = []
    for nominal in [.8, .9, .95]:
        threshold = conformal_quantile(scores[u, labels[u]], 1-nominal)
        ref_records.append(dict(method='target_lac', budget=1024, nominal=nominal, **threshold_record(threshold)))
        ref_masks.append(scores[t] <= threshold)
    atomic_npz(old/'references/100.npz', ids=ids[t], packed_sets=np.packbits(ref_masks, axis=2))
    atomic_json(old/'references/100.json', dict(records=ref_records))
    atomic_npz(prepared/dataset/'metadata.npz', labels=labels, snrs=np.zeros(130, np.int16))
    cfg = dict(datasets=[dataset], training_seeds=[42], sources=['low'], targets=['high'], seeds=[100],
               baseline_root=str(baseline), prepared_root=str(prepared), parent_root=str(tmp_path/'parent'))
    monkeypatch.setattr(ev, 'verify_and_references', lambda root, cfg: None)
    monkeypatch.setattr(ev, 'parent_evidence', lambda path: (dict(ids=ids, logits=z), {}))
    ev.evaluate(root, cfg)
    state = read_json(root/'state.json')
    assert state['status'] == 'complete' and state['unlabeled_working_points'] == 33
    assert state['reference_working_points'] == 3
    assert (root/'reports/across_seeds.csv').exists()
    assert (root/'reports/paired_primary.csv').exists()
