import inspect

import numpy as np
import pytest
import torch

from cpamc.quality_adaptation import HEADS, POSTERIORS, QualityTeacher, train_adapter, predict_adapter
from cpamc.noise_calibration import QUALITY_NAMES, calibration_records
from cpamc.cdan_sfcp import DomainDiscriminator, domain_loss
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.uda_shift_baselines import decode_threshold


def test_domain_gradient_leaves_quality_branch_and_classifier_untouched():
    torch.manual_seed(21); q = len(QUALITY_NAMES)
    model = QualityTeacher(6+q, 3, 8, 4, True)
    discriminator = DomainDiscriminator(8, 3, 8)
    x = torch.randn(12, 6+q, requires_grad=True)
    logits, content = model.with_content(x)
    loss, _ = domain_loss(discriminator, content, logits, 6, 1.)
    loss.backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.content.parameters())
    assert all(p.grad is None for p in model.quality.parameters())
    assert all(p.grad is None for p in model.classifier.parameters())
    torch.testing.assert_close(x.grad[:, -q:], torch.zeros_like(x.grad[:, -q:]), rtol=0, atol=0)


def test_split_content_is_quality_independent_but_prediction_can_use_quality():
    torch.manual_seed(2); q = len(QUALITY_NAMES)
    model = QualityTeacher(6+q, 3, 8, 4, True)
    x = torch.randn(10, 6+q); changed = x.clone(); changed[:, -q:] += 10
    z, content = model.with_content(x); altered, other = model.with_content(changed)
    torch.testing.assert_close(content, other, rtol=0, atol=0)
    assert not torch.allclose(z, altered)
    joint = QualityTeacher(6+q, 3, 8, 4, False)
    assert not torch.allclose(joint.with_content(x)[1], joint.with_content(changed)[1])
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in joint.parameters())


def fixture_arrays():
    rng = np.random.default_rng(5); d = 6+len(QUALITY_NAMES)
    fx = rng.normal(size=(2, 16, d)).astype(np.float32)
    vx = rng.normal(size=(2, 10, d)).astype(np.float32)
    fs = scores_from_logits(rng.normal(size=(32, 3))).reshape(2, 16, 3)
    vs = scores_from_logits(rng.normal(size=(20, 3))).reshape(2, 10, 3)
    ax = rng.normal(size=(12, d)).astype(np.float32)
    return fx, fs, np.arange(16)%3, vx, vs, np.arange(10)%3, ax


def config():
    return dict(device='cpu', content_hidden=8, quality_hidden=4, domain_hidden=8,
        head_epochs=3, warmup_epochs=1, head_batch=8, head_learning_rate=.001,
        domain_learning_rate=.001, head_weight_decay=.0001, grl_gamma=10., domain_weight=1.,
        cdf_weight=10., cdf_smoothing=.15, cdf_levels=[.5, .8, .9], selection_nll_weight=.01)


def test_adaptation_checkpoint_resume_is_exact_and_selection_is_after_warmup(tmp_path, monkeypatch):
    from cpamc import quality_adaptation as module
    from cpamc.utils import read_json
    torch.set_num_threads(1); arrays = fixture_arrays(); cfg = config()
    full = train_adapter(*arrays, cfg, tmp_path/'full', 'test', 9, 'split_cdan_cdf')
    save = module.save_checkpoint
    def interrupt(path, value):
        save(path, value)
        if path.name == 'last.pt':
            raise InterruptedError('Epoch-boundary test interruption')
    monkeypatch.setattr(module, 'save_checkpoint', interrupt)
    with pytest.raises(InterruptedError):
        train_adapter(*arrays, cfg, tmp_path/'resume', 'test', 9, 'split_cdan_cdf')
    monkeypatch.setattr(module, 'save_checkpoint', save)
    resumed = train_adapter(*arrays, cfg, tmp_path/'resume', 'test', 9, 'split_cdan_cdf')
    a = torch.load(full, weights_only=False); b = torch.load(resumed, weights_only=False)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    meta = read_json(full.parent/'training.json')
    assert meta['epochs'] == 3 and meta['selected_epoch'] > cfg['warmup_epochs']
    assert meta['target_A_inputs_used'] and not meta['target_U_T_inputs_used'] and not meta['target_labels_used']
    assert meta['history'][0]['domain'] == 0 and meta['history'][1]['domain'] > 0
    assert meta['history'][0]['cdf'] == 0 and meta['history'][1]['cdf'] > 0
    q = predict_adapter(full, arrays[6]); np.testing.assert_allclose(q.sum(1), 1)
    np.testing.assert_allclose(predict_adapter(full, arrays[6][[4, 0, 2]]), q[[4, 0, 2]], atol=1e-7)


def test_source_control_is_invariant_to_target_A_values_and_fit_api_has_no_target_labels(tmp_path):
    from cpamc.utils import read_json
    arrays = fixture_arrays(); cfg = config(); torch.set_num_threads(1)
    first = train_adapter(*arrays, cfg, tmp_path/'first', 'test', 3, 'split_source')
    changed = (*arrays[:-1], arrays[-1]*100+50)
    second = train_adapter(*changed, cfg, tmp_path/'second', 'test', 3, 'split_source')
    a = torch.load(first, weights_only=False); b = torch.load(second, weights_only=False)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    assert not read_json(first.parent/'training.json')['target_A_inputs_used']
    assert set(inspect.signature(train_adapter).parameters) == {'fit_x', 'fit_scores', 'fit_y', 'val_x', 'val_scores', 'val_y', 'a_x', 'cfg', 'out', 'identity', 'seed', 'head'}


def test_calibrator_accepts_four_new_heads_and_v5_posterior():
    rng = np.random.default_rng(1); scores = scores_from_logits(rng.normal(size=(50, 3)))
    y = rng.integers(0, 3, len(scores)); q = np.eye(3)[y]
    post = {'student':q, **{h:q for h in POSTERIORS}}
    records = calibration_records(scores, post, np.linspace(0, 3, 30), y, [.8, .9, .95])
    assert len(HEADS) == 4 and len(POSTERIORS) == 5 and len(records) == 39


def test_v6_postseal_evaluation_on_synthetic_arrays(tmp_path, monkeypatch):
    from scripts import evaluate_confidence_adapters as ev
    from cpamc.utils import atomic_npz, atomic_json, read_json
    from cpamc.scores import conformal_quantile
    from cpamc.uda_shift_baselines import threshold_record
    from scipy.special import softmax
    root = tmp_path/'run'; baseline = tmp_path/'baseline'; prepared = tmp_path/'prepared'
    ds = 'toy'; old = baseline/'seed_42'/ds/'low/cdan/high'; directory = root/'seed_42'/ds/'low/high'
    rng = np.random.default_rng(32); ids = np.arange(110); u = np.arange(50); t = np.arange(50, 110)
    source_ids = np.arange(110, 130); labels = rng.integers(0, 3, 130)
    z = rng.normal(size=(110, 3)); source_z = rng.normal(size=(20, 3))
    q = np.stack([softmax(rng.normal(size=(110, 3)), axis=1) for _ in POSTERIORS])
    pseudo = rng.integers(0, 3, len(ids)); scores = scores_from_logits(z)
    ss = scores_from_logits(source_z); actual = ss[np.arange(20), labels[source_ids]]
    records = calibration_records(scores[u], {'student':softmax(z[u], axis=1), **{h:q[i, u] for i,h in enumerate(POSTERIORS)}}, actual, pseudo[u], [.8, .9, .95])
    masks = np.stack([scores[t] <= decode_threshold(r) for r in records])
    atomic_npz(directory/'predictions/100.npz', ids=ids, u=u, t=t, logits=z, posteriors=q,
               sfcp_labels=pseudo, packed_sets=np.packbits(masks, axis=2))
    atomic_json(directory/'predictions/100.json', dict(records=records))
    atomic_npz(old/'predictions/100.npz', teacher_logits=z)
    atomic_npz(old/'source_reference.npz', source_logits=source_z, source_ids=source_ids)
    refs = []; ref_masks = []
    for nominal in [.8, .9, .95]:
        threshold = conformal_quantile(scores[u, labels[u]], 1-nominal)
        refs.append(dict(method='target_lac', budget=1024, nominal=nominal, **threshold_record(threshold)))
        ref_masks.append(scores[t] <= threshold)
    atomic_npz(old/'references/100.npz', ids=ids[t], packed_sets=np.packbits(ref_masks, axis=2))
    atomic_json(old/'references/100.json', dict(records=refs))
    atomic_npz(prepared/ds/'metadata.npz', labels=labels, snrs=np.zeros(130, np.int16))
    cfg = dict(datasets=[ds], training_seeds=[42], sources=['low'], targets=['high'], seeds=[100],
        baseline_root=str(baseline), prepared_root=str(prepared), parent_root=str(tmp_path/'parent'), primary_method='split_cdan_cdf_soft')
    monkeypatch.setattr(ev, 'verify_and_references', lambda root, cfg: None)
    monkeypatch.setattr(ev, 'parent_evidence', lambda path: (dict(ids=ids, logits=z), {}))
    ev.evaluate(root, cfg)
    state = read_json(root/'state.json')
    assert state['status'] == 'complete' and state['unlabeled_working_points'] == 39 and state['trained_teacher_heads'] == 4
    assert (root/'reports/paired_primary.csv').exists()
