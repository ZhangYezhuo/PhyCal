"""New closed-set experiment; sealed UDA-v4 implementations remain read-only."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .noise_calibration import (HEADS, QUALITY_NAMES, noise_view, quality_signature,
    teacher_features, train_head, predict_head, calibration_records)
from .cdan_sfcp import prototype_labels
from .cdan_training import infer_array
from .uda_initial import load_model
from .uda_factorial import source_labels
from .uda_cdan_sfcp import configuration as baseline_configuration, prepare_dataset, load_npz, take
from .uda_shift_baselines import decode_threshold
from .unlabeled_cdf import scores_from_logits
from .array_utils import array_hash
from .source_training import state_hash
from .utils import load_config, read_json, atomic_json, atomic_npz, file_hash, digest, environment, log


def configuration(path='configs/confidence_teachers.yaml'):
    extra = load_config(path)
    return dict(baseline_configuration(extra['baseline_config']), **extra)


def contexts(root, cfg):
    for dataset in cfg['datasets']:
        for seed in cfg['training_seeds']:
            for source in cfg['sources']:
                for target in cfg['targets']:
                    yield dataset, seed, source, target, root/f'seed_{seed}'/dataset/source/target


def snapshot(root, cfg):
    baseline = Path(cfg['baseline_root'])
    assert read_json(baseline/'state.json')['status'] == 'complete'
    assert tuple(cfg['heads']) == HEADS
    paths = ['cpamc/noise_calibration.py', 'cpamc/confidence_teachers.py',
        'scripts/evaluate_confidence_teachers.py', 'tests/test_noise_calibration.py',
        'configs/confidence_teachers.yaml',
        'cpamc/cdan_training.py', 'cpamc/cdan_sfcp.py', 'cpamc/uda_initial.py',
        'cpamc/uda_cdan_sfcp.py', 'cpamc/uda_factorial.py', 'cpamc/uda_shift_baselines.py',
        'cpamc/unlabeled_cdf.py', 'cpamc/unlabeled_calibration.py', 'cpamc/models.py',
        'cpamc/loading.py', 'cpamc/scores.py', 'cpamc/training.py', 'cpamc/utils.py',
        'cpamc/calibration_label_ablation.py', 'cpamc/source_training.py',
        'cpamc/frontier_evaluation.py', 'scripts/report_tables.py']
    implementation = {p:file_hash(Path(p)) for p in paths}
    identity = digest(dict(config=cfg, implementation=implementation))
    if (root/'protocol.json').exists():
        assert read_json(root/'protocol.json')['identity'] == identity, 'Changed protocol: use a new artifact root'
    else:
        atomic_json(root/'protocol.json', dict(identity=identity, config=cfg, implementation=implementation,
            environment=environment(), baseline_protocol_sha256=file_hash(baseline/'protocol.json'),
            primary_method='quality_cdf_soft', target_labels_used=False, quality_names=QUALITY_NAMES,
            label_roles='Source-only fitting/selection; globally seal predictions before reference/evaluation'))
    return identity


def source_ids(role, cfg, dataset_index, source):
    seed = cfg['source_subset_seed'] + dataset_index*100 + (source == 'high')*10
    rng = np.random.default_rng(seed)
    selected = rng.choice(role['train'], cfg['center_samples']+cfg['fit_samples'], replace=False)
    center = np.sort(selected[:cfg['center_samples']]); fit = np.sort(selected[cfg['center_samples']:])
    val = np.sort(rng.choice(role['validation'], cfg['validation_samples'], replace=False))
    assert not np.intersect1d(center, fit).size
    assert not np.intersect1d(np.r_[center, fit], val).size
    return dict(center_ids=center, fit_ids=fit, validation_ids=val)


def frozen_infer(checkpoint, x, classes, cfg):
    model = load_model(checkpoint, classes, cfg); before = state_hash(model)
    result = infer_array(model, x, cfg)
    assert before == state_hash(model)
    del model; torch.cuda.empty_cache()
    return result


def source_teacher(base, oldbase, ids, store, classes, cfg, identity, noise_seed):
    path = base/'source_teacher.npz'; meta = path.with_suffix('.json')
    if path.exists() and meta.exists():
        record = read_json(meta)
        assert record['identity'] == identity and file_hash(path) == record['sha256']
        return load_npz(path)
    teacher = oldbase/'teacher/best.pt'
    assert file_hash(teacher) == read_json(oldbase/'teacher/training.json')['best_sha256']
    initial_meta = read_json(Path(cfg['parent_root'])/oldbase.relative_to(Path(cfg['baseline_root']))/'original/low/evidence.json')
    initial = Path(initial_meta['checkpoint'])
    assert file_hash(initial) == initial_meta['checkpoint_sha256']
    cx = store.read(ids['center_ids'])
    _, ch = frozen_infer(teacher, cx, classes, cfg)
    oz, _ = frozen_infer(initial, cx, classes, cfg)
    _, centers = prototype_labels(ch, oz, ch)
    all_ids = np.r_[ids['fit_ids'], ids['validation_ids']]; x = store.read(all_ids)
    zs = []; hs = []; qs = []
    # A single frozen teacher is reused for all source intervention views.
    model = load_model(teacher, classes, cfg); before = state_hash(model)
    for i, power in enumerate(cfg['noise_powers']):
        view = noise_view(x, power, noise_seed+i)
        z, h = infer_array(model, view, cfg)
        zs.append(z); hs.append(h); qs.append(quality_signature(view))
    assert before == state_hash(model)
    del model; torch.cuda.empty_cache()
    data = dict(**ids, logits=np.stack(zs), embedding=np.stack(hs), quality=np.stack(qs), centers=centers)
    atomic_npz(path, **data)
    atomic_json(meta, dict(identity=identity, sha256=file_hash(path), teacher=str(teacher),
        teacher_sha256=file_hash(teacher), initial_sha256=initial_meta['checkpoint_sha256'],
        base_frame_counts={k:len(v) for k,v in ids.items()}, source_only=True,
        role_hashes={k:array_hash(v) for k,v in ids.items()}, added_noise_seed=noise_seed,
        target_labels_used=False, target_U_T_inputs_used=False))
    return data


def source_student(directory, checkpoint, bundle, store, classes, cfg, identity, noise_seed):
    path = directory/'source_training.npz'
    if path.exists() and path.with_suffix('.json').exists():
        meta = read_json(path.with_suffix('.json'))
        assert meta['identity'] == identity and file_hash(path) == meta['sha256']
        assert meta['checkpoint_sha256'] == file_hash(checkpoint)
        return load_npz(path)
    ids = np.r_[bundle['fit_ids'], bundle['validation_ids']]; x = store.read(ids)
    model = load_model(checkpoint, classes, cfg); before = state_hash(model)
    features = []; scores = []
    for v, power in enumerate(cfg['noise_powers']):
        view = noise_view(x, power, noise_seed+v)
        z, _ = infer_array(model, view, cfg)
        features.append(teacher_features(bundle['embedding'][v], bundle['logits'][v], z, bundle['centers'], bundle['quality'][v]))
        scores.append(scores_from_logits(z))
    assert before == state_hash(model)
    del model; torch.cuda.empty_cache()
    data = dict(features=np.stack(features), scores=np.stack(scores))
    atomic_npz(path, **data)
    atomic_json(path.with_suffix('.json'), dict(identity=identity, sha256=file_hash(path),
        checkpoint_sha256=file_hash(checkpoint), source_ids_sha256=array_hash(ids), target_labels_used=False))
    return data


def predict_context(directory, oldbase, target, teacher_e, checkpoints, store, batches, cfg, identity):
    if (directory/'sealed.json').exists():
        seal = read_json(directory/'sealed.json')
        assert seal['identity'] == identity
        for name, sha in seal['hashes'].items():
            assert file_hash(directory/name) == sha
        return
    old = oldbase/'cdan'/target
    evidence_meta = read_json(old/'evidence.json')
    assert file_hash(old/'evidence.npz') == evidence_meta['evidence_sha256']
    e = load_npz(old/'evidence.npz', ('ids', 'logits'))
    bankpath = oldbase/'pseudo'/target/'bank.npz'
    assert file_hash(bankpath) == read_json(bankpath.with_suffix('.json'))['sha256']
    bank = load_npz(bankpath)
    quality = quality_signature(store.read(e['ids']))
    features = teacher_features(take(teacher_e, e['ids'], 'embedding'), take(teacher_e, e['ids'], 'logits'),
                                e['logits'], bank['independent_centers'], quality)
    probabilities = np.stack([predict_head(checkpoints[h], features, cfg['device']) for h in HEADS])
    reference = load_npz(old/'source_reference.npz')
    # This IO boundary selects source-Cp labels only.
    sy = source_labels(Path(cfg['prepared_root'])/oldbase.parent.name, reference['source_ids'])
    ss = scores_from_logits(reference['source_logits']); actual = ss[np.arange(len(sy)), sy]
    baseline_checks = 0
    for batch_seed, batch in batches.items():
        ids, u, t = batch['ids'], batch['u'], batch['t']
        ix = np.searchsorted(e['ids'], ids)
        assert np.array_equal(e['ids'][ix], ids)
        z = e['logits'][ix]; scores = scores_from_logits(z)
        qp = probabilities[:, ix]; sfcp = take(bank, ids[u], 'sfcp_independent')
        posteriors = {'student':softmax(z[u].astype(float), axis=1), **{h:qp[i, u] for i,h in enumerate(HEADS)}}
        records = calibration_records(scores[u], posteriors, actual, sfcp, cfg['coverages'])
        masks = np.stack([scores[t] <= decode_threshold(r) for r in records])
        previous = load_npz(old/'predictions'/f'{batch_seed}.npz', ('packed_sets',))
        oldrecords = read_json(old/'predictions'/f'{batch_seed}.json')['records']
        oldmasks = np.unpackbits(previous['packed_sets'], axis=2)[:, :, :z.shape[1]].astype(bool)
        for i, rec in enumerate(records):
            oldname = {'student_soft':'raw_soft'}.get(rec['method'], rec['method'])
            if oldname not in ('source_lac', 'raw_soft', 'sfcp_independent'):
                continue
            j = next(j for j,r in enumerate(oldrecords) if r['method'] == oldname and r['nominal'] == rec['nominal'])
            np.testing.assert_array_equal(masks[i], oldmasks[j]); baseline_checks += 1
        p = directory/'predictions'/f'{batch_seed}.npz'
        atomic_npz(p, ids=ids, u=u, t=t, logits=z, posteriors=qp,
            sfcp_labels=take(bank, ids, 'sfcp_independent'), packed_sets=np.packbits(masks, axis=2))
        atomic_json(p.with_suffix('.json'), dict(records=records, target_labels_used=False))
    files = sorted((directory/'predictions').glob('*'))
    atomic_json(directory/'sealed.json', dict(identity=identity,
        hashes={str(p.relative_to(directory)):file_hash(p) for p in files},
        head_checkpoints={h:dict(path=str(p), sha256=file_hash(p)) for h,p in checkpoints.items()},
        student_checkpoint=evidence_meta['checkpoint'], student_sha256=evidence_meta['checkpoint_sha256'],
        old_evidence_sha256=evidence_meta['evidence_sha256'], baseline_working_points_bitwise_equal=baseline_checks,
        target_labels_used=False, A_only_target_centers=True))


def run(cfg, predict_only=False):
    root = Path(cfg['artifact_root']); root.mkdir(parents=True, exist_ok=True)
    baseline = Path(cfg['baseline_root'])
    with (root/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = snapshot(root, cfg)
        torch.set_num_threads(cfg['threads']); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        if not (root/'predictions_sealed.json').exists():
            for di, dataset in enumerate(cfg['datasets']):
                roles, _, batches, store, classes = prepare_dataset(dataset, cfg, root)
                current = read_json(root/dataset/'inputs_verified.json')
                previous = read_json(baseline/dataset/'inputs_verified.json')
                for key in ('source_role_hashes', 'adaptation_hashes', 'assignments'):
                    assert current[key] == previous[key], 'Existing data assignment changed'
                for seed in cfg['training_seeds']:
                    for source in cfg['sources']:
                        base = root/f'seed_{seed}'/dataset/source
                        oldbase = baseline/f'seed_{seed}'/dataset/source
                        ids = source_ids(roles[source], cfg, di, source)
                        base.mkdir(parents=True, exist_ok=True)
                        atomic_npz(base/'source_ids.npz', **ids)
                        noise_seed = cfg['source_subset_seed']+di*10000+(source == 'high')*1000
                        atomic_json(root/'state.json', dict(status='source_feature_extraction', dataset=dataset, seed=seed, source=source))
                        bundle = source_teacher(base, oldbase, ids, store, classes, cfg, identity, noise_seed)
                        prepared = Path(cfg['prepared_root'])/dataset
                        fit_y = source_labels(prepared, ids['fit_ids']); val_y = source_labels(prepared, ids['validation_ids'])
                        tepath = oldbase/'teacher/evidence.npz'
                        assert file_hash(tepath) == read_json(tepath.with_suffix('.json'))['evidence_sha256']
                        teacher_e = load_npz(tepath, ('ids', 'logits', 'embedding'))
                        n = cfg['fit_samples']
                        for target in cfg['targets']:
                            directory = base/target; directory.mkdir(parents=True, exist_ok=True)
                            checkpoint = oldbase/'cdan'/target/'best.pt'
                            assert file_hash(checkpoint) == read_json(oldbase/'cdan'/target/'training.json')['best_sha256']
                            atomic_json(root/'state.json', dict(status='teacher_training', dataset=dataset, seed=seed, source=source, target=target))
                            data = source_student(directory, checkpoint, bundle, store, classes, cfg, identity, noise_seed)
                            checkpoints = {}
                            for head in HEADS:
                                checkpoints[head] = train_head(data['features'][:, :n], data['scores'][:, :n], fit_y,
                                    data['features'][:, n:], data['scores'][:, n:], val_y, cfg, directory/'heads'/head,
                                    identity, seed+cfg['head_seed_offset'], head)
                            predict_context(directory, oldbase, target, teacher_e, checkpoints, store, batches[target], cfg, identity)
                            log(f'Closed-set v5 sealed: {dataset}, seed={seed}, {source}->{target}')
                        del bundle, teacher_e
                del store
            seals = {str(p.relative_to(root)):file_hash(p) for *_,directory in contexts(root,cfg) for p in [directory/'sealed.json']}
            atomic_json(root/'predictions_sealed.json', dict(identity=identity, hashes=seals, target_labels_used=False,
                contexts=len(seals), primary_method='quality_cdf_soft'))
            atomic_json(root/'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))
        if not predict_only:
            from scripts.evaluate_confidence_teachers import evaluate
            evaluate(root, cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/confidence_teachers.yaml')
    parser.add_argument('--predict-only', action='store_true', help='Seal predictions without accessing target labels')
    args = parser.parse_args(); cfg = configuration(args.config)
    with threadpool_limits(limits=cfg['threads']):
        run(cfg, args.predict_only)


if __name__ == '__main__':
    main()
