"""A-only quality-aware teacher adaptation; original CDAN scores stay fixed."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .quality_adaptation import HEADS, POSTERIORS, train_adapter, predict_adapter
from .noise_calibration import quality_signature, teacher_features, calibration_records
from .confidence_teachers import contexts
from .uda_cdan_sfcp import load_npz, take
from .uda_factorial import source_labels
from .uda_shift_baselines import decode_threshold
from .loading import RowStore
from .unlabeled_cdf import scores_from_logits
from .array_utils import array_hash
from .utils import load_config, read_json, atomic_json, atomic_npz, file_hash, fingerprint, digest, environment, log


def configuration(path='configs/confidence_adapters.yaml'):
    extra = load_config(path)
    previous = read_json(Path(extra['previous_root'])/'protocol.json')['config']
    return dict(previous, **extra)


def snapshot(root, cfg):
    previous = Path(cfg['previous_root'])
    assert read_json(previous/'state.json')['status'] == 'complete'
    assert tuple(cfg['heads']) == HEADS and cfg['primary_method'] == 'split_cdan_cdf_soft'
    parent = read_json(previous/'protocol.json')
    for name, sha in parent['implementation'].items():
        assert file_hash(Path(name)) == sha, 'Sealed v5 implementation changed'
    paths = list(parent['implementation']) + ['cpamc/quality_adaptation.py', 'cpamc/confidence_adapters.py',
        'scripts/evaluate_confidence_adapters.py', 'tests/test_quality_adaptation.py',
        'configs/confidence_adapters.yaml']
    implementation = {p:file_hash(Path(p)) for p in paths}
    identity = digest(dict(config=cfg, implementation=implementation))
    if (root/'protocol.json').exists():
        assert read_json(root/'protocol.json')['identity'] == identity, 'Changed protocol: use a new root'
    else:
        atomic_json(root/'protocol.json', dict(identity=identity, config=cfg, implementation=implementation,
            previous_protocol_sha256=file_hash(previous/'protocol.json'), environment=environment(),
            primary_method=cfg['primary_method'], target_labels_used=False,
            training_boundary='Source fit/validation arrays and independent target A features only'))
    return identity


def prepare_targets(dataset, cfg, root):
    previous = Path(cfg['previous_root']); base = Path(cfg['baseline_root'])/dataset
    prepared = Path(cfg['prepared_root'])/dataset
    manifest = read_json(prepared/'manifest.json')
    for name, expected in manifest['files'].items():
        assert fingerprint(prepared/name) == expected
    if dataset == 'migou_mod':
        assert fingerprint(Path(cfg['migou_input'])) == manifest['input_fingerprint']
    prior = read_json(previous/dataset/'inputs_verified.json')
    roles = {d:load_npz(base/'roles'/f'{d}.npz') for d in ('low', 'high')}
    adaptation = {d:load_npz(base/'adaptation'/f'{d}.npz')['ids'] for d in ('low', 'high')}
    batches = {d:{b:load_npz(base/'batches'/d/f'{b}.npz', ('ids', 'u', 't')) for b in cfg['seeds']} for d in ('low', 'high')}
    query = {}
    for d in ('low', 'high'):
        for k, values in roles[d].items():
            assert array_hash(values) == prior['source_role_hashes'][d][k]
        assert array_hash(adaptation[d]) == prior['adaptation_hashes'][d]
        query[d] = np.unique(np.concatenate([adaptation[d]]+[b['ids'] for b in batches[d].values()]))
        assert np.isin(query[d], roles[d]['test']).all()
        for b in batches[d].values():
            assert not np.intersect1d(adaptation[d], b['ids']).size
    store = RowStore(prepared/'iq.npy', np.unique(np.r_[query['low'], query['high']]), cfg, dataset+' original A/U/T only')
    assignments = {}
    for d, values in batches.items():
        for batch, b in values.items():
            entry = dict(ids_sha256=array_hash(b['ids']), u_sha256=array_hash(b['u']), t_sha256=array_hash(b['t']),
                         waveform_sha256=hashlib.sha256(store.read(b['ids']).tobytes()).hexdigest())
            assert entry == prior['assignments'][f'{d}/{batch}']
            assignments[f'{d}/{batch}'] = entry
    for group in ('roles', 'adaptation', 'batches'):
        dest = root/dataset/group; dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to((base/group).resolve(), target_is_directory=True)
    atomic_json(root/dataset/'inputs_verified.json', dict(assignments=assignments,
        source_role_hashes=prior['source_role_hashes'], adaptation_hashes=prior['adaptation_hashes'],
        store=store.audit, target_labels_used=False, same_original_input_payload=True))
    return roles, adaptation, batches, query, store


def target_features(directory, oldbase, target, query_ids, teacher_e, store, identity):
    path = directory/'target_features.npz'; meta = path.with_suffix('.json')
    if path.exists() and meta.exists():
        record = read_json(meta)
        assert record['identity'] == identity and file_hash(path) == record['sha256']
        return load_npz(path)
    old = oldbase/'cdan'/target
    em = read_json(old/'evidence.json')
    assert file_hash(old/'evidence.npz') == em['evidence_sha256']
    e = load_npz(old/'evidence.npz', ('ids', 'logits'))
    bankpath = oldbase/'pseudo'/target/'bank.npz'
    assert file_hash(bankpath) == read_json(bankpath.with_suffix('.json'))['sha256']
    bank = load_npz(bankpath)
    z = take(e, query_ids, 'logits')
    x = teacher_features(take(teacher_e, query_ids, 'embedding'), take(teacher_e, query_ids, 'logits'),
        z, bank['independent_centers'], quality_signature(store.read(query_ids)))
    data = dict(ids=query_ids, features=x, logits=z, sfcp_labels=take(bank, query_ids, 'sfcp_independent'))
    atomic_npz(path, **data)
    atomic_json(meta, dict(identity=identity, sha256=file_hash(path), original_IQ_only=True,
        target_labels_used=False, prototypes_fitted_on_A_only=True,
        student_checkpoint=em['checkpoint'], student_sha256=em['checkpoint_sha256']))
    return data


def seal_context(directory, previous, oldbase, dataset, target, features, checkpoints, batches, cfg, identity, dependencies, a_ids):
    if (directory/'sealed.json').exists():
        local = read_json(directory/'sealed.json')
        assert local['identity'] == identity
        for name, sha in local['hashes'].items():
            assert file_hash(directory/name) == sha
        return
    qnew = np.stack([predict_adapter(checkpoints[h], features['features'], cfg['device']) for h in HEADS])
    ref = load_npz(oldbase/'cdan'/target/'source_reference.npz')
    sy = source_labels(Path(cfg['prepared_root'])/dataset, ref['source_ids'])
    ss = scores_from_logits(ref['source_logits']); actual = ss[np.arange(len(sy)), sy]
    checked = 0
    previous_seal = read_json(previous/'sealed.json')
    for batch, assigned in batches.items():
        oldp = previous/'predictions'/f'{batch}.npz'
        for path in (oldp, oldp.with_suffix('.json')):
            assert file_hash(path) == previous_seal['hashes'][str(path.relative_to(previous))]
        prior = load_npz(oldp)
        for name in ('ids', 'u', 't'):
            np.testing.assert_array_equal(prior[name], assigned[name])
        ids, u, t = assigned['ids'], assigned['u'], assigned['t']
        pos = np.searchsorted(features['ids'], ids)
        assert np.array_equal(features['ids'][pos], ids)
        z = features['logits'][pos]
        np.testing.assert_array_equal(z, prior['logits'])
        probabilities = np.concatenate((qnew[:, pos], prior['posteriors'][3:4]), axis=0)
        np.testing.assert_array_equal(features['sfcp_labels'][pos], prior['sfcp_labels'])
        scores = scores_from_logits(z)
        qs = {'student':softmax(z[u].astype(float), axis=1),
              **{h:probabilities[i, u] for i,h in enumerate(POSTERIORS)}}
        records = calibration_records(scores[u], qs, actual, prior['sfcp_labels'][u], cfg['coverages'])
        masks = np.stack([scores[t] <= decode_threshold(r) for r in records])
        oldrecords = read_json(oldp.with_suffix('.json'))['records']
        oldmasks = np.unpackbits(prior['packed_sets'], axis=2)[:, :, :z.shape[1]].astype(bool)
        for i, rec in enumerate(records):
            name = rec['method'].removeprefix('v5_')
            if name not in ('source_lac', 'student_soft', 'sfcp_independent', 'quality_cdf_soft', 'quality_cdf_hard'):
                continue
            j = next(j for j,r in enumerate(oldrecords) if r['method'] == name and r['nominal'] == rec['nominal'])
            np.testing.assert_array_equal(masks[i], oldmasks[j]); checked += 1
        p = directory/'predictions'/f'{batch}.npz'
        atomic_npz(p, ids=ids, u=u, t=t, logits=z, posteriors=probabilities,
            sfcp_labels=prior['sfcp_labels'], packed_sets=np.packbits(masks, axis=2))
        atomic_json(p.with_suffix('.json'), dict(records=records, target_labels_used=False))
    files = list((directory/'predictions').glob('*'))+[directory/'target_features.npz', directory/'target_features.json']
    files += list((directory/'heads').glob('*/training.json'))
    em = read_json(oldbase/'cdan'/target/'evidence.json')
    atomic_json(directory/'sealed.json', dict(identity=identity, hashes={str(p.relative_to(directory)):file_hash(p) for p in files},
        head_checkpoints={h:dict(path=str(p), sha256=file_hash(p)) for h,p in checkpoints.items()},
        dependencies=dependencies, A_ids_sha256=array_hash(a_ids), student_checkpoint=em['checkpoint'],
        student_sha256=em['checkpoint_sha256'], baseline_working_points_bitwise_equal=checked,
        target_labels_used=False, target_U_T_inputs_used_for_training=False))


def run(cfg, predict_only=False):
    root = Path(cfg['artifact_root']); root.mkdir(parents=True, exist_ok=True)
    previous = Path(cfg['previous_root']); baseline = Path(cfg['baseline_root'])
    with (root/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = snapshot(root, cfg)
        torch.set_num_threads(cfg['threads']); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        if not (root/'predictions_sealed.json').exists():
            for dataset in cfg['datasets']:
                atomic_json(root/'state.json', dict(status='input_loading', dataset=dataset))
                roles, a, batches, query, store = prepare_targets(dataset, cfg, root)
                for seed in cfg['training_seeds']:
                    for source in cfg['sources']:
                        prevbase = previous/f'seed_{seed}'/dataset/source
                        oldbase = baseline/f'seed_{seed}'/dataset/source
                        ids = load_npz(prevbase/'source_ids.npz')
                        for name, role in [('fit_ids', 'train'), ('center_ids', 'train'), ('validation_ids', 'validation')]:
                            assert np.isin(ids[name], roles[source][role]).all()
                        assert not np.intersect1d(ids['center_ids'], ids['fit_ids']).size
                        assert not np.intersect1d(ids['fit_ids'], ids['validation_ids']).size
                        prepared = Path(cfg['prepared_root'])/dataset
                        fit_y = source_labels(prepared, ids['fit_ids']); val_y = source_labels(prepared, ids['validation_ids'])
                        tepath = oldbase/'teacher/evidence.npz'
                        assert file_hash(tepath) == read_json(tepath.with_suffix('.json'))['evidence_sha256']
                        te = load_npz(tepath, ('ids', 'logits', 'embedding'))
                        for target in cfg['targets']:
                            prev = prevbase/target; directory = root/f'seed_{seed}'/dataset/source/target
                            directory.mkdir(parents=True, exist_ok=True)
                            spath = prev/'source_training.npz'; sm = read_json(spath.with_suffix('.json'))
                            assert file_hash(spath) == sm['sha256']
                            assert sm['source_ids_sha256'] == array_hash(np.r_[ids['fit_ids'], ids['validation_ids']])
                            assert file_hash(oldbase/'cdan'/target/'best.pt') == sm['checkpoint_sha256']
                            data = load_npz(spath)
                            features = target_features(directory, oldbase, target, query[target], te, store, identity)
                            ax = take(features, a[target], 'features'); n = len(fit_y)
                            assert len(val_y) == data['features'].shape[1]-n
                            atomic_json(root/'state.json', dict(status='teacher_adaptation', dataset=dataset, training_seed=seed, source=source, target=target))
                            checkpoints = {}
                            for h in HEADS:
                                checkpoints[h] = train_adapter(data['features'][:, :n], data['scores'][:, :n], fit_y,
                                    data['features'][:, n:], data['scores'][:, n:], val_y, ax,
                                    cfg, directory/'heads'/h, identity, seed+cfg['head_seed_offset'], h)
                            dependencies = {str(p):file_hash(p) for p in (spath, prevbase/'source_ids.npz', tepath)}
                            seal_context(directory, prev, oldbase, dataset, target, features, checkpoints,
                                batches[target], cfg, identity, dependencies, a[target])
                            log(f'Closed-set v6 sealed: {dataset}, seed={seed}, {source}->{target}')
                        del te
                del store
            seals = {str((d/'sealed.json').relative_to(root)):file_hash(d/'sealed.json') for *_,d in contexts(root, cfg)}
            atomic_json(root/'predictions_sealed.json', dict(identity=identity, hashes=seals, contexts=len(seals),
                primary_method=cfg['primary_method'], target_labels_used=False))
            atomic_json(root/'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))
        if not predict_only:
            from scripts.evaluate_confidence_adapters import evaluate
            evaluate(root, cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/confidence_adapters.yaml')
    parser.add_argument('--predict-only', action='store_true')
    args = parser.parse_args(); cfg = configuration(args.config)
    with threadpool_limits(limits=cfg['threads']):
        run(cfg, args.predict_only)


if __name__ == '__main__':
    main()
