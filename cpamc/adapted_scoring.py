"""Use frozen quality-adapted teachers as AMC scorers; calibrate on original U."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .quality_adaptation import HEADS, QualityTeacher
from .noise_calibration import normalize_features, quality_signature, teacher_features, calibration_records
from .confidence_adapters import prepare_targets
from .confidence_teachers import contexts
from .uda_cdan_sfcp import load_npz, take
from .uda_factorial import source_labels
from .uda_shift_baselines import decode_threshold
from .unlabeled_cdf import scores_from_logits
from .array_utils import array_hash
from .loading import RowStore
from .utils import load_config, read_json, atomic_json, atomic_npz, file_hash, digest, environment, log

SCORERS = ('student',) + HEADS
CALIBRATORS = ('source_lac', 'sfcp_independent', 'independent_soft', 'cdan_soft', 'self_soft', 'self_hard')


def configuration(path='configs/adapted_scoring.yaml'):
    extra = load_config(path)
    return dict(read_json(Path(extra['previous_root'])/'protocol.json')['config'], **extra)


def snapshot(root, cfg):
    parent = Path(cfg['previous_root'])
    assert read_json(parent/'state.json')['status'] == 'complete'
    assert tuple(cfg['scorers']) == SCORERS and tuple(cfg['calibrators']) == CALIBRATORS
    assert (cfg['primary_scorer'], cfg['primary_method']) == ('split_cdan', 'sfcp_independent')
    prior = read_json(parent/'protocol.json')
    for name, sha in prior['implementation'].items():
        assert file_hash(Path(name)) == sha, 'Sealed parent implementation changed'
    paths = list(prior['implementation']) + ['cpamc/adapted_scoring.py',
        'scripts/evaluate_adapted_scoring.py', 'tests/test_adapted_scoring.py',
        'configs/adapted_scoring.yaml']
    implementation = {p:file_hash(Path(p)) for p in paths}
    identity = digest(dict(config=cfg, implementation=implementation))
    if (root/'protocol.json').exists():
        assert read_json(root/'protocol.json')['identity'] == identity, 'Changed protocol: use a new root'
    else:
        atomic_json(root/'protocol.json', dict(identity=identity, config=cfg, implementation=implementation,
            previous_protocol_sha256=file_hash(parent/'protocol.json'), environment=environment(),
            primary_scorer=cfg['primary_scorer'], primary_method=cfg['primary_method'],
            additional_training=False, target_labels_used=False))
    return identity


def adapter_logits(checkpoint, features, device):
    """Forward the exact saved model, retaining logits instead of rounded probabilities."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = QualityTeacher(saved['dimensions'], saved['classes'], saved['content_hidden'],
                           saved['quality_hidden'], saved['split']).to(device)
    model.load_state_dict(saved['model']); model.eval()
    x = normalize_features(features, saved['mean'], saved['scale'], True)
    result = []
    with torch.inference_mode():
        for offset in range(0, len(x), 4096):
            result.append(model(torch.as_tensor(x[offset:offset+4096], device=device)).cpu().numpy())
    z = np.concatenate(result)
    if not np.isfinite(z).all():
        raise FloatingPointError('Nonfinite adapted logits')
    return z


def calibrate(source_logits, sy, u_logits, pseudo, independent_logits, cdan_logits, coverages):
    """Pure fitting boundary: source labels and U evidence only, no T or target labels."""
    ss = scores_from_logits(source_logits); us = scores_from_logits(u_logits)
    y = np.asarray(sy)
    if y.shape != (len(ss),) or y.dtype.kind not in 'iu' or (y < 0).any() or (y >= ss.shape[1]).any():
        raise ValueError('Aligned known source class labels required')
    if ss.shape[1] != us.shape[1] or np.shape(independent_logits) != us.shape or np.shape(cdan_logits) != us.shape:
        raise ValueError('Common class order and aligned U evidence required')
    qs = {'independent':softmax(np.asarray(independent_logits, float), axis=1),
          'cdan':softmax(np.asarray(cdan_logits, float), axis=1), 'self':softmax(np.asarray(u_logits, float), axis=1)}
    records = calibration_records(us, qs, ss[np.arange(len(ss)), y], pseudo, coverages)
    return [r for r in records if r['method'] in CALIBRATORS]


def check_parent_context(parent, directory, parent_seals):
    relative = str((directory/'sealed.json').relative_to(parent))
    assert file_hash(directory/'sealed.json') == parent_seals[relative]
    record = read_json(directory/'sealed.json')
    for name, sha in record['hashes'].items():
        assert file_hash(directory/name) == sha
    for info in record['head_checkpoints'].values():
        assert file_hash(Path(info['path'])) == info['sha256']
    assert file_hash(Path(record['student_checkpoint'])) == record['student_sha256']
    return record


def source_evidence(directory, old, teacher, role, cp_quality, cfg, identity):
    path = directory/'source_reference.npz'; meta = path.with_suffix('.json')
    if path.exists() and meta.exists():
        record = read_json(meta)
        assert record['identity'] == identity and file_hash(path) == record['sha256']
        data = load_npz(path)
        np.testing.assert_array_equal(data['ids'], role['cp'])
        return data['logits']
    ref = load_npz(old/'source_reference.npz')
    np.testing.assert_array_equal(ref['source_ids'], role['cp'])
    em = read_json(old/'evidence.json')
    assert file_hash(old/'evidence.npz') == em['evidence_sha256']
    e = load_npz(old/'evidence.npz', ('ids', 'logits'))
    np.testing.assert_array_equal(ref['source_logits'], take(e, role['cp'], 'logits'))
    bankpath = old.parent.parent/'pseudo'/old.name/'bank.npz'
    assert file_hash(bankpath) == read_json(bankpath.with_suffix('.json'))['sha256']
    centers = load_npz(bankpath, ('independent_centers',))['independent_centers']
    features = teacher_features(take(teacher, ref['source_ids'], 'embedding'),
        take(teacher, ref['source_ids'], 'logits'), ref['source_logits'], centers, cp_quality)
    z = [ref['source_logits']]
    for head in HEADS:
        p = Path(cfg['previous_root'])/directory.relative_to(Path(cfg['artifact_root']))/'heads'/head/'best.pt'
        z.append(adapter_logits(p, features, cfg['device']))
    atomic_npz(directory/'source_reference.npz', ids=ref['source_ids'], logits=np.stack(z))
    atomic_json(directory/'source_reference.json', dict(identity=identity, sha256=file_hash(directory/'source_reference.npz'),
        same_target_A_centers_as_query=True, source_cp_only=True, target_labels_used=False))
    return np.stack(z)


def seal_context(directory, parent_dir, old, teacher, source_z, sy, batches, cfg, identity, parent_record):
    if (directory/'sealed.json').exists():
        record = read_json(directory/'sealed.json')
        assert record['identity'] == identity
        for name, sha in record['hashes'].items():
            assert file_hash(directory/name) == sha
        return
    features = load_npz(parent_dir/'target_features.npz')
    logits = np.stack([features['logits']]+[adapter_logits(parent_dir/'heads'/h/'best.pt', features['features'], cfg['device']) for h in HEADS])
    max_error = 0.; legacy = 0
    for batch, assigned in batches.items():
        prior = load_npz(parent_dir/'predictions'/f'{batch}.npz')
        for key in ('ids', 'u', 't'):
            np.testing.assert_array_equal(prior[key], assigned[key])
        ids, u, t = assigned['ids'], assigned['u'], assigned['t']
        pos = np.searchsorted(features['ids'], ids)
        np.testing.assert_array_equal(features['ids'][pos], ids)
        z = logits[:, pos]; independent = take(teacher, ids, 'logits')
        np.testing.assert_array_equal(z[0], prior['logits'])
        p = softmax(z[1:].astype(float), axis=2)
        np.testing.assert_allclose(p, prior['posteriors'][:len(HEADS)], atol=2e-7, rtol=2e-5)
        max_error = max(max_error, float(np.max(np.abs(p-prior['posteriors'][:len(HEADS)]))))
        records = []; masks = []
        for j, name in enumerate(SCORERS):
            rr = calibrate(source_z[j], sy, z[j, u], prior['sfcp_labels'][u], independent[u], z[0, u], cfg['coverages'])
            records.extend(dict(scorer=name, **r) for r in rr)
            scores = scores_from_logits(z[j, t])
            masks.extend(scores <= decode_threshold(r) for r in rr)
        # Student source/SFCP/self branches must reproduce the sealed v4 sets exactly.
        oldf = load_npz(old/'predictions'/f'{batch}.npz', ('packed_sets',))
        oldrecords = read_json(old/'predictions'/f'{batch}.json')['records']
        oldmasks = np.unpackbits(oldf['packed_sets'], axis=2)[:, :, :z.shape[-1]].astype(bool)
        aliases = dict(source_lac='source_lac', sfcp_independent='sfcp_independent', self_soft='raw_soft',
                       cdan_soft='raw_soft', self_hard='hard_pseudo')
        for rec, mask in zip(records, masks):
            if rec['scorer'] == 'student' and rec['method'] in aliases:
                i = next(i for i,r in enumerate(oldrecords) if r['method']==aliases[rec['method']] and r['nominal']==rec['nominal'])
                np.testing.assert_array_equal(mask, oldmasks[i]); legacy += 1
        dest = directory/'predictions'/f'{batch}.npz'
        atomic_npz(dest, ids=ids, u=u, t=t, logits=z, independent_logits=independent,
                   sfcp_labels=prior['sfcp_labels'], packed_sets=np.packbits(np.stack(masks), axis=2))
        atomic_json(dest.with_suffix('.json'), dict(records=records, target_labels_used=False))
    files = list((directory/'predictions').glob('*')) + [directory/'source_reference.npz', directory/'source_reference.json']
    atomic_json(directory/'sealed.json', dict(identity=identity,
        hashes={str(p.relative_to(directory)):file_hash(p) for p in files},
        parent_context=str(parent_dir/'sealed.json'), parent_context_sha256=file_hash(parent_dir/'sealed.json'),
        parent_checkpoints=parent_record['head_checkpoints'], max_v6_posterior_absolute_difference=max_error,
        legacy_working_points_bitwise_equal=legacy, source_and_target_same_scoring_function=True, target_labels_used=False))


def run(cfg, predict_only=False):
    root = Path(cfg['artifact_root']); root.mkdir(parents=True, exist_ok=True)
    parent = Path(cfg['previous_root']); baseline = Path(cfg['baseline_root'])
    with (root/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = snapshot(root, cfg)
        torch.set_num_threads(cfg['threads']); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        if not (root/'predictions_sealed.json').exists():
            parent_seals = read_json(parent/'predictions_sealed.json')['hashes']
            for dataset in cfg['datasets']:
                atomic_json(root/'state.json', dict(status='input_loading', dataset=dataset))
                roles, _, batches, _, store = prepare_targets(dataset, cfg, root)
                del store
                cp_ids = np.unique(np.r_[roles['low']['cp'], roles['high']['cp']])
                cp_cfg = dict(cfg, loading=dict(cfg['loading'], mode='mmap'))
                cpstore = RowStore(Path(cfg['prepared_root'])/dataset/'iq.npy', cp_ids, cp_cfg, dataset+' original source Cp only')
                cx = cpstore.read(cp_ids); cq = quality_signature(cx)
                qualities = {d:cq[np.searchsorted(cp_ids, roles[d]['cp'])] for d in ('low', 'high')}
                atomic_json(root/dataset/'source_inputs_verified.json', dict(ids_sha256=array_hash(cp_ids),
                    waveform_sha256=array_hash(cx), source_cp_only=True, target_labels_used=False))
                del cpstore, cx
                for ds, seed, source, target, directory in contexts(root, cfg):
                    if ds != dataset:
                        continue
                    atomic_json(root/'state.json', dict(status='score_forward_and_calibration', dataset=ds,
                        training_seed=seed, source=source, target=target))
                    directory.mkdir(parents=True, exist_ok=True)
                    oldbase = baseline/f'seed_{seed}'/ds/source
                    tepath = oldbase/'teacher/evidence.npz'
                    assert file_hash(tepath) == read_json(tepath.with_suffix('.json'))['evidence_sha256']
                    teacher = load_npz(tepath, ('ids', 'logits', 'embedding'))
                    parent_dir = parent/directory.relative_to(root)
                    record = check_parent_context(parent, parent_dir, parent_seals)
                    old = oldbase/'cdan'/target
                    source_z = source_evidence(directory, old, teacher, roles[source], qualities[source], cfg, identity)
                    sy = source_labels(Path(cfg['prepared_root'])/ds, roles[source]['cp'])
                    seal_context(directory, parent_dir, old, teacher, source_z, sy, batches[target], cfg, identity, record)
                    del teacher
                    log(f'Closed-set v7 sealed: {ds}, seed={seed}, {source}->{target}, five scorers')
            seals = {str((d/'sealed.json').relative_to(root)):file_hash(d/'sealed.json') for *_,d in contexts(root, cfg)}
            atomic_json(root/'predictions_sealed.json', dict(identity=identity, hashes=seals, contexts=len(seals),
                scorer_contexts=len(seals)*len(SCORERS), target_labels_used=False))
            atomic_json(root/'state.json', dict(status='all_predictions_sealed', contexts=len(seals)))
        if not predict_only:
            from scripts.evaluate_adapted_scoring import evaluate
            evaluate(root, cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/adapted_scoring.yaml')
    parser.add_argument('--predict-only', action='store_true')
    args = parser.parse_args(); cfg = configuration(args.config)
    with threadpool_limits(limits=cfg['threads']):
        run(cfg, args.predict_only)


if __name__ == '__main__':
    main()
