"""Freeze native cohorts and cache selected MIGOU frames with bounded extra RAM."""
import argparse
from pathlib import Path
import hashlib
import pickle
import numpy as np
from cpamc.utils import load_config, atomic_json, atomic_npz, fingerprint, file_hash, read_json, log


class HashReader:
    def __init__(self, handle):
        self.handle, self.hash = handle, hashlib.sha256()
    def read(self, size=-1):
        data = self.handle.read(size); self.hash.update(data); return data
    def readline(self, size=-1):
        data = self.handle.readline(size); self.hash.update(data); return data
    def readinto(self, buffer):
        n = self.handle.readinto(buffer); self.hash.update(memoryview(buffer)[:n]); return n


def freeze_dataset(name, cfg, parts, snrs, classes):
    root = Path(cfg['artifact_root']) / name
    root.mkdir(parents=True, exist_ok=True)
    roles, batches, needed = {}, {}, []
    for i, (domain, bounds) in enumerate(cfg['dataset_domains'][name].items()):
        if name == 'rml22':
            with np.load(Path('artifacts/native_transfer_v1/rml22/roles') / f'{domain}.npz') as f:
                role = {k: f[k] for k in f.files}
            role['cp'] = np.sort(np.random.default_rng(cfg['seed'] + i).choice(role['cp'], cfg['source_reference_size'], False))
        else:
            role = {k: ids[(snrs[ids] >= bounds[0]) & (snrs[ids] <= bounds[1])] for k, ids in parts.items()}
            for k, cap in [('train', cfg['source_train_cap']), ('validation', cfg['source_validation_cap']), ('cp', cfg['source_reference_size'])]:
                role[k] = np.sort(np.random.default_rng(cfg['seed'] + i + len(k)).choice(role[k], cap, False))
        atomic_npz(root / 'roles' / f'{domain}.npz', **role)
        assigned = []
        for seed in cfg['seeds']:
            if name == 'rml22':
                with np.load(Path('artifacts/native_transfer_v1/rml22/batches') / domain / f'{seed}.npz') as f:
                    batch = {k: f[k] for k in ('ids', 'u', 't')}
            else:
                ids = np.sort(np.random.default_rng(cfg['seed'] + seed + i*10000).choice(role['test'], cfg['batch_size'], False))
                order = np.random.default_rng(seed + cfg['seed']).permutation(len(ids))
                batch = dict(ids=ids, u=np.sort(order[:cfg['calibration_size']]), t=np.sort(order[cfg['calibration_size']:]))
            atomic_npz(root / 'batches' / domain / f'{seed}.npz', **batch)
            assigned.append(batch['ids'])
        assigned = np.unique(np.concatenate(assigned))
        reserve = np.setdiff1d(role['test'], assigned)
        assert len(reserve) >= cfg['adaptation_size']
        adapt = np.sort(np.random.default_rng(cfg['seed'] + 700 + i).choice(reserve, cfg['adaptation_size'], False))
        atomic_npz(root / 'adaptation' / f'{domain}.npz', ids=adapt)
        needed.extend([role['train'], role['validation'], role['cp'], assigned, adapt])
        roles[domain] = {k: len(v) for k, v in role.items()}
        batches[domain] = dict(distinct_batch_frames=len(assigned), disjoint_adaptation_frames=len(adapt))
    atomic_json(root / 'roles.json', dict(classes=classes, domains=cfg['dataset_domains'][name], counts=roles,
                                         target_counts=batches, assignments_fixed_before_fitting=True))
    return np.unique(np.concatenate(needed))


def run(cfg):
    root = Path(cfg['artifact_root']); root.mkdir(parents=True, exist_ok=True)
    if (root / 'assignments_sealed.json').exists():
        for name, sha in read_json(root / 'assignments_sealed.json')['hashes'].items():
            assert file_hash(root / name) == sha
        return
    prepared = Path(cfg['prepared_root'])
    with np.load(prepared / 'rml22/metadata.npz') as f:
        snrs = f['snrs']
    freeze_dataset('rml22', cfg, None, snrs, read_json(prepared / 'rml22/manifest.json')['classes'])
    out = prepared / 'migou_mod'; out.mkdir(parents=True, exist_ok=True)
    path = Path(cfg['migou_input']); original = fingerprint(path)
    log('MIGOU: loading original pickle and hashing input; 8.4 GiB, no torch in intake process')
    with path.open('rb') as handle:
        reader = HashReader(handle)
        values = pickle.load(reader, encoding='latin1')
        assert reader.read(1) == b''
        sha = reader.hash.hexdigest()
    if sha != '60cdc847d29367ee40ee4e11021b08ce05515eebfc2ca39cf899d8c3ec523fc7':
        raise ValueError('MIGOU-MOD input does not match the manuscript release SHA-256')
    assert fingerprint(path) == original
    keys = sorted(values); classes = sorted({str(k[0]) for k in keys})
    assert len(keys) == 22 and len(classes) == 11
    assert {str(k[1]) for k in keys} == {'ota_1m', 'ota_6m'}
    n = sum(len(values[k]) for k in keys)
    labels = np.empty(n, np.int16); snrs = np.empty(n, np.int8)
    parts = {k: [] for k in ('train', 'validation', 'cp', 'test')}
    blocks, offset = [], 0
    for k in keys:
        a = values[k]; size = len(a)
        assert a.shape == (400000, 2, 128) and a.dtype == np.float32
        labels[offset:offset+size] = classes.index(str(k[0]))
        snrs[offset:offset+size] = 37 if str(k[1]) == 'ota_1m' else 22
        for role, lo, hi in [('train', 0, 200000), ('validation', 200000, 240000), ('cp', 240000, 320000), ('test', 320000, 400000)]:
            parts[role].append(np.arange(offset+lo, offset+hi, dtype=np.int64))
        blocks.append(dict(modulation=str(k[0]), condition=str(k[1]), offset=offset, count=size))
        offset += size
    parts = {k: np.concatenate(v) for k, v in parts.items()}
    needed = freeze_dataset('migou_mod', cfg, parts, snrs, classes)
    # Sparse cache: only frozen roles/cohorts may be read, all other rows are uncached holes.
    iq = np.lib.format.open_memmap(out / 'iq.npy', mode='w+', dtype=np.float32, shape=(n, 2, 128))
    h = hashlib.sha256(); offset = 0
    for k in keys:
        a = values.pop(k); size = len(a)
        ids = needed[(needed >= offset) & (needed < offset+size)]
        raw = a[ids-offset]
        assert np.isfinite(raw).all()
        rms = np.sqrt(np.mean(np.sum(np.square(raw, dtype=np.float64), axis=1), axis=1))
        normalized = np.asarray(raw / np.maximum(rms, 1e-8)[:, None, None], np.float32)
        iq[ids] = normalized
        h.update(ids.tobytes()); h.update(normalized.tobytes())
        del a, raw, normalized
        offset += size
        log(f'MIGOU cached original block {k}, selected frames {len(ids)}')
    iq.flush(); del iq, values
    atomic_npz(out / 'metadata.npz', labels=labels, snrs=snrs, ids=np.arange(n), family_ids=np.arange(len(classes)))
    atomic_npz(out / 'partitions.npz', **parts)
    atomic_npz(out / 'cached_ids.npz', ids=needed)
    atomic_json(out / 'manifest.json', dict(dataset='migou_mod', samples=n, classes=classes, length=128,
        family_names=classes, family_ids=list(range(len(classes))), blocks=blocks,
        input_fingerprint=original, input_sha256=sha, cached_selected_payload_sha256=h.hexdigest(),
        cached_frames=len(needed), sparse_cache=True, nominal_snr_note='22/37 are condition averages, not per-frame SNR measurements',
        split_protocol='Within each original modulation/distance block: contiguous 50/10/20/20%; row IDs fixed before training, no session independence claim',
        files={p.name: fingerprint(p) for p in (out/'iq.npy',out/'metadata.npz',out/'partitions.npz',out/'cached_ids.npz')}))
    paths = list(root.glob('*/roles/*.npz')) + list(root.glob('*/batches/*/*.npz')) + list(root.glob('*/adaptation/*.npz'))
    atomic_json(root / 'assignments_sealed.json', dict(fixed_before_fitting=True,
        hashes={str(p.relative_to(root)): file_hash(p) for p in paths}))
    log('Both datasets: original source/target roles, independent target adaptation pools and U/T sealed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/uda_initial.yaml')
    args = parser.parse_args()
    run(load_config(args.config))
