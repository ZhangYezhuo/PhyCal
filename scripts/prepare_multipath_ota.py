"""Prepare Belousov & Ronkin (2026) Real-World 2.4 GHz HackRF One Multipath OTA Dataset
(Mendeley Data DOI: 10.17632/tjzsbph49x.2, CC BY 4.0) into strictly disjoint,
SHA-256-verified canonical format at native frame length L=1024.

Preserves the official subset_train.h5 / subset_val.h5 / subset_test.h5 boundaries
strictly (zero cross-split leakage) and applies exact per-frame joint IQ RMS=1.0
normalization matching both project convention and Belousov & Ronkin Method Step 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from cpamc.array_utils import array_hash
from cpamc.utils import atomic_json, atomic_npz, fingerprint, log

EXPECTED_SHA256 = {
    'subset_train.h5': 'd6677d0f90def2dc68678f90455b63353dc3a1e9599065a07efd417814499cd9',
    'subset_val.h5': '3e6b1ffcbc984bb011b8dcb5aa29ae8793cddc75b0e69da514dd48c6b66594dc',
    'subset_test.h5': '3ba62d94d10625791f9d5b7d85ec234fede2ab60e1d1a2d8cde8989d7f82ca1d',
}
CLASSES: tuple[str, ...] = ('BPSK', 'QPSK', 'QAM', 'GMSK', 'OFDM', 'NBFM', 'WBFM')
SNRS: tuple[int, ...] = (20, 22, 24, 26, 28, 30)
DOMAINS: tuple[tuple[str, int], ...] = (('los', 0), ('multipath', 1))
BATCH_SEEDS: tuple[int, ...] = tuple(range(100, 110))
PREP_SEED: int = 20261128


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _stratified_sample(
    y_mod: np.ndarray,
    y_snr: np.ndarray,
    eligible_idx: np.ndarray,
    total_n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stratified deterministic sampling across (7 mods x 6 SNRs = 42) cells."""
    cells = []
    for m in range(len(CLASSES)):
        for s in SNRS:
            sel = eligible_idx[(y_mod[eligible_idx] == m) & (y_snr[eligible_idx] == s)]
            cells.append(sel)
    n_cells = len(cells)
    base_k = total_n // n_cells
    rem = total_n % n_cells
    extra_cells = set(rng.choice(n_cells, rem, replace=False).tolist()) if rem else set()
    chosen = []
    for ci, sel in enumerate(cells):
        k = base_k + (1 if ci in extra_cells else 0)
        assert len(sel) >= k, f'Insufficient frames in cell {ci}: need {k}, have {len(sel)}'
        chosen.append(rng.choice(sel, k, replace=False))
    return np.sort(np.concatenate(chosen).astype(np.int64))


def _normalize_iq_batch(raw_n_l_2: np.ndarray) -> np.ndarray:
    """Convert (N, L, 2) float16/float32 -> (N, 2, L) float32 with exact unit joint IQ RMS."""
    arr = np.transpose(np.asarray(raw_n_l_2, dtype=np.float32), (0, 2, 1))
    f64 = arr.astype(np.float64)
    rms = np.sqrt(np.mean(np.sum(f64 * f64, axis=1), axis=1))
    if not np.isfinite(rms).all() or (rms <= 1e-6).any():
        raise ValueError('Nonfinite or near-zero RMS IQ frame detected')
    out = np.asarray(f64 / rms[:, None, None], dtype=np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite normalized IQ frame')
    return out


def prepare(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'manifest.json').exists():
        log(f'Prepared manifest already exists at {out_dir / "manifest.json"}; skipping.')
        return

    # 1) Verify official Mendeley v2 SHA-256 hashes of all three HDF5 files.
    input_hashes = {}
    for fn in ('subset_train.h5', 'subset_val.h5', 'subset_test.h5'):
        p = data_dir / fn
        actual = _sha256_file(p)
        assert actual == EXPECTED_SHA256[fn], f'Input SHA-256 mismatch for {fn}'
        input_hashes[fn] = actual
        log(f'Verified input {fn}: sha256={actual[:16]}...')

    rng = np.random.default_rng(PREP_SEED)

    # 2) Deterministically select strictly disjoint rows per official split & channel.
    selected_rows: list[tuple[str, int, str, int, np.ndarray]] = []  # (fn, split_id, dom, chan_id, orig_idx)
    role_counts: dict[str, dict[str, int]] = {d: {} for d, _ in DOMAINS}

    with h5py.File(data_dir / 'subset_train.h5', 'r') as f_tr:
        assert json.loads(f_tr.attrs['mod2id_json']) == {c: i for i, c in enumerate(CLASSES)}
        ym_tr, yc_tr, ys_tr = f_tr['y_mod'][:], f_tr['y_chan'][:], f_tr['y_snr'][:]
        for dom, cid in DOMAINS:
            elig = np.flatnonzero(yc_tr == cid)
            idx_tr = _stratified_sample(ym_tr, ys_tr, elig, 21000, rng)
            selected_rows.append(('subset_train.h5', 0, dom, cid, idx_tr))
            role_counts[dom]['train'] = len(idx_tr)

    with h5py.File(data_dir / 'subset_val.h5', 'r') as f_va:
        ym_va, yc_va, ys_va = f_va['y_mod'][:], f_va['y_chan'][:], f_va['y_snr'][:]
        for dom, cid in DOMAINS:
            elig = np.flatnonzero(yc_va == cid)
            idx_val = _stratified_sample(ym_va, ys_va, elig, 4200, rng)
            rem_elig = np.setdiff1d(elig, idx_val)
            idx_cp = _stratified_sample(ym_va, ys_va, rem_elig, 1024, rng)
            assert not np.intersect1d(idx_val, idx_cp).size
            selected_rows.append(('subset_val.h5', 1, dom, cid, idx_val))
            selected_rows.append(('subset_val.h5', 2, dom, cid, idx_cp))
            role_counts[dom]['validation'] = len(idx_val)
            role_counts[dom]['cp'] = len(idx_cp)

    with h5py.File(data_dir / 'subset_test.h5', 'r') as f_te:
        yc_te = f_te['y_chan'][:]
        for dom, cid in DOMAINS:
            idx_te = np.sort(np.flatnonzero(yc_te == cid).astype(np.int64))
            selected_rows.append(('subset_test.h5', 3, dom, cid, idx_te))
            role_counts[dom]['test'] = len(idx_te)

    total_n = sum(len(x[4]) for x in selected_rows)
    log(f'Allocating prepared IQ array: ({total_n}, 2, 1024) float32 ({total_n * 2 * 1024 * 4 / 1e9:.2f} GB)')

    iq_path = out_dir / 'iq.npy'
    iq_mm = np.lib.format.open_memmap(iq_path, mode='w+', dtype=np.float32, shape=(total_n, 2, 1024))
    labels = np.empty(total_n, dtype=np.int64)
    channels = np.empty(total_n, dtype=np.int64)
    snrs = np.empty(total_n, dtype=np.int64)
    orig_split = np.empty(total_n, dtype=np.int8)
    orig_index = np.empty(total_n, dtype=np.int64)

    role_ids: dict[str, dict[str, np.ndarray]] = {d: {} for d, _ in DOMAINS}
    split_role_name = {0: 'train', 1: 'validation', 2: 'cp', 3: 'test'}

    cursor = 0
    for fn, sid, dom, cid, idx_arr in selected_rows:
        n_part = len(idx_arr)
        with h5py.File(data_dir / fn, 'r') as f:
            X = f['X']
            ym = f['y_mod'][:]
            yc = f['y_chan'][:]
            ys = f['y_snr'][:]
            # Stream in sorted chunks of 4096 for low RAM & fast HDF5 IO.
            chunk_sz = 4096
            for off in range(0, n_part, chunk_sz):
                sub_idx = idx_arr[off:off + chunk_sz]
                normed = _normalize_iq_batch(X[sub_idx])
                dst = slice(cursor + off, cursor + off + len(sub_idx))
                iq_mm[dst] = normed
                labels[dst] = ym[sub_idx].astype(np.int64)
                channels[dst] = yc[sub_idx].astype(np.int64)
                snrs[dst] = ys[sub_idx].astype(np.int64)
                orig_split[dst] = sid
                orig_index[dst] = sub_idx
        role_ids[dom][split_role_name[sid]] = np.arange(cursor, cursor + n_part, dtype=np.int64)
        cursor += n_part
        log(f'Wrote {dom}/{split_role_name[sid]}: {n_part} frames (cursor={cursor}/{total_n})')

    iq_mm.flush()
    del iq_mm

    # Verify unit RMS on a spot check across all blocks.
    check = np.load(iq_path, mmap_mode='r')
    spot = np.linspace(0, total_n - 1, 2000, dtype=int)
    s_arr = np.asarray(check[spot], dtype=np.float64)
    s_rms = np.sqrt(np.mean(np.sum(s_arr * s_arr, axis=1), axis=1))
    assert np.allclose(s_rms, 1.0, atol=1e-4), f'RMS check failed: min={s_rms.min()}, max={s_rms.max()}'
    del check

    atomic_npz(
        out_dir / 'metadata.npz',
        labels=labels,
        channel=channels,
        snr=snrs,
        orig_split=orig_split,
        orig_index=orig_index,
    )

    # 3) Save roles, adaptation A (1024), and 10 disjoint target batches (U=1024, T=3072).
    role_hashes = {}
    adaptation_hashes = {}
    batch_hashes = {}
    for dom, _ in DOMAINS:
        r = role_ids[dom]
        joined = np.concatenate(list(r.values()))
        assert len(np.unique(joined)) == len(joined)
        atomic_npz(out_dir / 'roles' / f'{dom}.npz', **r)
        role_hashes[dom] = {k: array_hash(v) for k, v in r.items()}

        te_ids = r['test']
        a_rng = np.random.default_rng(PREP_SEED + (100 if dom == 'los' else 200))
        a_ids = np.sort(a_rng.choice(te_ids, 1024, replace=False).astype(np.int64))
        rem_te = np.setdiff1d(te_ids, a_ids)
        assert len(rem_te) >= 4096
        atomic_npz(out_dir / 'adaptation' / f'{dom}.npz', ids=a_ids)
        adaptation_hashes[dom] = array_hash(a_ids)

        for b_seed in BATCH_SEEDS:
            b_rng = np.random.default_rng(int(b_seed) + (10000 if dom == 'los' else 20000))
            picked = np.sort(b_rng.choice(rem_te, 4096, replace=False).astype(np.int64))
            perm = b_rng.permutation(4096)
            u_idx = np.sort(perm[:1024].astype(np.int64))
            t_idx = np.sort(perm[1024:].astype(np.int64))
            assert not np.intersect1d(a_ids, picked).size
            assert not np.intersect1d(u_idx, t_idx).size
            atomic_npz(out_dir / 'batches' / dom / f'{b_seed}.npz', ids=picked, u=u_idx, t=t_idx)
            batch_hashes[f'{dom}/{b_seed}'] = dict(
                ids_sha256=array_hash(picked),
                u_sha256=array_hash(u_idx),
                t_sha256=array_hash(t_idx),
            )

    manifest = dict(
        dataset='multipath_ota',
        source_doi='10.17632/tjzsbph49x.2',
        authors='Nikolay Yu. Belousov & Mikhail V. Ronkin (Ural Federal University, 2026)',
        license='CC BY 4.0',
        classes=list(CLASSES),
        snrs=list(SNRS),
        domains=[d for d, _ in DOMAINS],
        length=1024,
        total_frames=int(total_n),
        role_counts=role_counts,
        input_sha256=input_hashes,
        files={
            'iq.npy': fingerprint(iq_path),
            'metadata.npz': fingerprint(out_dir / 'metadata.npz'),
        },
        role_hashes=role_hashes,
        adaptation_hashes=adaptation_hashes,
        batch_hashes=batch_hashes,
    )
    atomic_json(out_dir / 'manifest.json', manifest)
    log(f'Prepared Belousov & Ronkin Multipath OTA cleanly at {out_dir} ({total_n} frames, L=1024)!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/multipath_ota'))
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/prepared/multipath_ota'))
    args = parser.parse_args()
    prepare(args.data_dir, args.output_dir)
