from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import h5py
import numpy as np

from .families import HISAR_CODES, family_map
from .utils import atomic_json, atomic_npz, digest, fingerprint, log, read_json

ROLES = ("train", "validation", "cp", "test")


def input_paths(name: str, cfg: dict) -> list[Path]:
    spec = cfg["datasets"][name]
    paths = [Path(spec["path"])]
    if name == "rml2018":
        paths.append(Path(spec["class_file"]))
    if name == "hisarmod":
        root = Path(spec["csv_root"])
        paths.extend(root / group / f"{group.lower()}_{kind}.csv"
                     for group in ("Train", "Test") for kind in ("labels", "snr"))
    return paths


def data_spec(name: str, cfg: dict) -> dict:
    return {"schema": 1, "dataset": name, "dataset_config": cfg["datasets"][name],
            "data": cfg["data"], "sources": [fingerprint(p) for p in input_paths(name, cfg)],
            "hisar_codes": HISAR_CODES if name == "hisarmod" else None}


class RawSource:
    """Read original files without changing them; large HDF5 arrays stay on disk."""

    def __init__(self, name: str, cfg: dict):
        self.name = name
        spec = cfg["datasets"][name]
        self.handle = None
        self.blocks = None
        path = Path(spec["path"])
        if name in ("rml2016", "rml22"):
            with path.open("rb") as handle:
                values = pickle.load(handle, encoding="latin1")
            self.classes = sorted({str(k[0]) for k in values})
            class_index = {v: i for i, v in enumerate(self.classes)}
            keys = sorted(values)
            self.blocks = [values[k] for k in keys]
            shapes = {tuple(a.shape[1:]) for a in self.blocks}
            if len(shapes) != 1 or next(iter(shapes))[0] != 2:
                raise ValueError(f"Invalid pickle IQ shapes: {shapes}")
            self.length = next(iter(shapes))[1]
            self.labels = np.concatenate([np.full(len(values[k]), class_index[k[0]], np.int64) for k in keys])
            self.snrs = np.concatenate([np.full(len(values[k]), k[1], np.int64) for k in keys])
            self.source_group = np.zeros(len(self.labels), np.uint8)
            self.source_rows = np.arange(len(self.labels), dtype=np.int64)
            self.block_metadata = [{"modulation": k[0], "snr": int(k[1]), "samples": len(values[k])} for k in keys]
        elif name == "rml2018":
            self.handle = h5py.File(path, "r")
            self.classes = json.loads(Path(spec["class_file"]).read_text())
            x, y, z = (self.handle[k] for k in ("X", "Y", "Z"))
            if x.ndim != 3 or x.shape[2] != 2 or y.shape != (len(x), len(self.classes)):
                raise ValueError("RML2018 X/Y shape mismatch")
            self.length = x.shape[1]
            self.labels = np.empty(len(x), np.int64)
            for start in range(0, len(x), 65536):
                a = y[start:start + 65536]
                if not np.all((a == 0) | (a == 1)) or not np.all(a.sum(1) == 1):
                    raise ValueError("RML2018 Y must be one-hot")
                self.labels[start:start + len(a)] = a.argmax(1)
            self.snrs = z[:].reshape(-1).astype(np.int64)
            self.source_group = np.zeros(len(x), np.uint8)
            self.source_rows = np.arange(len(x), dtype=np.int64)
            self.block_metadata = None
        elif name == "hisarmod":
            self.handle = h5py.File(path, "r")
            codes = sorted(HISAR_CODES)
            self.classes = [HISAR_CODES[c] for c in codes]
            all_labels, all_snrs, groups, rows = [], [], [], []
            for i, group in enumerate(("train", "test")):
                h = self.handle[group]
                raw = h["labels"][:].astype(np.int64)
                snrs = h["snrs"][:].astype(np.int64)
                if h["X"].shape != (len(raw), 2, 1024):
                    raise ValueError("HisarMod must have native (N,2,1024) samples")
                if set(np.unique(raw)) != set(codes):
                    raise ValueError("Unexpected HisarMod raw labels")
                root = Path(spec["csv_root"]) / group.title()
                np.testing.assert_array_equal(raw, np.loadtxt(root / f"{group}_labels.csv", dtype=np.int64))
                np.testing.assert_array_equal(snrs, np.loadtxt(root / f"{group}_snr.csv", dtype=np.int64))
                all_labels.append(np.searchsorted(codes, raw))
                all_snrs.append(snrs)
                groups.append(np.full(len(raw), i, np.uint8))
                source_rows = h["source_rows"][:] if "source_rows" in h else np.arange(len(raw))
                rows.append(np.asarray(source_rows, np.int64))
            self.labels = np.concatenate(all_labels)
            self.snrs = np.concatenate(all_snrs)
            self.source_group = np.concatenate(groups)
            self.source_rows = np.concatenate(rows)
            self.length = 1024
            self.block_metadata = None
        else:
            raise ValueError(f"Unknown dataset {name}")
        if len(self.snrs) != len(self.labels):
            raise ValueError("Label/SNR length mismatch")
        if len(np.unique(self.labels)) != len(self.classes):
            raise ValueError("Missing classes")
        self.family_names, self.family_ids = family_map(name, self.classes)
        actual = {"samples": len(self.labels), "classes": len(self.classes),
                  "length": self.length, "snrs": len(np.unique(self.snrs))}
        if actual != spec["expected"]:
            raise ValueError(f"Dataset specification mismatch: expected {spec['expected']}, observed {actual}")

    def describe(self) -> dict:
        return {"dataset": self.name, "samples": len(self.labels), "classes": self.classes,
                "length": self.length, "snrs": np.unique(self.snrs).tolist(),
                "family_names": self.family_names, "family_ids": self.family_ids.tolist(),
                "raw_label_map": {str(k): v for k, v in HISAR_CODES.items()} if self.name == "hisarmod" else None,
                "csv_labels_snrs_verified": self.name == "hisarmod",
                "hisar_name_attribute_used_for_mapping": False,
                "source_groups": ["train", "test"] if self.name == "hisarmod" else ["original"],
                "block_metadata": self.block_metadata,
                "version_note": "Local directory RML2018.10a; GOLD_XYZ_OSC.0001_1024 + classes-fixed.json; commonly RML2018.01A"
                if self.name == "rml2018" else "Local file contents define the dataset version"}

    def chunks(self, size: int):
        offset = 0
        if self.blocks is not None:
            arrays = self.blocks
        elif self.name == "rml2018":
            arrays = [self.handle["X"]]
        else:
            arrays = [self.handle["train/X"], self.handle["test/X"]]
        for a in arrays:
            for start in range(0, len(a), size):
                x = np.asarray(a[start:start + size], dtype=np.float32)
                if self.name == "rml2018":
                    x = x.transpose(0, 2, 1)
                yield offset + start, x
            offset += len(a)

    def close(self):
        if self.handle is not None:
            self.handle.close()
        self.blocks = None


def make_partitions(n: int, seed: int, fractions=(0.5, 0.1, 0.2, 0.2)) -> dict[str, np.ndarray]:
    if len(fractions) != 4 or not np.isclose(sum(fractions), 1) or min(fractions) <= 0:
        raise ValueError("Need four positive split fractions summing to one")
    order = np.random.default_rng(seed).permutation(n)
    boundaries = np.cumsum([0, *(int(n * f) for f in fractions[:3]), n - sum(int(n * f) for f in fractions[:3])])
    return {role: np.sort(order[boundaries[i]:boundaries[i + 1]]) for i, role in enumerate(ROLES)}


def split_cp(ids: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    shuffled = np.random.default_rng(seed).permutation(ids)
    quarter = len(ids) // 4
    if quarter < 1:
        raise ValueError("CP pool needs at least four samples")
    return {"tune_cal": np.sort(shuffled[:quarter]), "tune_eval": np.sort(shuffled[quarter:2 * quarter]),
            "final_cal": np.sort(shuffled[2 * quarter:])}


def distribution(labels: np.ndarray, snrs: np.ndarray, ids: np.ndarray, classes: int) -> dict:
    levels = np.unique(snrs)
    matrix = np.zeros((classes, len(levels)), dtype=np.int64)
    np.add.at(matrix, (labels[ids], np.searchsorted(levels, snrs[ids])), 1)
    return {"samples": len(ids), "snrs": levels.tolist(), "class_snr_counts": matrix.tolist()}


def prepare(name: str, cfg: dict) -> Path:
    root = Path(cfg["artifact_root"]) / "prepared" / name
    spec = data_spec(name, cfg)
    spec_hash = digest(spec)
    if (root / "manifest.json").exists():
        Prepared(name, cfg)
        log(f"{name}: reuse verified prepared cache")
        return root
    root.mkdir(parents=True, exist_ok=True)
    log(f"{name}: audit native metadata")
    source = RawSource(name, cfg)
    try:
        metadata = source.describe()
        inputs = []
        for path in input_paths(name, cfg):
            log(f"{name}: SHA-256 {path.name}")
            inputs.append(fingerprint(path, sha=True))
        n = len(source.labels)
        tmp = root / "iq.partial.npy"
        iq = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, 2, source.length))
        h = hashlib.sha256()
        last_report = 0
        eps = float(cfg["data"]["rms_epsilon"])
        if cfg["data"]["normalize"] != "joint_iq_rms":
            raise ValueError("Unsupported preprocessing")
        for offset, raw in source.chunks(int(cfg["data"]["chunk_size"])):
            if not np.all(np.isfinite(raw)):
                raise ValueError(f"Non-finite raw IQ at {offset}")
            # Joint complex RMS: mean over time of I^2+Q^2, without removing DC.
            rms = np.sqrt(np.mean(np.sum(np.square(raw, dtype=np.float64), axis=1), axis=1))
            normalized = np.ascontiguousarray(raw / np.maximum(rms, eps)[:, None, None], dtype=np.float32)
            iq[offset:offset + len(raw)] = normalized
            h.update(normalized.tobytes())
            if offset + len(raw) - last_report >= 100000 or offset + len(raw) == n:
                last_report = offset + len(raw)
                log(f"{name}: normalize/cache {last_report}/{n}")
        iq.flush()
        del iq
        os.replace(tmp, root / "iq.npy")
        atomic_npz(root / "metadata.npz", labels=source.labels, snrs=source.snrs,
                   ids=np.arange(n, dtype=np.int64), source_group=source.source_group,
                   source_rows=source.source_rows, family_ids=source.family_ids)
        parts = make_partitions(n, cfg["data"]["split_seed"], cfg["data"]["fractions"])
        atomic_npz(root / "partitions.npz", **parts)
        metadata.update({"schema": 1, "spec": spec, "spec_hash": spec_hash, "inputs": inputs,
                         "normalized_payload_sha256": h.hexdigest(),
                         "split_protocol": "pooled global random 50/10/20/20; no class/SNR quotas; custom HisarMod split",
                         "role_distributions": {role: distribution(source.labels, source.snrs, ids, len(source.classes))
                                                for role, ids in parts.items()},
                         "files": {p.name: fingerprint(p) for p in (root / "iq.npy", root / "metadata.npz", root / "partitions.npz")}})
        atomic_json(root / "manifest.json", metadata)
        log(f"{name}: prepare complete")
        return root
    finally:
        source.close()


class Prepared:
    def __init__(self, name: str, cfg: dict):
        self.root = Path(cfg["artifact_root"]) / "prepared" / name
        self.manifest = read_json(self.root / "manifest.json")
        if self.manifest["spec_hash"] != digest(data_spec(name, cfg)):
            raise RuntimeError(f"{name}: prepared cache configuration/source mismatch; choose a new artifact_root")
        for filename, expected in self.manifest["files"].items():
            if fingerprint(self.root / filename) != expected:
                raise RuntimeError(f"{name}: prepared artifact changed: {filename}")
        self.iq = np.load(self.root / "iq.npy", mmap_mode="r")
        with np.load(self.root / "metadata.npz") as f:
            self.labels, self.snrs, self.ids = (f[k] for k in ("labels", "snrs", "ids"))
            self.family_ids = f["family_ids"]
        with np.load(self.root / "partitions.npz") as f:
            self.partitions = {k: f[k] for k in ROLES}
        self.classes = self.manifest["classes"]
        self.family_names = self.manifest["family_names"]
        self.length = self.manifest["length"]
        if self.iq.shape != (len(self.labels), 2, self.length):
            raise RuntimeError("Corrupt IQ shape")

    def run_partitions(self, cfg: dict, smoke: bool = False) -> dict[str, np.ndarray]:
        if not smoke:
            return self.partitions
        rng = np.random.default_rng(cfg["smoke"]["seed"])
        return {role: np.sort(rng.choice(ids, min(len(ids), cfg["smoke"][f"{role}_samples"]), replace=False))
                for role, ids in self.partitions.items()}
