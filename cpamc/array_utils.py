"""Array fingerprints and deterministic selection of role IDs."""
import hashlib

import numpy as np


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def select_ids(ids, cap, seed):
    ids = np.asarray(ids)
    if len(ids) > cap:
        ids = np.random.default_rng(seed).choice(ids, cap, replace=False)
    return np.sort(ids)
