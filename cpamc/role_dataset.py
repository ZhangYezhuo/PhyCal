"""I/Q frame dataset with optional role-aligned labels."""
import numpy as np
import torch
from torch.utils.data import Dataset


class RoleDataset(Dataset):
    """A test-input loader has no access to labels, including dummy metadata."""

    def __init__(self, ids, store, labels=None):
        self.ids = np.asarray(ids, np.int64)
        self.store = store
        self.labels = None if labels is None else np.asarray(labels, np.int64)
        if self.labels is not None and self.labels.shape != self.ids.shape:
            raise ValueError("Role labels must be aligned with role IDs")
        store.positions(self.ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        positions = np.asarray(indices, np.int64)
        frames = self.store.read(self.ids[positions])
        return [(torch.from_numpy(frames[j]),
                 -1 if self.labels is None else int(self.labels[i]), int(self.ids[i]))
                for j, i in enumerate(positions)]
