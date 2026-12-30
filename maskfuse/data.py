"""Participant-level folds and mini-batches."""
import os

import numpy as np
import pandas as pd
import torch

SIGNALS = ("E", "M", "H", "FE")
N_FOLDS, SPLIT_SEED = 5, 2026


class Boas:
    """All preprocessed nights in memory."""

    def __init__(self, root, npz_dir):
        table = pd.read_csv(os.path.join(root, "participants.tsv"), sep="\t")
        self.nights, self.pid = list(table.participant_id), table.pid.values
        self.meta, self.x, self.y = {}, {}, {}
        for s in self.nights:
            z = dict(np.load(os.path.join(npz_dir, f"{s}.npz")))
            self.x[s] = {k: torch.from_numpy(z.pop(k)) for k in SIGNALS}
            self.y[s] = torch.from_numpy(z["y"].astype(np.int64))
            self.meta[s] = z
        order = np.random.default_rng(SPLIT_SEED).permutation(np.unique(self.pid))
        self.folds = np.array_split(order, N_FOLDS)

    def split(self, fold):
        """Training, validation and test nights. All nights of a participant stay together."""
        test = self.folds[fold]
        rest = np.concatenate([self.folds[j] for j in range(N_FOLDS) if j != fold])
        val = np.random.default_rng(100 + fold).permutation(rest)[:16]

        def nights(people):
            people = set(people)
            return [s for s, p in zip(self.nights, self.pid) if p in people]

        return nights(set(rest) - set(val)), nights(val), nights(test)


def make_batch(data, windows, length, device, training=False, sensor_dropout=0.0,
               sensors=(1.0, 1.0), drop_second_eeg=False):
    """windows: list of (night, first epoch). sensors: multipliers for (motion, pulse)."""
    batch, labels, masks = {k: [] for k in SIGNALS}, [], []
    for s, i in windows:
        n = len(data.y[s])
        idx = torch.arange(i, i + length).clamp(max=n - 1)
        y = data.y[s][idx].clone()
        if i + length > n:
            y[n - i:] = -1
        for k in SIGNALS:
            batch[k].append(data.x[s][k][idx])
        mask = [float(data.meta[s]["hm"]) * sensors[0], float(data.meta[s]["hp"]) * sensors[1]]
        if training and np.random.rand() < sensor_dropout:
            mask[np.random.randint(2)] = 0.0
        if training and np.random.rand() < sensor_dropout / 2:
            mask = [0.0, 0.0]
        masks.append(mask)
        labels.append(y)
    batch = {k: torch.stack(v).to(device) for k, v in batch.items()}
    mask = torch.tensor(masks, device=device)
    batch["mask"] = mask[:, None].expand(-1, length, -1)
    feats = batch["FE"].clone()
    feats[..., :13] *= mask[:, None, :1]
    feats[..., 13:22] *= mask[:, None, 1:]
    batch["FE"] = feats
    if training:                                                # EEG augmentation
        x, b = batch["E"].float(), len(windows)
        x = x * torch.exp(0.2 * torch.randn(b, 1, 3, 1, device=device))
        x = x + 0.1 * torch.rand(b, 1, 1, 1, device=device) * torch.randn_like(x)
        x = x * (torch.rand(b, 1, 3, 1, device=device) > 0.1)
        batch["E"] = torch.roll(x, int(np.random.randint(-100, 100)), -1)
    if drop_second_eeg:                                         # HB_2 and the difference channel
        batch["E"] = batch["E"].clone()
        batch["E"][:, :, 1:] = 0
    return batch, torch.stack(labels).to(device)
