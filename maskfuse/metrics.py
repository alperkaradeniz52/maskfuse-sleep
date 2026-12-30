"""Kappa, accuracy, F1 and the participant bootstrap."""
import os

import numpy as np
import pandas as pd

from .preprocess import load_labels

NAMES = ("kappa", "accuracy", "macro_f1", "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM")
N_BOOT = 2000


def scores(c):
    """c: (5, 5) or (5, 6) confusion matrix, rows = experts. Column 6 holds epochs without a predicted stage."""
    n, row, col, diag = c.sum(), c.sum(1), c.sum(0)[:5], np.diag(c[:, :5])
    chance = (row * col).sum() / n ** 2
    accuracy = diag.sum() / n
    f1 = 2 * diag / np.maximum(row + col, 1e-9)
    return np.array([(accuracy - chance) / (1 - chance), accuracy, f1.mean(), *f1])


class Evaluation:
    """Labels of all nights and one fixed set of participant resamples (seed 42)."""

    def __init__(self, root):
        table = pd.read_csv(os.path.join(root, "participants.tsv"), sep="\t")
        self.nights = list(table.participant_id)
        people = np.unique(table.pid)
        self.person = {s: np.searchsorted(people, p) for s, p in zip(table.participant_id, table.pid)}
        self.sex = table.groupby("pid").sex.first().reindex(people).values
        self.y, self.published, self.full = {}, {}, {}
        for s in self.nights:
            self.y[s], self.published[s] = load_labels(root, s)
            with open(os.path.join(root, s, "eeg", f"{s}_task-Sleep_acq-headband_channels.tsv")) as f:
                channels = f.read()
            self.full[s] = "IMU" in channels and "PULSE" in channels
        rng, n = np.random.default_rng(42), len(people)
        self.n_people = n
        self.weights = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)])

    def confusion(self, stages, full_only=False, artifacts=False):
        """Confusion matrix per participant. By default epochs marked as artifact are left out."""
        c = np.zeros((self.n_people, 5, 6))
        for s in self.nights:
            if full_only and not self.full[s]:
                continue
            y, p = self.y[s], stages[s]
            keep = (y >= 0) & (artifacts | (self.published[s] >= 0))
            p = np.where(p < 0, 5, p)
            c[self.person[s]] += np.bincount(y[keep] * 6 + p[keep], minlength=30).reshape(5, 6)
        return c

    def point_and_boot(self, stages, **kw):
        c = self.confusion(stages, **kw)
        return scores(c.sum(0)), np.array([scores(np.tensordot(w, c, 1)) for w in self.weights])


def interval(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def holm(p):
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[j]))
        out[j] = running
    return out
