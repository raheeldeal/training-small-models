from __future__ import annotations

import numpy as np
import torch

from .data import EventStore, time_features


def collate(windows, max_len):
    """windows: list of (codes [n,F], times [n]). Left-aligned, right-padded."""
    B = len(windows)
    nf = windows[0][0].shape[1]
    codes = np.zeros((B, max_len, nf), dtype=np.int64)
    logdt = np.zeros((B, max_len), dtype=np.float32)
    cal = np.zeros((B, max_len, 3), dtype=np.int64)
    pad = np.ones((B, max_len), dtype=bool)
    for i, (c, t) in enumerate(windows):
        n = len(c)
        if n == 0:
            continue
        codes[i, :n] = c
        dt, cl = time_features(t)
        logdt[i, :n] = dt
        cal[i, :n] = cl
        pad[i, :n] = False
    return (torch.from_numpy(codes), torch.from_numpy(logdt), torch.from_numpy(cal), torch.from_numpy(pad))


class PretrainSampler:
    """Random windows: pick a client (weighted toward clients with history), pick a random end point."""

    def __init__(self, store: EventStore, max_len: int, clients: np.ndarray | None = None, seed: int = 0, min_events: int = 4):
        self.s = store
        self.L = max_len
        lens = np.diff(store.offsets)
        idx = np.arange(len(lens)) if clients is None else clients
        idx = idx[lens[idx] >= min_events]
        self.idx = idx
        w = np.sqrt(lens[idx].astype("float64"))
        self.p = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, B):
        cis = self.rng.choice(self.idx, size=B, p=self.p)
        wins = []
        for ci in cis:
            s, e = self.s.offsets[ci], self.s.offsets[ci + 1]
            end = self.rng.integers(min(s + 4, e), e + 1)
            wins.append(self.s.window(ci, end, self.L))
        return collate(wins, self.L)
