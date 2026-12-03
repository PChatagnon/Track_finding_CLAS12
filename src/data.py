"""Dataset / batching utilities for the CVT cluster GNN."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .track_features import TRACK_FEAT_DIM, track_features_from_g


@dataclass
class Event:
    g: np.ndarray      # (N, 9) float32
    y: np.ndarray      # (N,) int16, -1 = noise, >0 = track id
    n_tracks: int
    track_nodes: list[np.ndarray] = field(default_factory=list)
    track_tids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int16))
    track_p: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    track_q: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))


class ClusterEvents(Dataset):
    def __init__(self, npz_path: str | Path, event_ids: np.ndarray | None = None):
        d = np.load(npz_path)
        feats = d["features"].astype(np.float32)
        self.offsets = d["offsets"].astype(np.int64)
        self.labels = d["label"].astype(np.int16)
        self.n_tracks = d["n_tracks"].astype(np.int16)
        self.track_offsets = (
            d["track_offsets"].astype(np.int64)
            if "track_offsets" in d.files
            else np.zeros(len(self.offsets), dtype=np.int64)
        )
        self.track_ids = (
            d["track_id"].astype(np.int16)
            if "track_id" in d.files
            else np.zeros(0, np.int16)
        )
        self.track_p = (
            d["track_p"].astype(np.float32)
            if "track_p" in d.files
            else np.zeros(0, np.float32)
        )
        self.track_q = (
            d["track_q"].astype(np.int8)
            if "track_q" in d.files
            else np.zeros(0, np.int8)
        )
        sector = d["sector"].astype(np.float32)
        layer = d["layer"].astype(np.float32)
        detector = d["detector"].astype(np.float32)
        self.g = np.concatenate(
            [feats, sector[:, None], layer[:, None], detector[:, None]], axis=1
        ).astype(np.float32)
        self.event_ids = (
            np.arange(len(self.offsets) - 1, dtype=np.int64)
            if event_ids is None
            else np.asarray(event_ids, dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self.event_ids)

    def __getitem__(self, idx: int) -> Event:
        ie = int(self.event_ids[idx])
        lo, hi = self.offsets[ie], self.offsets[ie + 1]
        y = self.labels[lo:hi]
        if len(self.track_ids):
            tlo, thi = self.track_offsets[ie], self.track_offsets[ie + 1]
            tids = self.track_ids[tlo:thi]
            groups = [np.flatnonzero(y == int(t)) for t in tids]
            keep = [k for k, g in enumerate(groups) if len(g)]
            groups = [groups[k] for k in keep]
            tt = tids[keep]
            tp = self.track_p[tlo:thi][keep]
            tq = self.track_q[tlo:thi][keep]
        else:
            groups, tt = [], np.zeros(0, np.int16)
            tp, tq = np.zeros(0, np.float32), np.zeros(0, np.int8)
        return Event(
            self.g[lo:hi], y, int(self.n_tracks[ie]),
            track_nodes=groups, track_tids=tt, track_p=tp, track_q=tq,
        )


def split_event_ids(n_events: int, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_events)
    n_train = int(0.70 * n_events)
    n_val = int(0.15 * n_events)
    return {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }


def _all_pairs(idx: np.ndarray) -> list[tuple[int, int]]:
    return list(itertools.combinations(idx.tolist(), 2))


def sample_edge_pairs(
    g: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    max_noise_pairs: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pair_idx, edge_label) for one event.

    All pairs between track-used clusters are kept.  Pairs involving noise are
    sampled, with emphasis on hard negatives (noise near a used cluster).
    """
    used = np.flatnonzero(y > 0)
    noise = np.flatnonzero(y < 0)
    pairs: list[tuple[int, int]] = []
    labels: list[int] = []

    # Balanced, informative part: every pair of used clusters.
    for i, j in _all_pairs(used):
        pairs.append((i, j))
        labels.append(1 if y[i] == y[j] else 0)

    n_used_pairs = len(pairs)
    n_noise_target = min(max_noise_pairs, max(64, 4 * max(n_used_pairs, 1)))

    if len(noise) and n_noise_target > 0:
        mid = 0.5 * (g[:, :3] + g[:, 3:6])
        hard: list[tuple[int, int]] = []
        if len(used):
            # nearest noise clusters to each used cluster -> hard negatives
            d2 = ((mid[used, None, :] - mid[noise][None, :, :]) ** 2).sum(-1)
            k = min(5, len(noise))
            nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
            for row, u in enumerate(used):
                for col in nn[row]:
                    hard.append((int(u), int(noise[col])))
        # random mixed and noise-noise pairs
        while len(hard) < n_noise_target:
            if len(used) and (len(noise) < 2 or rng.random() < 0.5):
                hard.append((int(rng.choice(used)), int(rng.choice(noise))))
            elif len(noise) >= 2:
                a, b = rng.choice(noise, size=2, replace=False)
                hard.append((int(a), int(b)))
            else:
                break
        # canonicalise and deduplicate
        seen: set[tuple[int, int]] = set()
        for i, j in hard:
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            pairs.append(key)
            labels.append(0)

    if not pairs:
        # empty / single-cluster events: sample any pair as a negative
        n = len(g)
        if n >= 2:
            for _ in range(min(8, n * (n - 1) // 2)):
                i, j = rng.choice(n, size=2, replace=False)
                pairs.append((int(min(i, j)), int(max(i, j))))
                labels.append(0)

    if not pairs:
        return np.zeros((0, 2), np.int64), np.zeros(0, np.float32)
    return np.asarray(pairs, np.int64), np.asarray(labels, np.float32)


def _collate_tracks(events: list[Event], nmax: int) -> dict[str, torch.Tensor]:
    b = len(events)
    tmax = max(1, max(len(e.track_nodes) for e in events))
    if tmax == 1 and all(len(e.track_nodes) == 0 for e in events):
        tmax = 1
    track_mask = np.zeros((b, tmax, nmax), dtype=bool)
    track_feat = np.zeros((b, tmax, TRACK_FEAT_DIM), dtype=np.float32)
    track_p = np.zeros((b, tmax), dtype=np.float32)
    track_q = np.zeros((b, tmax), dtype=np.int8)
    track_valid = np.zeros((b, tmax), dtype=bool)
    for k, ev in enumerate(events):
        for t, idx in enumerate(ev.track_nodes):
            idx = np.asarray(idx, dtype=np.int64)
            track_mask[k, t, idx] = True
            track_valid[k, t] = True
            track_feat[k, t] = track_features_from_g(ev.g[idx])
            track_p[k, t] = ev.track_p[t]
            track_q[k, t] = ev.track_q[t]
    return {
        "track_mask": torch.from_numpy(track_mask),
        "track_feat": torch.from_numpy(track_feat),
        "track_p": torch.from_numpy(track_p),
        "track_q": torch.from_numpy(track_q),
        "track_valid": torch.from_numpy(track_valid),
    }


def collate_train(
    events: list[Event],
    rng: np.random.Generator,
    max_edges: int = 6000,
) -> dict[str, torch.Tensor]:
    b = len(events)
    nmax = max(1, max(len(e.g) for e in events))
    g = np.zeros((b, nmax, 9), np.float32)
    mask = np.zeros((b, nmax), bool)
    y = np.full((b, nmax), -1, np.int16)

    eb, ei, ej, el = [], [], [], []
    for k, ev in enumerate(events):
        n = len(ev.g)
        g[k, :n] = ev.g
        mask[k, :n] = True
        y[k, :n] = ev.y
        p, lab = sample_edge_pairs(ev.g, ev.y, rng)
        if len(p):
            eb.append(np.full(len(p), k, np.int64))
            ei.append(p[:, 0])
            ej.append(p[:, 1])
            el.append(lab)

    if eb:
        eb = np.concatenate(eb)
        ei = np.concatenate(ei)
        ej = np.concatenate(ej)
        el = np.concatenate(el)
        if len(el) > max_edges:
            pos = np.flatnonzero(el > 0.5)
            neg = np.flatnonzero(el <= 0.5)
            n_pos = min(len(pos), max_edges // 2)
            n_neg = max_edges - n_pos
            keep = np.concatenate(
                [rng.choice(pos, n_pos, replace=False), rng.choice(neg, min(n_neg, len(neg)), replace=False)]
            )
            eb, ei, ej, el = eb[keep], ei[keep], ej[keep], el[keep]
    else:
        eb = np.zeros(0, np.int64)
        ei = np.zeros(0, np.int64)
        ej = np.zeros(0, np.int64)
        el = np.zeros(0, np.float32)

    return {
        "g": torch.from_numpy(g),
        "mask": torch.from_numpy(mask),
        "y": torch.from_numpy(y),
        "edge_b": torch.from_numpy(eb),
        "edge_i": torch.from_numpy(ei),
        "edge_j": torch.from_numpy(ej),
        "edge_label": torch.from_numpy(el),
        **_collate_tracks(events, nmax),
    }


def collate_eval(events: list[Event]) -> dict[str, torch.Tensor]:
    b = len(events)
    nmax = max(1, max(len(e.g) for e in events))
    g = np.zeros((b, nmax, 9), np.float32)
    mask = np.zeros((b, nmax), bool)
    y = np.full((b, nmax), -1, np.int16)
    lengths = np.zeros(b, np.int64)
    for k, ev in enumerate(events):
        n = len(ev.g)
        g[k, :n] = ev.g
        mask[k, :n] = True
        y[k, :n] = ev.y
        lengths[k] = n
    return {
        "g": torch.from_numpy(g),
        "mask": torch.from_numpy(mask),
        "y": torch.from_numpy(y),
        "lengths": torch.from_numpy(lengths),
        **_collate_tracks(events, nmax),
    }
