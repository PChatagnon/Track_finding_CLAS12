"""Turn edge probabilities into track labels (unknown number of tracks)."""

from __future__ import annotations

import numpy as np
import torch


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n
        self.members = {i: [i] for i in range(n)}

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.members[ra].extend(self.members.pop(rb))
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return ra


def _layer_key(g_row: np.ndarray) -> tuple[int, int]:
    return int(g_row[8]), int(g_row[7])  # detector, layer


def complete_linkage_cluster(
    g_event: np.ndarray,
    candidates: np.ndarray,
    prob: np.ndarray,
    tau_edge: float = 0.5,
    tau_complete: float = 0.4,
    min_size: int = 3,
    require_bst: bool = True,
    enforce_one_per_layer: bool = True,
    linkage: str = "complete",
) -> np.ndarray:
    """Greedy agglomerative clustering with a configurable linkage.

    Parameters
    ----------
    g_event : (N, 9) raw cluster features for one event
    candidates : (C,) indices into g_event that passed the node (used) cut
    prob : (C, C) symmetric same-track probability matrix

    Returns
    -------
    labels : (N,) int32, -1 for noise, otherwise track id 1..K
    """
    n_all = len(g_event)
    labels = np.full(n_all, -1, dtype=np.int32)
    c = len(candidates)
    if c == 0:
        return labels
    if c == 1:
        return labels

    keys = [_layer_key(g_event[i]) for i in candidates]
    uf = UnionFind(c)
    layer_sets = [{keys[i]} for i in range(c)]

    edges = [(float(prob[a, b]), a, b) for a in range(c) for b in range(a + 1, c)]
    edges.sort(reverse=True)

    for p, a, b in edges:
        if p < tau_edge:
            break
        ra, rb = uf.find(a), uf.find(b)
        if ra == rb:
            continue
        if enforce_one_per_layer and (layer_sets[ra] & layer_sets[rb]):
            continue
        ma, mb = uf.members[ra], uf.members[rb]
        cross = prob[np.ix_(ma, mb)]
        if linkage == "complete":
            link_score = float(cross.min())
        elif linkage == "single":
            link_score = float(cross.max())
        elif linkage == "average":
            link_score = float(cross.mean())
        else:
            raise ValueError(f"unknown linkage: {linkage}")
        if link_score < tau_complete:
            continue
        root = uf.union(ra, rb)
        layer_sets[root] = layer_sets[ra] | layer_sets[rb]

    comps = []
    for root, members in uf.members.items():
        members = sorted(int(x) for x in members)
        if len(members) < min_size:
            continue
        dets = {int(g_event[candidates[x], 8]) for x in members}
        if require_bst and 0 not in dets:
            continue
        comps.append(members)

    # Deterministic ordering: largest first, then by mean z.
    def score(members):
        z = np.mean([g_event[candidates[x], 2] for x in members])
        return (-len(members), float(z))

    comps.sort(key=score)
    for tid, members in enumerate(comps, start=1):
        for x in members:
            labels[candidates[x]] = tid
    return labels


def candidate_probability_matrix(
    model,
    h: torch.Tensor,
    g: torch.Tensor,
    event_idx: int,
    candidates: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    c = len(candidates)
    prob = np.eye(c, dtype=np.float32)
    if c < 2:
        return prob
    ii, jj = np.triu_indices(c, k=1)
    b = torch.full((len(ii),), event_idx, dtype=torch.long, device=device)
    candidates = np.asarray(candidates, dtype=np.int64)
    i = torch.from_numpy(candidates[ii]).to(device)
    j = torch.from_numpy(candidates[jj]).to(device)
    with torch.no_grad():
        logits = model.edge_logits(h, g, b, i, j)
        p = torch.sigmoid(logits).float().cpu().numpy()
    prob[ii, jj] = p
    prob[jj, ii] = p
    return prob


def predict_event(
    g_event: np.ndarray,
    node_prob: np.ndarray,
    prob: np.ndarray,
    candidates: np.ndarray,
    tau_edge: float = 0.5,
    tau_complete: float = 0.4,
    min_size: int = 3,
    linkage: str = "complete",
) -> np.ndarray:
    return complete_linkage_cluster(
        g_event,
        candidates,
        prob,
        tau_edge=tau_edge,
        tau_complete=tau_complete,
        min_size=min_size,
        linkage=linkage,
    )
