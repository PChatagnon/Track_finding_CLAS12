"""Permutation-invariant metrics for cluster -> track assignment."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


def align_labels_to_true(
    y_true: np.ndarray, y_pred: np.ndarray
) -> np.ndarray:
    """Rename predicted groups to true track ids by maximum cluster overlap.

    This is intended for display/evaluation only: it does not change which
    clusters share a predicted group, only the integer used to name that group.
    Predicted groups without a true match get fresh ids above the largest true
    track id.  Noise (``-1``) is left untouched.
    """
    out = np.asarray(y_pred).copy()
    t_ids = np.unique(y_true[y_true > 0])
    p_ids = np.unique(y_pred[y_pred > 0])
    if len(t_ids) == 0 or len(p_ids) == 0:
        return out

    overlap = np.zeros((len(p_ids), len(t_ids)), dtype=np.int64)
    for a, p in enumerate(p_ids):
        for b, t in enumerate(t_ids):
            overlap[a, b] = np.sum((y_pred == p) & (y_true == t))

    rows, cols = linear_sum_assignment(-overlap)
    mapping: dict[int, int] = {}
    used: set[int] = set()
    for a, b in zip(rows, cols):
        if overlap[a, b] > 0:
            mapping[int(p_ids[a])] = int(t_ids[b])
            used.add(int(t_ids[b]))

    next_id = int(t_ids.max()) + 1
    for p in p_ids:
        p = int(p)
        if p in mapping:
            continue
        while next_id in used:
            next_id += 1
        mapping[p] = next_id
        used.add(next_id)
        next_id += 1

    src = np.asarray(y_pred)
    for old, new in mapping.items():
        out[src == old] = new
    return out


def _hungarian_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, int]:
    """Optimal one-to-one matching of predicted track ids to true track ids.

    Noise (-1) is not matched; only clusters in true tracks are considered.
    """
    used = y_true > 0
    if used.sum() == 0:
        return float("nan"), 0
    t_ids = np.unique(y_true[used])
    p_ids = np.unique(y_pred[used])
    p_ids = p_ids[p_ids > 0]
    if len(p_ids) == 0:
        return 0.0, int(used.sum())
    m = np.zeros((len(t_ids), len(p_ids)), dtype=np.int64)
    for a, t in enumerate(t_ids):
        for b, p in enumerate(p_ids):
            m[a, b] = np.sum((y_true == t) & (y_pred == p))
    rows, cols = linear_sum_assignment(-m)
    matched = int(m[rows, cols].sum())
    return matched / used.sum(), int(used.sum())


def evaluate_event(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    used = y_true > 0
    noise = ~used

    if used.sum() >= 2 and len(np.unique(y_true[used])) >= 1:
        out["ari_used"] = adjusted_rand_score(y_true[used], y_pred[used])
        out["acc_matched"], _ = _hungarian_accuracy(y_true, y_pred)
    else:
        out["ari_used"] = float("nan")
        out["acc_matched"] = float("nan")
    out["ari_all"] = adjusted_rand_score(y_true, y_pred)

    # track efficiency: fraction of each true track captured by its best
    # predicted track (predicted noise does not count as a match)
    effs = []
    for t in np.unique(y_true[used]):
        m = y_true == t
        p = y_pred[m]
        p = p[p > 0]
        if len(p) == 0:
            effs.append(0.0)
        else:
            vals, counts = np.unique(p, return_counts=True)
            effs.append(float(counts.max() / m.sum()))
    if effs:
        effs = np.asarray(effs)
        out["track_eff"] = float(effs.mean())
        out["track_found50"] = float((effs >= 0.5).mean())
        out["track_found70"] = float((effs >= 0.7).mean())
    else:
        out["track_eff"] = float("nan")
        out["track_found50"] = float("nan")
        out["track_found70"] = float("nan")

    # purity / fake rate over predicted tracks
    pred_ids = np.unique(y_pred[y_pred > 0])
    purities, sizes, fake = [], [], 0
    for p in pred_ids:
        m = y_pred == p
        vals, counts = np.unique(y_true[m], return_counts=True)
        # majority may be noise (-1); it never counts as a real track match
        best = counts.max()
        purity = best / m.sum()
        purities.append(purity)
        sizes.append(m.sum())
        if purity < 0.5 or vals[counts.argmax()] <= 0:
            fake += 1
    out["purity"] = float(np.average(purities, weights=sizes)) if purities else float("nan")
    out["fake_rate"] = float(fake / len(pred_ids)) if pred_ids.size else float("nan")
    out["n_pred_tracks"] = float(len(pred_ids))
    out["n_true_tracks"] = float(len(np.unique(y_true[used])))

    out["used_recall"] = float((y_pred[used] > 0).mean()) if used.sum() else float("nan")
    out["noise_rejection"] = float((y_pred[noise] < 0).mean()) if noise.sum() else float("nan")
    return out


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(vals.mean()) if len(vals) else float("nan")
    return out
