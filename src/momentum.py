"""Track-level momentum/charge helpers and matching to true tracks."""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .track_features import track_features_from_groups


def groups_from_labels(labels: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    ids = np.unique(labels[labels > 0])
    return [np.flatnonzero(labels == int(t)) for t in ids], ids


@torch.no_grad()
def predict_groups(
    model,
    h: torch.Tensor,
    g_event: np.ndarray,
    event_idx: int,
    groups: list[np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the track head for arbitrary groups of clusters in one event."""
    n_groups = len(groups)
    if n_groups == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    feat = track_features_from_groups(g_event, groups)
    n = int(h.shape[1])
    mask = np.zeros((1, n_groups, n), dtype=bool)
    for t, idx in enumerate(groups):
        mask[0, t, np.asarray(idx, dtype=np.int64)] = True
    p, q_logit = model.track_predict(
        h[event_idx : event_idx + 1],
        torch.from_numpy(mask).to(device),
        torch.from_numpy(feat[None]).to(device),
    )
    return p[0].float().cpu().numpy(), q_logit[0].float().cpu().numpy()


def match_groups(
    y_true: np.ndarray, y_pred: np.ndarray, min_overlap_frac: float = 0.5
) -> list[tuple[int, int, int]]:
    """One-to-one match predicted groups to true tracks by cluster overlap.

    Returns ``(true_track_id, predicted_track_id, overlap)`` for matches that
    contain at least ``min_overlap_frac`` of the true track's clusters.
    """
    tids = np.unique(y_true[y_true > 0])
    pids = np.unique(y_pred[y_pred > 0])
    if len(tids) == 0 or len(pids) == 0:
        return []
    overlap = np.zeros((len(tids), len(pids)), dtype=np.int64)
    for a, t in enumerate(tids):
        mt = y_true == t
        for b, p in enumerate(pids):
            overlap[a, b] = np.sum(mt & (y_pred == p))
    rows, cols = linear_sum_assignment(-overlap)
    out = []
    for a, b in zip(rows, cols):
        if overlap[a, b] <= 0:
            continue
        size = np.sum(y_true == tids[a])
        if overlap[a, b] >= min_overlap_frac * size:
            out.append((int(tids[a]), int(pids[b]), int(overlap[a, b])))
    return out


def property_metrics(
    p_true: np.ndarray,
    p_pred: np.ndarray,
    q_true: np.ndarray,
    q_pred: np.ndarray,
) -> dict[str, float]:
    p_true = np.asarray(p_true, np.float64)
    p_pred = np.asarray(p_pred, np.float64)
    q_true = np.asarray(q_true, np.float64)
    q_pred = np.asarray(q_pred, np.float64)
    ok = np.isfinite(p_true) & np.isfinite(p_pred) & (p_true > 0)
    p_true, p_pred = p_true[ok], p_pred[ok]
    q_true, q_pred = q_true[ok], q_pred[ok]
    if len(p_true) == 0:
        return {
            "n": 0.0, "charge_acc": float("nan"),
            "p_rel_med": float("nan"), "p_rel_mean": float("nan"),
            "p_res68": float("nan"), "p_bias_med": float("nan"),
            "p_frac_within_20": float("nan"),
        }
    rel = (p_pred - p_true) / p_true
    absrel = np.abs(rel)
    return {
        "n": float(len(p_true)),
        "charge_acc": float(np.mean(np.sign(q_pred) == np.sign(q_true))),
        "p_rel_med": float(np.median(absrel)),
        "p_rel_mean": float(np.mean(absrel)),
        "p_res68": float(np.percentile(absrel, 68)),
        "p_bias_med": float(np.median(rel)),
        "p_frac_within_20": float(np.mean(absrel < 0.20)),
    }
