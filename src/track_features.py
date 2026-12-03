"""Fixed-size features for a group of clusters belonging to one track.

These features are deterministic functions of the same nine per-cluster
inputs used by the track finder:

    x1, y1, z1, x2, y2, z2, sector, layer, detector

They summarise the shape of the candidate track: hit multiplicity, radial
and azimuthal span, the local bend dphi/dr (which is sensitive to charge and
transverse momentum), the z-versus-radius slope, and a transverse circle fit.
The CVT track bank is *not* used here; it only supplies regression targets.
"""
from __future__ import annotations

import numpy as np

SCALE = 25.0
TRACK_FEAT_DIM = 54


def _zeros() -> np.ndarray:
    return np.zeros(TRACK_FEAT_DIM, np.float32)


def _polyfit(x: np.ndarray, y: np.ndarray, deg: int) -> np.ndarray:
    if len(x) < deg + 1 or float(np.ptp(x)) < 1e-6:
        return np.zeros(deg + 1, np.float64)
    try:
        return np.polyfit(x, y, deg)
    except (np.linalg.LinAlgError, ValueError):
        return np.zeros(deg + 1, np.float64)


def track_features_from_g(g: np.ndarray) -> np.ndarray:
    """g: (n, 9) cluster rows for one candidate track -> (TRACK_FEAT_DIM,)."""
    g = np.asarray(g, dtype=np.float64)
    n = len(g)
    if n == 0:
        return _zeros()

    p1 = g[:, 0:3]
    p2 = g[:, 3:6]
    mid = 0.5 * (p1 + p2)
    x, y, z = mid[:, 0], mid[:, 1], mid[:, 2]
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    detector = g[:, 8].astype(np.int64)
    layer = np.clip(g[:, 7].astype(np.int64), 1, 6)
    sector = np.clip(g[:, 6].astype(np.int64), 1, 18)

    order = np.argsort(r)
    rs, phis, zs = r[order], phi[order], z[order]
    xs, ys = x[order], y[order]
    phi_u = np.unwrap(phis)
    dr = rs - rs[0]
    dphi = phi_u - phi_u[0]
    dr_mean = float(np.mean(dr))

    # dphi = c2*dr^2 + c1*dr + c0.  The derivative at the mean radius is a
    # signed curvature estimate; the sign is a charge-sensitive observable.
    c2, c1, c0 = _polyfit(dr, dphi, 2)
    curvature = 2.0 * c2 * dr_mean + c1

    # z versus radial distance (helix pitch)
    z1c, z0c = _polyfit(dr, zs, 1)
    z_fit = z1c * dr + z0c
    z_res = float(np.std(zs - z_fit)) if n >= 2 else 0.0

    # transverse circle fit x^2+y^2 + D*x + E*y + F = 0
    circle_r = circle_res = 0.0
    circle_cx = circle_cy = 0.0
    if n >= 3 and float(np.ptp(xs)) + float(np.ptp(ys)) > 1e-6:
        a = np.stack([xs, ys, np.ones_like(xs)], axis=1)
        b = -(xs * xs + ys * ys)
        try:
            sol, *_ = np.linalg.lstsq(a, b, rcond=None)
            cx, cy = -0.5 * sol[0], -0.5 * sol[1]
            r2 = cx * cx + cy * cy - sol[2]
            if r2 > 1e-8:
                circle_r = float(np.sqrt(r2))
                circle_cx, circle_cy = float(cx), float(cy)
                circle_res = float(np.std(np.hypot(xs - cx, ys - cy) - circle_r))
        except np.linalg.LinAlgError:
            pass

    cross_sum = float(np.sum(xs[:-1] * ys[1:] - ys[:-1] * xs[1:])) if n >= 2 else 0.0
    bend_sign = float(np.sign(cross_sum)) if cross_sum != 0.0 else 0.0
    circle_corr = 0.0
    if circle_r > 1e-6:
        circle_corr = bend_sign * abs(1.0 / circle_r)

    d = p2 - p1
    length = np.linalg.norm(d, axis=1)
    unit = d / np.maximum(length[:, None], 1e-6)
    mean_dir = unit.mean(axis=0)

    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    phi_conc = float(np.hypot(sin_phi.mean(), cos_phi.mean()))
    phi_range = float(np.ptp(phi_u)) if n >= 2 else 0.0
    abs_dphi = np.abs(np.diff(phi_u)) if n >= 2 else np.zeros(1)

    layer_cnt = np.bincount(layer - 1, minlength=6).astype(np.float64) / 6.0
    n_layers = float(len(np.unique(layer)))
    n_sectors = float(len(np.unique(sector)))
    n_bst = float(np.sum(detector == 0))
    n_bmt = float(np.sum(detector == 1))

    feats = [
        n / 15.0,
        n_bst / 15.0,
        n_bmt / 15.0,
        n_layers / 6.0,
        n_sectors / 18.0,
        float(np.min(r)) / SCALE,
        float(np.max(r)) / SCALE,
        float(np.mean(r)) / SCALE,
        float(np.std(r)) / SCALE,
        float(np.ptp(r)) / SCALE,
        float(np.mean(z)) / SCALE,
        float(np.std(z)) / SCALE,
        float(np.min(z)) / SCALE,
        float(np.max(z)) / SCALE,
        float(np.ptp(z)) / SCALE,
        float(np.mean(x)) / SCALE,
        float(np.mean(y)) / SCALE,
        float(np.std(x)) / SCALE,
        float(np.std(y)) / SCALE,
        float(np.mean(sin_phi)),
        float(np.mean(cos_phi)),
        phi_conc,
        phi_range / np.pi,
        float(dphi[-1]) / np.pi if n >= 2 else 0.0,
        float(np.sum(np.abs(np.diff(phi_u)))) / np.pi if n >= 2 else 0.0,
        float(np.mean(abs_dphi)) / np.pi,
        float(np.max(abs_dphi)) / np.pi,
        c1 / 10.0,
        c2 * SCALE / 10.0,
        curvature / 10.0,
        circle_r / SCALE,
        circle_res / SCALE,
        circle_corr * SCALE,
        circle_cx / SCALE,
        circle_cy / SCALE,
        z1c / 10.0,
        z0c / SCALE,
        z_res / SCALE,
        float(xs[0]) / SCALE,
        float(ys[0]) / SCALE,
        float(zs[0]) / SCALE,
        float(xs[-1]) / SCALE,
        float(ys[-1]) / SCALE,
        float(zs[-1]) / SCALE,
        float(mean_dir[0]),
        float(mean_dir[1]),
        float(mean_dir[2]),
        float(np.mean(length)) / SCALE,
        *layer_cnt.tolist(),
    ]
    out = np.asarray(feats, dtype=np.float32)
    assert len(out) == TRACK_FEAT_DIM, (len(out), TRACK_FEAT_DIM)
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0).clip(-10.0, 10.0)


def track_features_from_groups(g: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    out = np.zeros((len(groups), TRACK_FEAT_DIM), np.float32)
    for t, idx in enumerate(groups):
        out[t] = track_features_from_g(g[np.asarray(idx, dtype=np.int64)])
    return out
