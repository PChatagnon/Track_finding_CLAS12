"""Feature engineering for CVT cluster graphs.

Raw per-cluster input (9 columns, in this order):
    x1, y1, z1, x2, y2, z2, sector, layer, detector
where detector = 0 (BST) or 1 (BMT).  All features below are deterministic
functions of those 9 columns, so no `trkID` information can leak into the
network.

The cluster is represented by the two endpoints of the crossing-strip
segment.  Their midpoint is the best estimate of the hit position, and the
endpoint difference contains the local strip direction / size information.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

SCALE = 25.0  # approximate maximum |coordinate| in cm, keeps inputs O(1)


def _norm(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt(torch.clamp((v * v).sum(dim=-1), min=eps))


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def _one_hot(idx: torch.Tensor, n: int) -> torch.Tensor:
    return F.one_hot(idx.clamp(0, n - 1), n).float()


def node_features(g: torch.Tensor) -> torch.Tensor:
    """g: (..., 9) -> (..., F_node)"""
    x1, y1, z1, x2, y2, z2 = (g[..., i] for i in range(6))
    sec = g[..., 6].long()
    lay = g[..., 7].long()
    det = g[..., 8].long()

    p1 = torch.stack((x1, y1, z1), dim=-1)
    p2 = torch.stack((x2, y2, z2), dim=-1)
    mid = 0.5 * (p1 + p2)
    d = p2 - p1
    length = _norm(d)
    u = d / length.unsqueeze(-1).clamp_min(1e-6)

    r1 = torch.hypot(x1, y1)
    r2 = torch.hypot(x2, y2)
    phi1 = torch.atan2(y1, x1)
    phi2 = torch.atan2(y2, x2)

    sec_ang = 2.0 * math.pi * sec.float() / 18.0
    feats = [
        p1 / SCALE,
        p2 / SCALE,
        mid / SCALE,
        (r1 / SCALE).unsqueeze(-1),
        (r2 / SCALE).unsqueeze(-1),
        torch.sin(phi1).unsqueeze(-1),
        torch.cos(phi1).unsqueeze(-1),
        torch.sin(phi2).unsqueeze(-1),
        torch.cos(phi2).unsqueeze(-1),
        d / SCALE,
        (length / SCALE).unsqueeze(-1),
        u,
        det.float().unsqueeze(-1),
        (1 - det).float().unsqueeze(-1),
        torch.sin(sec_ang).unsqueeze(-1),
        torch.cos(sec_ang).unsqueeze(-1),
        (lay.float() / 6.0).unsqueeze(-1),
        _one_hot(lay - 1, 6),
        _one_hot(sec - 1, 18),
        _one_hot(det * 6 + lay - 1, 12),
    ]
    return torch.cat(feats, dim=-1)


NODE_DIM = 63


def pair_bias_features(g: torch.Tensor) -> torch.Tensor:
    """Symmetric, low-dimensional pair features for attention bias.

    g: (B, N, 9) -> (B, N, N, P_bias)
    """
    mid = 0.5 * (
        torch.stack((g[..., 0], g[..., 1], g[..., 2]), dim=-1)
        + torch.stack((g[..., 3], g[..., 4], g[..., 5]), dim=-1)
    )
    r = torch.hypot(mid[..., 0], mid[..., 1])
    phi = torch.atan2(mid[..., 1], mid[..., 0])
    sec = g[..., 6]
    lay = g[..., 7]
    det = g[..., 8]

    pi = mid.unsqueeze(2)  # B,N,1,3
    pj = mid.unsqueeze(1)  # B,1,N,3
    d = pi - pj
    dist = _norm(d)
    dxy = torch.hypot(d[..., 0], d[..., 1])
    dr = r.unsqueeze(2) - r.unsqueeze(1)
    dphi = _wrap(phi.unsqueeze(2) - phi.unsqueeze(1))
    dsec = _wrap(2.0 * math.pi * (sec.unsqueeze(2) - sec.unsqueeze(1)) / 18.0)

    cross = torch.cross(pi.expand_as(d), pj.expand_as(d), dim=-1)
    impact = _norm(cross) / dist.clamp_min(1e-6)
    ri = r.unsqueeze(2)
    rj = r.unsqueeze(1)
    cos_open = (pi * pj).sum(-1) / (ri * rj).clamp_min(1e-6)
    cos_open = cos_open.clamp(-1.0, 1.0)

    same_det = (det.unsqueeze(2) == det.unsqueeze(1)).float()
    same_sec = (sec.unsqueeze(2) == sec.unsqueeze(1)).float()
    dlayer = (lay.unsqueeze(2) - lay.unsqueeze(1)).abs() / 6.0
    det_sum = (det.unsqueeze(2) + det.unsqueeze(1)) / 2.0  # 0, 0.5, 1

    feats = [
        d[..., 0].abs() / SCALE,
        d[..., 1].abs() / SCALE,
        d[..., 2].abs() / SCALE,
        dist / SCALE,
        dxy / SCALE,
        dr.abs() / SCALE,
        dphi.abs().sin().abs(),
        torch.cos(dphi),
        same_det,
        det_sum,
        dlayer,
        same_sec,
        torch.cos(dsec),
        impact / SCALE,
        cos_open,
    ]
    return torch.stack(feats, dim=-1)


BIAS_DIM = 15


def pair_edge_features(
    g: torch.Tensor, bi: torch.Tensor, i: torch.Tensor, j: torch.Tensor
) -> torch.Tensor:
    """Full symmetric pair features for selected pairs.

    g: (B, N, 9); bi, i, j: (M,) long.  Returns (M, P_edge).
    """
    gi = g[bi, i]  # M,9
    gj = g[bi, j]

    p1i = gi[:, 0:3]
    p1j = gj[:, 0:3]
    p2i = gi[:, 3:6]
    p2j = gj[:, 3:6]
    mi = 0.5 * (p1i + p2i)
    mj = 0.5 * (p1j + p2j)
    d = mi - mj
    dist = _norm(d)
    dxy = torch.hypot(d[:, 0], d[:, 1])
    dmid = 0.5 * (mi + mj)

    ri = torch.hypot(mi[:, 0], mi[:, 1])
    rj = torch.hypot(mj[:, 0], mj[:, 1])
    phi_i = torch.atan2(mi[:, 1], mi[:, 0])
    phi_j = torch.atan2(mj[:, 1], mj[:, 0])
    dphi = _wrap(phi_i - phi_j)

    ui = p2i - p1i
    uj = p2j - p1j
    li = _norm(ui).clamp_min(1e-6)
    lj = _norm(uj).clamp_min(1e-6)
    ui = ui / li.unsqueeze(-1)
    uj = uj / lj.unsqueeze(-1)
    dot_u = (ui * uj).sum(-1)
    cross_u = _norm(torch.cross(ui, uj, dim=-1))

    # line through the two midpoints; distance of closest approach to origin
    cross_p = torch.cross(mi, d, dim=-1)
    impact = _norm(cross_p) / dist.clamp_min(1e-6)
    # point where that line crosses z=0.  When the pair is almost parallel to
    # the xy plane the extrapolation is undefined; substitute zero instead of
    # producing huge values.
    dz = d[:, 2]
    safe_dz = torch.where(dz.abs() > 1e-3, dz, torch.ones_like(dz) * 1e-3)
    t = (-mi[:, 2] / safe_dz).clamp(-10.0, 10.0)
    t = torch.where(dz.abs() > 1e-3, t, torch.zeros_like(t))
    x0 = mi[:, 0] + t * d[:, 0]
    y0 = mi[:, 1] + t * d[:, 1]
    r0 = torch.hypot(x0, y0)

    cos_open = (mi * mj).sum(-1) / (ri * rj).clamp_min(1e-6)
    cos_open = cos_open.clamp(-1.0, 1.0)

    sec_i, sec_j = gi[:, 6], gj[:, 6]
    lay_i, lay_j = gi[:, 7], gj[:, 7]
    det_i, det_j = gi[:, 8], gj[:, 8]
    dsec = _wrap(2.0 * math.pi * (sec_i - sec_j) / 18.0)
    # 0 = BST-BST, 1 = mixed, 2 = BMT-BMT
    det_pair = _one_hot((det_i + det_j).long(), 3)

    feats = [
        (d[:, 0].abs() / SCALE).unsqueeze(-1),
        (d[:, 1].abs() / SCALE).unsqueeze(-1),
        (d[:, 2].abs() / SCALE).unsqueeze(-1),
        (dist / SCALE).unsqueeze(-1),
        (dxy / SCALE).unsqueeze(-1),
        (d[:, 2].abs() / SCALE).unsqueeze(-1),
        dmid / SCALE,
        (ri / SCALE).unsqueeze(-1),
        (rj / SCALE).unsqueeze(-1),
        (ri - rj).abs().unsqueeze(-1) / SCALE,
        (phi_i / math.pi).unsqueeze(-1),
        (phi_j / math.pi).unsqueeze(-1),
        torch.cos(dphi).unsqueeze(-1),
        dphi.abs().sin().abs().unsqueeze(-1),
        (dphi.abs() / math.pi).unsqueeze(-1),
        (gi[:, 0:6] - gj[:, 0:6]).abs() / SCALE,
        det_i.float().unsqueeze(-1),
        det_j.float().unsqueeze(-1),
        (det_i == det_j).float().unsqueeze(-1),
        det_pair,
        (sec_i.float() / 18.0).unsqueeze(-1),
        (sec_j.float() / 18.0).unsqueeze(-1),
        (sec_i == sec_j).float().unsqueeze(-1),
        (dsec.abs() / math.pi).unsqueeze(-1),
        (torch.cos(dsec)).unsqueeze(-1),
        (lay_i.float() / 6.0).unsqueeze(-1),
        (lay_j.float() / 6.0).unsqueeze(-1),
        ((lay_i - lay_j).abs().float() / 6.0).unsqueeze(-1),
        (lay_i == lay_j).float().unsqueeze(-1),
        dot_u.unsqueeze(-1),
        cross_u.unsqueeze(-1),
        (impact / SCALE).unsqueeze(-1),
        cos_open.unsqueeze(-1),
        (x0 / SCALE).unsqueeze(-1),
        (y0 / SCALE).unsqueeze(-1),
        (r0 / SCALE).unsqueeze(-1),
    ]
    return torch.cat(feats, dim=-1)


EDGE_DIM = 45


if __name__ == "__main__":
    g = torch.randn(2, 7, 9)
    g[..., 6] = torch.randint(1, 19, (2, 7)).float()
    g[..., 7] = torch.randint(1, 7, (2, 7)).float()
    g[..., 8] = torch.randint(0, 2, (2, 7)).float()
    nf = node_features(g)
    bf = pair_bias_features(g)
    ef = pair_edge_features(g, torch.zeros(3, dtype=torch.long), torch.arange(3), torch.arange(3) + 1)
    print("node", nf.shape, NODE_DIM, "bias", bf.shape, BIAS_DIM, "edge", ef.shape, EDGE_DIM)
