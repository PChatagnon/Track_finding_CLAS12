#!/usr/bin/env python3
"""Make XY event displays for the CVT cluster -> track assignment.

BST clusters are drawn at the midpoint of their two endpoints.  BMT has two
strip orientations:

* azimuthal (phi) strips, in layers 1, 4, 6: the marker is the point on the
  strip that is closest to the nearest BMT z-strip cluster of the same track
  (or the nearest z-strip cluster for noise).  Diamonds mark these points and
  a thin dotted line shows the association.
* axial (z) strips, in layers 2, 3, 5: the marker is a square at the strip's
  own layer position.

The legend gives momentum and charge as ``T1 p/q`` (momentum in GeV/c, charge
±1).  The left panel shows the true ``trkID`` groups and the right panel shows
the predicted groups for the same event.  Predicted display IDs are matched
one-to-one to true track IDs by cluster overlap so the two panels can be
compared directly; use ``--no-align-truth`` to show the raw predicted
numbering.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from src.metrics import align_labels_to_true, evaluate_event

# Held-out test events covering clean, over-split, merged and fake-track cases.
DEFAULT_EVENTS = [
    4360, 3484, 4950, 2743,   # high-multiplicity, nearly perfect
    4120, 4259, 3011,         # good, but a few extra groups
    707, 3834, 574,           # difficult: over-splitting / mixing
    1245, 1809,               # one true track; extra group or missed hits
]

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#bcbd22", "#17becf", "#aec7e8",
    "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94",
    "#f7b6d2", "#dbdb8d", "#9edae5", "#393b79", "#637939",
]


def midpoint_xy(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = 0.5 * (features[:, 0] + features[:, 3])
    y = 0.5 * (features[:, 1] + features[:, 4])
    return x, y


# Nominal layer radii in cm (layer -> radius).
BST_RADII = {
    1: 6.61,
    2: 6.95,
    3: 9.35,
    4: 9.69,
    5: 12.08,
    6: 12.43,
}
BMT_RADII = {
    1: 14.76,
    2: 16.26,
    3: 17.76,
    4: 19.26,
    5: 20.76,
    6: 22.26,
}
DETECTOR_RADII = sorted(set(BST_RADII.values()) | set(BMT_RADII.values()))

# BMT layer orientation: azimuthal (phi) strips and axial (z) strips.
BMT_PHI_LAYERS = (1, 4, 6)
BMT_Z_LAYERS = (2, 3, 5)


def draw_detector_layers(ax: plt.Axes, lim: float) -> None:
    """Draw the nominal BST/BMT layer circles as thin grey rings."""
    for radius in DETECTOR_RADII:
        if radius > lim * 1.02:
            continue
        ax.add_patch(
            plt.Circle(
                (0.0, 0.0), radius, fill=False, edgecolor="0.62",
                linewidth=0.65, alpha=0.75, zorder=0,
            )
        )


def strip_geometry(
    features: np.ndarray,
    detector: np.ndarray,
    layer: np.ndarray,
    labels: np.ndarray | None = None,
) -> dict:
    """Return the plotted point for each cluster.

    BMT phi strips (layers 1/4/6) are long azimuthal strips.  For each one we
    find the point on that strip closest to a BMT z-strip cluster (layers
    2/3/5) belonging to the same track; for noise we use the nearest z-strip
    cluster overall.  The marker is placed on the phi strip at that point.

    BMT z strips are drawn at their own layer position.  BST clusters use the
    ordinary endpoint midpoint.
    """
    x1, y1 = features[:, 0], features[:, 1]
    x2, y2 = features[:, 3], features[:, 4]
    r1 = np.hypot(x1, y1)
    r2 = np.hypot(x2, y2)
    phi1 = np.arctan2(y1, x1)
    phi2 = np.arctan2(y2, x2)
    dphi = (phi2 - phi1 + np.pi) % (2.0 * np.pi) - np.pi
    radius = 0.5 * (r1 + r2)

    is_bmt = detector == 1
    is_phi = is_bmt & np.isin(layer, list(BMT_PHI_LAYERS))
    is_z = is_bmt & np.isin(layer, list(BMT_Z_LAYERS))

    marker_x = 0.5 * (x1 + x2)
    marker_y = 0.5 * (y1 + y2)
    link_x = marker_x.copy()
    link_y = marker_y.copy()
    has_link = np.zeros(len(features), dtype=bool)

    z_idx = np.flatnonzero(is_z)
    if len(z_idx):
        for i in np.flatnonzero(is_phi):
            candidates = z_idx
            if labels is not None and labels[i] > 0:
                same = z_idx[labels[z_idx] == labels[i]]
                if len(same):
                    candidates = same
            best_d2 = np.inf
            best_phi = phi1[i] + 0.5 * dphi[i]
            best_j = -1
            for j in candidates:
                # Closest point on this phi strip to the z-strip cluster.
                delta = (np.arctan2(y1[j], x1[j])
                         - phi1[i] + np.pi) % (2.0 * np.pi) - np.pi
                lo, hi = min(0.0, float(dphi[i])), max(0.0, float(dphi[i]))
                delta = float(np.clip(delta, lo, hi))
                test_phi = phi1[i] + delta
                px = radius[i] * np.cos(test_phi)
                py = radius[i] * np.sin(test_phi)
                d2 = (px - x1[j]) ** 2 + (py - y1[j]) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_phi = test_phi
                    best_j = int(j)
            marker_x[i] = radius[i] * np.cos(best_phi)
            marker_y[i] = radius[i] * np.sin(best_phi)
            if best_j >= 0:
                link_x[i] = x1[best_j]
                link_y[i] = y1[best_j]
                has_link[i] = True

    return dict(
        radius=radius,
        phi1=phi1,
        dphi=dphi,
        is_bmt=is_bmt,
        is_phi=is_phi,
        is_z=is_z,
        layer=layer,
        marker_x=marker_x,
        marker_y=marker_y,
        link_x=link_x,
        link_y=link_y,
        has_link=has_link,
    )


def track_properties(
    labels: np.ndarray,
    p_per_cluster: np.ndarray | None,
    q_per_cluster: np.ndarray | None,
) -> dict[int, tuple[float, int]]:
    """Median momentum and majority charge for every positive track label."""
    props: dict[int, tuple[float, int]] = {}
    for tid in (int(t) for t in np.unique(labels) if t > 0):
        p = np.nan
        q = 0
        if p_per_cluster is not None:
            vals = p_per_cluster[labels == tid]
            vals = vals[np.isfinite(vals)]
            if len(vals):
                p = float(np.median(vals))
        if q_per_cluster is not None:
            vals = q_per_cluster[labels == tid]
            vals = vals[np.isfinite(vals)]
            if len(vals):
                q = int(np.sign(np.median(vals)))
        props[tid] = (p, q)
    return props


def _legend_label(tid: int, props: dict[int, tuple[float, int]] | None) -> str:
    if not props or tid not in props:
        return f"T{tid}"
    p, q = props[tid]
    if not np.isfinite(p):
        return f"T{tid}"
    qtxt = f"{q:+d}" if q else "?"
    return f"T{tid} {p:.2f}/{qtxt}"


def draw_panel(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    detector: np.ndarray,
    title: str,
    lim: float,
    note: str = "",
    props: dict[int, tuple[float, int]] | None = None,
    strip: dict | None = None,
) -> None:
    draw_detector_layers(ax, lim)
    noise = labels < 0
    fails = "noise / unassigned"
    handles: list[Line2D] = []
    legend_labels: list[str] = []

    if strip is not None:
        is_bmt = strip["is_bmt"]
        is_phi = strip["is_phi"]
        is_z = strip["is_z"]
        mx, my = strip["marker_x"], strip["marker_y"]
        for m, marker, size in (
            (noise & is_phi, "D", 26),
            (noise & is_z, "s", 24),
            (noise & ~is_bmt, "o", 22),
        ):
            if m.any():
                ax.scatter(mx[m], my[m], s=size, c="#bdbdbd", marker=marker,
                           edgecolors="black", linewidths=0.35,
                           alpha=0.6, zorder=1)
        handles.append(Line2D([0], [0], color="#bdbdbd", lw=0, marker="D",
                              markersize=6, markeredgecolor="black",
                              markeredgewidth=0.35, label=fails))
        legend_labels.append(fails)
    elif noise.any():
        ax.scatter(
            x[noise], y[noise], s=24, c="#bdbdbd", marker="o",
            edgecolors="black", linewidths=0.35,
            alpha=0.6, zorder=1, label=fails,
        )
        handles.append(Line2D([0], [0], color="#bdbdbd", lw=1.4, marker="o",
                              markersize=6, markeredgecolor="black",
                              markeredgewidth=0.35, label=fails))
        legend_labels.append(fails)

    track_ids = [int(t) for t in np.unique(labels) if t > 0]
    for k, tid in enumerate(track_ids):
        color = PALETTE[k % len(PALETTE)]
        if strip is not None:
            is_bmt = strip["is_bmt"]
            is_phi = strip["is_phi"]
            is_z = strip["is_z"]
            mx, my = strip["marker_x"], strip["marker_y"]
            # Dotted line from a phi strip point to the associated z strip.
            for i in np.flatnonzero((labels == tid) & is_phi & strip["has_link"]):
                ax.plot(
                    [mx[i], strip["link_x"][i]],
                    [my[i], strip["link_y"][i]],
                    color=color, lw=0.7, ls=":", alpha=0.55, zorder=2,
                )
            for mask, marker, size in (
                ((labels == tid) & ~is_bmt, "o", 34),
                ((labels == tid) & is_phi, "D", 38),
                ((labels == tid) & is_z, "s", 34),
            ):
                if mask.any():
                    ax.scatter(mx[mask], my[mask], s=size, c=color,
                               marker=marker, edgecolors="black",
                               linewidths=0.35, alpha=0.95, zorder=3)
        else:
            for det, marker in ((0, "o"), (1, "^")):
                m = (labels == tid) & (detector == det)
                if not m.any():
                    continue
                ax.scatter(
                    x[m], y[m], s=42, c=color, marker=marker,
                    edgecolors="black", linewidths=0.35, alpha=0.95,
                    zorder=3,
                )
        # One legend entry per track.
        label = _legend_label(tid, props)
        handles.append(Line2D([0], [0], color=color, lw=2.0, marker="D",
                              markersize=4.5, markeredgecolor="black",
                              markeredgewidth=0.3, label=label))
        legend_labels.append(label)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_title(title, fontsize=10)
    if note:
        ax.text(
            0.02, 0.98, note, transform=ax.transAxes, va="top", ha="left",
            fontsize=7.5, bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                    ec="0.75", alpha=0.85),
        )
    if handles:
        ax.legend(handles=handles, labels=legend_labels, fontsize=6.3, ncol=2,
                  loc="upper right", framealpha=0.9, borderpad=0.35,
                  handletextpad=0.3, columnspacing=0.7)


def add_footnote(fig: plt.Figure, text: str, width: int, y: float) -> None:
    """Add centered, width-limited footnote text without widening the figure."""
    fig.text(
        0.5, y, textwrap.fill(text, width=width),
        ha="center", va="bottom", fontsize=7.2, color="0.25",
    )


def metric_note(m: dict) -> str:
    def f(key: str) -> str:
        v = m.get(key, np.nan)
        return "n/a" if not np.isfinite(v) else f"{v:.2f}"

    return (f"ARI(used)={f('ari_used')}  eff={f('track_eff')}\n"
            f"purity={f('purity')}  fake={f('fake_rate')}")


def make_event_figure(
    event: int,
    x: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
    true: np.ndarray,
    detector: np.ndarray,
    lim: float,
    out: Path,
    dpi: int,
    pred_props: dict[int, tuple[float, int]] | None = None,
    true_props: dict[int, tuple[float, int]] | None = None,
    strip_pred: dict | None = None,
    strip_true: dict | None = None,
) -> dict:
    m = evaluate_event(true.astype(int), pred.astype(int))
    k_pred = len(set(int(v) for v in pred if v > 0))
    k_true = len(set(int(v) for v in true if v > 0))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8))
    draw_panel(
        axes[0], x, y, true, detector,
        f"True tracks — event {event}  (K={k_true})",
        lim, "",
        true_props, strip_true,
    )
    draw_panel(
        axes[1], x, y, pred, detector,
        f"Predicted groups — event {event}  (K={k_pred}, true K={k_true})",
        lim, metric_note(m) + "\np/q = track head", pred_props, strip_pred,
    )
    fig.suptitle(
        f"Event {event}: predicted vs true track assignment",
        fontsize=13, y=0.995,
    )
    add_footnote(
        fig,
        "Grey circles = BST/BMT layers.  o = BST, ◇ = BMT φ (closest point "
        "to z strip), □ = BMT z; dotted line links φ to z.  Predicted IDs "
        "matched to true.  p/q = GeV/c, ±1.",
        width=105, y=0.012,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return m


def make_contact_sheet(
    events: list[int],
    data: dict[int, dict],
    which: str,
    lim: float,
    out: Path,
    dpi: int,
) -> None:
    ncols = 4
    nrows = int(np.ceil(len(events) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, event in zip(axes, events):
        d = data[event]
        if which == "pred":
            labels = d["pred"]
            props = d["pred_props"]
            title = (f"event {event}  |  {d['k_true']} true → "
                     f"{d['k_pred']} predicted")
        else:
            labels = d["true"]
            props = d["true_props"]
            title = f"event {event}  |  {d['k_true']} true tracks"
        strip = d["strip_pred"] if which == "pred" else d["strip_true"]
        draw_panel(
            ax, d["x"], d["y"], labels, d["detector"], title, lim,
            d["metric_note"] if which == "pred" else "", props, strip,
        )
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=7)

    for ax in axes[len(events):]:
        ax.axis("off")

    title = ("Predicted XY track groups" if which == "pred"
             else "True XY track groups")
    fig.suptitle(
        f"{title} — held-out test events    "
        "(grey rings = detector layers; grey markers = noise / unassigned; "
        "diamonds = BMT φ, squares = BMT z, circles = BST)",
        fontsize=13,
    )
    add_footnote(
        fig,
        "Grey circles = BST/BMT layers.  p/q = GeV/c / q.  ◇ = BMT φ closest "
        "point, □ = BMT z, ○ = BST midpoint; dotted line links φ to z.  "
        "Predicted IDs matched to true.",
        width=170, y=0.006,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cvt_clusters.npz")
    ap.add_argument("--assignments", default="data/cvt_track_assignments.npz")
    ap.add_argument("--out-dir", default="reports/plots")
    ap.add_argument("--events", default="",
                    help="comma-separated event indices (default: curated set)")
    ap.add_argument("--lim", type=float, default=23.0,
                    help="half-width of the XY view in cm")
    ap.add_argument("--align-truth", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="match predicted display ids to true track ids")
    ap.add_argument("--dpi", type=int, default=170)
    args = ap.parse_args()

    events = ([int(v) for v in args.events.split(",") if v.strip()]
              if args.events else DEFAULT_EVENTS)

    raw = np.load(args.npz)
    assign = np.load(args.assignments)
    offsets = raw["offsets"]
    features = raw["features"]
    detector = raw["detector"]
    layer = raw["layer"]
    track_offsets = raw["track_offsets"]
    track_id = raw["track_id"]
    track_p = raw["track_p"]
    track_q = raw["track_q"]
    has_pred_pq = "track_p" in assign.files and "track_charge" in assign.files

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data: dict[int, dict] = {}
    for event in events:
        if event < 0 or event + 1 >= len(offsets):
            raise SystemExit(f"event {event} is outside the file")
        lo, hi = int(offsets[event]), int(offsets[event + 1])
        if hi <= lo:
            raise SystemExit(f"event {event} has no clusters")
        f = features[lo:hi]
        pred = assign["track_label"][lo:hi]
        true = assign["true_label"][lo:hi]
        if args.align_truth:
            pred = align_labels_to_true(true, pred)
        x, y = midpoint_xy(f)
        strip_pred = strip_geometry(f, detector[lo:hi], layer[lo:hi], pred)
        strip_true = strip_geometry(f, detector[lo:hi], layer[lo:hi], true)

        pred_p = assign["track_p"][lo:hi] if has_pred_pq else None
        pred_q = assign["track_charge"][lo:hi] if has_pred_pq else None
        pred_props = track_properties(pred, pred_p, pred_q)

        # True trkID -> p/q from the CVT::Tracks bank for this event.
        tlo, thi = int(track_offsets[event]), int(track_offsets[event + 1])
        cv = {int(track_id[j]): (float(track_p[j]), int(track_q[j]))
              for j in range(tlo, thi)}
        true_p = np.full(len(x), np.nan, dtype=np.float32)
        true_q = np.zeros(len(x), dtype=np.int8)
        for i, lab in enumerate(true):
            if lab > 0 and int(lab) in cv:
                true_p[i], true_q[i] = cv[int(lab)]
        true_props = track_properties(true, true_p, true_q)

        m = evaluate_event(true.astype(int), pred.astype(int))
        data[event] = dict(
            x=x, y=y, pred=pred, true=true, detector=detector[lo:hi],
            strip_pred=strip_pred, strip_true=strip_true,
            pred_props=pred_props, true_props=true_props,
            k_pred=len(set(int(v) for v in pred if v > 0)),
            k_true=len(set(int(v) for v in true if v > 0)),
            metric_note=metric_note(m),
        )
        make_event_figure(
            event, x, y, pred, true, detector[lo:hi], args.lim,
            out_dir / f"event_{event:04d}_xy.png", args.dpi,
            pred_props, true_props, strip_pred, strip_true,
        )
        print(f"event {event:4d}: {len(x):3d} clusters, "
              f"{data[event]['k_true']} true, {data[event]['k_pred']} predicted, "
              f"ARI={m['ari_used']:.3f}")

    make_contact_sheet(events, data, "pred", args.lim,
                       out_dir / "contact_pred_xy.png", args.dpi)
    make_contact_sheet(events, data, "true", args.lim,
                       out_dir / "contact_true_xy.png", args.dpi)
    print(f"wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
