"""Draw the CVT cluster-to-track GNN architecture.

The figure has two panels:

* left:  the end-to-end pipeline, from the input event to track IDs and the
         per-track momentum/charge prediction;
* right: the internal structure of one graph-attention block.

Run with::

    .venv/bin/python -m scripts.plot_model
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "plots" / "model_architecture.png"

# Palette
C_INPUT = "#dbeafe"
E_INPUT = "#1d4ed8"
C_FEAT = "#dcfce7"
E_FEAT = "#15803d"
C_BACK = "#ede9fe"
E_BACK = "#6d28d9"
C_HEAD = "#ffedd5"
E_HEAD = "#c2410c"
C_POST = "#f1f5f9"
E_POST = "#475569"
C_OUT = "#fef9c3"
E_OUT = "#a16207"


def rbox(ax, x, y, w, h, text, fc, ec, *, dashed=False,
         fontsize=9.0, weight="normal", lw=1.5, zorder=2):
    """Rounded box with centred, wrapped text."""
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        linestyle=(0, (4, 2.5)) if dashed else "-",
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight=weight, linespacing=1.28, zorder=zorder + 1,
    )
    return patch


def arrow(ax, p0, p1, *, color="black", lw=1.35, dashed=False,
          rad=0.0, zorder=1.5):
    ax.add_patch(FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=lw,
        color=color,
        linestyle=(0, (4, 2.5)) if dashed else "-",
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2, shrinkB=2,
        zorder=zorder,
    ))


def poly_arrow(ax, pts, *, color="black", lw=1.35, dashed=False, zorder=1.4):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ls = (0, (4, 2.5)) if dashed else "-"
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=zorder)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, dashed=dashed, zorder=zorder)


def main() -> None:
    fig = plt.figure(figsize=(19.0, 10.6), facecolor="white")
    ax = fig.add_axes([0.015, 0.035, 0.665, 0.90])
    bx = fig.add_axes([0.705, 0.075, 0.28, 0.84])

    # ------------------------------------------------------------------ left
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(1, 98.5, "CVT cluster-to-track GNN", fontsize=19,
            fontweight="bold", va="top")
    ax.text(1, 94.7,
            "Pairwise same-track learning with a full-event attention graph",
            fontsize=10.7, color="0.30", va="top")
    ax.text(1, 91.6,
            "1.15 M parameters  ·  d$_{model}$=128  ·  4 heads  ·  4 blocks  ·  "
            "full attention over all clusters (not kNN)",
            fontsize=8.8, color="0.45", va="top")

    # Input
    rbox(ax, 2, 82.5, 62, 7.0,
         "Input event: N clusters (BMT + BST)\n"
         "x1,y1,z1, x2,y2,z2, sector, layer, detector\n"
         "padded batch + attention mask; number of tracks unknown",
         C_INPUT, E_INPUT, fontsize=8.6)

    # Feature builders
    rbox(ax, 2, 70.0, 28, 9.0,
         "Node features (63)\ngeometry, radius, angles,\n"
         "sector/layer/detector encodings",
         C_FEAT, E_FEAT, dashed=True, fontsize=8.3)
    rbox(ax, 36, 70.0, 28, 9.0,
         "Pair-bias features (15)\n|Δx|, |Δy|, |Δz|, distance,\n"
         "Δφ, Δlayer, sector, impact parameter",
         C_FEAT, E_FEAT, dashed=True, fontsize=8.1)
    rbox(ax, 70, 70.0, 28, 9.0,
         "Pair-edge features (45)\ncoordinate differences, detector pair,\n"
         "direction, impact parameter, z=0 crossing",
         C_FEAT, E_FEAT, dashed=True, fontsize=8.1)

    for x in (16, 50, 84):
        arrow(ax, (x, 82.5), (x, 79.2), color=E_INPUT)

    # Backbone
    rbox(ax, 2, 51.5, 28, 10.5,
         "Node encoder MLP\n63 → 128 → 128 + LayerNorm",
         C_BACK, E_BACK, fontsize=8.7)
    rbox(ax, 36, 51.5, 28, 10.5,
         "Pair-bias MLP\n15 → 64 → 4",
         C_BACK, E_BACK, fontsize=8.7)

    arrow(ax, (16, 70.0), (16, 62.2), color=E_FEAT)
    arrow(ax, (50, 70.0), (50, 62.2), color=E_FEAT)

    # Node encoder to attention: route above the bias MLP
    poly_arrow(ax, [(16, 62.0), (16, 65.3), (84, 65.3), (84, 69.4)],
               color=E_BACK)
    # Bias MLP to attention
    arrow(ax, (64, 56.75), (70, 56.75), color=E_BACK)

    rbox(ax, 70, 42.5, 28, 26.5,
         "4 × Graph Attention Block\n\n"
         "Pre-LN multi-head self-attention\n"
         "4 heads, d_k = 32\n"
         "learned pair bias b$_{ij}$\n"
         "masked full N × N softmax\n\n"
         "Residual + FFN 128 → 512 → 128\n"
         "Residual; repeat 4×\n\n"
         "h$^{(0)}$: N × 128  →  h$^{(4)}$: N × 128",
         C_BACK, E_BACK, fontsize=8.4, lw=2.0)

    # Pair-edge features bypass the backbone and feed the edge head directly
    poly_arrow(ax, [(98, 74.5), (100.0, 74.5), (100.0, 34.0), (98.0, 34.0)],
               color=E_FEAT, dashed=True)

    # Heads
    rbox(ax, 2, 30.0, 28, 9.0,
         "Node head\n128 → 64 → 1\nused / noise logit",
         C_HEAD, E_HEAD, fontsize=8.6)
    rbox(ax, 66, 27.5, 32, 12.0,
         "Edge head (pairwise)\n"
         "[h$_i$, h$_j$, h$_i$⊙h$_j$, |h$_i$−h$_j$|, 45]\n"
         "557 → 512 → 128 → 1\nsame-track logit",
         C_HEAD, E_HEAD, fontsize=8.2)

    # Attention -> node head (route left below the attention block)
    poly_arrow(ax, [(84, 42.5), (84, 41.0), (16, 41.0), (16, 39.2)],
               color=E_BACK)
    # Attention -> edge head
    arrow(ax, (84, 42.5), (84, 39.7), color=E_BACK)

    # Post-processing
    rbox(ax, 36, 12.5, 28, 11.5,
         "Graph clustering\n"
         "node threshold · merge edges by p\n"
         "complete-linkage check\n"
         "one hit / (detector, layer)\n"
         "min size + BST requirement",
         C_POST, E_POST, dashed=True, fontsize=7.9)

    # Node logits -> clustering
    poly_arrow(ax, [(16, 30.0), (16, 27.8), (50, 27.8), (50, 24.2)],
               color=E_HEAD)
    # Edge logits -> clustering
    poly_arrow(ax, [(82, 27.5), (82, 26.0), (65.4, 26.0), (65.4, 21.0),
                    (64.0, 21.0)], color=E_HEAD)

    rbox(ax, 36, 2.0, 28, 8.0,
         "Track shape features (54)\n"
         "radius, z, φ, bend, circle fit,\n"
         "z–r slope, layer counts",
         C_FEAT, E_FEAT, dashed=True, fontsize=7.8)
    poly_arrow(ax, [(50, 12.5), (50, 10.2)], color=E_POST, dashed=True)

    rbox(ax, 66, 12.0, 32, 12.0,
         "Track head (per group)\n"
         "masked mean, max, attention pooling\n"
         "3 × 128 = 384  +  54 track features\n"
         "438 → 256 → 128 → 2\n"
         "log p  ·  charge logit",
         C_HEAD, E_HEAD, fontsize=8.0)

    arrow(ax, (64, 18.25), (66, 18.25), color=E_POST)
    poly_arrow(ax, [(64, 6.0), (65.2, 6.0), (65.2, 14.0), (66, 14.0)],
               color=E_FEAT, dashed=True)

    # Output
    rbox(ax, 66, 1.8, 32, 7.4,
         "Track assignments\n"
         "cluster → track ID or −1\n"
         "per track: p (GeV/c) and charge",
         C_OUT, E_OUT, fontsize=8.0, lw=1.8)
    arrow(ax, (82, 12.0), (82, 9.4), color=E_HEAD)

    # Learned / deterministic legend
    ax.text(1, 0.3,
            "Solid boxes = learned modules  ·  dashed boxes = deterministic "
            "features / post-processing",
            fontsize=8.0, color="0.35", va="bottom")

    # ------------------------------------------------------------- right panel
    bx.set_xlim(0, 100)
    bx.set_ylim(0, 100)
    bx.axis("off")
    bx.set_facecolor("#fbfbfd")
    bx.add_patch(FancyBboxPatch((0.5, 0.5), 99, 99,
                                boxstyle="round,pad=0.5,rounding_size=2",
                                facecolor="#fbfbfd", edgecolor="0.80",
                                linewidth=1.0))
    bx.text(50, 97.5, "Graph-attention block", fontsize=13.5,
            fontweight="bold", ha="center", va="top")
    bx.text(50, 93.6, "one of 4 identical blocks", fontsize=8.8,
            color="0.38", ha="center", va="top")

    y0, h, gap = 85.5, 4.8, 1.30
    steps = [
        ("h (N × 128) + attention mask", C_INPUT, E_INPUT, False),
        ("LayerNorm", C_BACK, E_BACK, False),
        ("Linear 128 → 384   (Q, K, V)", C_BACK, E_BACK, False),
        ("split into 4 heads, d$_k$ = 32", C_BACK, E_BACK, False),
        ("QK$^T$ / √32  +  learned pair bias b$_{ij}$", C_BACK, E_BACK, False),
        ("mask padded keys  (−∞)", C_POST, E_POST, True),
        ("softmax over keys", C_BACK, E_BACK, False),
        ("weighted sum with V", C_BACK, E_BACK, False),
        ("Linear 128 → 128", C_BACK, E_BACK, False),
        ("h ← h + dropout(out)   [residual]", C_HEAD, E_HEAD, False),
        ("LayerNorm", C_BACK, E_BACK, False),
        ("FFN 128 → 512 → GELU → 128", C_BACK, E_BACK, False),
        ("h ← h + dropout(FFN)   [residual]\n"
         "output h (N × 128) for the next block", C_HEAD, E_HEAD, False),
    ]

    ys = []
    for k, (txt, fc, ec, dashed) in enumerate(steps):
        y = y0 - k * (h + gap)
        ys.append(y)
        rbox(bx, 5, y, 90, h, txt, fc, ec, dashed=dashed,
             fontsize=7.7 if k == len(steps) - 1 else 8.0, lw=1.2)

    for k in range(len(steps) - 1):
        arrow(bx, (50, ys[k]), (50, ys[k + 1] + h - 0.3),
              color="0.30", lw=1.0)

    bx.text(5, 2.2,
            "Pair bias: b$_{ij}$ = MLP$_{15→64→4}$(pair-bias features).\n"
            "Pre-LN: normalisation is applied before attention and FFN.",
            fontsize=7.3, color="0.35", va="bottom", linespacing=1.3)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
