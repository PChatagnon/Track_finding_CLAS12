#!/usr/bin/env python3
"""Summary diagnostic plots for the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import evaluate_event


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cvt_clusters.npz")
    ap.add_argument("--assignments", default="data/cvt_track_assignments.npz")
    ap.add_argument("--split", default="data/split.npz")
    ap.add_argument("--metrics", default="reports/test_metrics.json")
    ap.add_argument("--out", default="reports/plots/diagnostics_test.png")
    ap.add_argument("--dpi", type=int, default=170)
    args = ap.parse_args()

    raw = np.load(args.npz)
    assign = np.load(args.assignments)
    offsets = raw["offsets"]
    test_ids = np.load(args.split)["test"]

    rows = []
    for event in test_ids:
        lo, hi = int(offsets[event]), int(offsets[event + 1])
        m = evaluate_event(
            assign["true_label"][lo:hi].astype(int),
            assign["track_label"][lo:hi].astype(int),
        )
        m["event"] = int(event)
        rows.append(m)

    def vals(key: str) -> np.ndarray:
        v = np.array([r[key] for r in rows], dtype=float)
        return v[np.isfinite(v)]

    acc = vals("acc_matched")
    eff = vals("track_eff")
    n_true = vals("n_true_tracks")
    n_pred = vals("n_pred_tracks")
    diff = n_pred - n_true
    purity = vals("purity")
    fake = vals("fake_rate")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))

    ax = axes[0, 0]
    ax.hist(acc, bins=np.linspace(0, 1, 41), color="#1f77b4", alpha=0.85,
            edgecolor="white")
    ax.axvline(acc.mean(), color="black", ls="--", lw=1.4,
               label=f"mean = {acc.mean():.3f}")
    ax.set_xlabel("Hungarian-matched cluster accuracy per event")
    ax.set_ylabel("events")
    ax.set_title("How many clusters are assigned to the correct track")
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    ax.hist(eff, bins=np.linspace(0, 1, 41), color="#2ca02c", alpha=0.85,
            edgecolor="white")
    ax.axvline(eff.mean(), color="black", ls="--", lw=1.4,
               label=f"mean = {eff.mean():.3f}")
    ax.set_xlabel("track efficiency (best predicted group)")
    ax.set_ylabel("true tracks")
    ax.set_title("Fraction of each true track recovered")
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    bins = np.arange(-4.5, 9.5, 1.0)
    ax.hist(diff, bins=bins, color="#ff7f0e", alpha=0.85, edgecolor="white")
    ax.axvline(0, color="black", lw=1.0)
    ax.axvline(diff.mean(), color="black", ls="--", lw=1.4,
               label=f"mean = {diff.mean():+.2f}")
    ax.set_xlabel("predicted tracks − true tracks")
    ax.set_ylabel("events")
    ax.set_title("Track-count bias (positive = over-production)")
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    rng = np.random.default_rng(7)
    jitter = 0.12 * rng.standard_normal(len(n_true))
    ax.scatter(n_true + jitter, n_pred + jitter, s=16, alpha=0.30,
               color="#9467bd", edgecolors="none")
    lim = max(2.0, float(max(n_true.max(), n_pred.max())) + 0.5)
    ax.plot([0, lim], [0, lim], "k--", lw=1.0, label="pred = true")
    # Mean predicted count for each true multiplicity.
    xs, ys = [], []
    for k in np.unique(n_true):
        m = n_true == k
        if m.sum() >= 5:
            xs.append(k)
            ys.append(n_pred[m].mean())
    ax.plot(xs, ys, "o-", color="#d62728", lw=1.5, ms=4,
            label="mean predicted")
    ax.set_xlim(-0.3, lim)
    ax.set_ylim(-0.3, lim)
    ax.set_xlabel("true tracks / event")
    ax.set_ylabel("predicted tracks / event")
    ax.set_title("Multiplicity: prediction vs truth")
    ax.legend()
    ax.grid(alpha=0.2)

    # Put the global test numbers in the figure.
    summary = ""
    if Path(args.metrics).exists():
        met = json.load(open(args.metrics))["metrics"]
        summary = (f"overall: acc={met['acc_matched']:.3f}  "
                   f"ARI(used)={met['ari_used']:.3f}  "
                   f"eff={met['track_eff']:.3f}  "
                   f"purity={met['purity']:.3f}  "
                   f"fake={met['fake_rate']:.3f}  "
                   f"noise rejection={met['noise_rejection']:.3f}")
    fig.suptitle("Held-out test split — per-event diagnostics\n" + summary,
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"mean accuracy {acc.mean():.4f}")
    print(f"mean track efficiency {eff.mean():.4f}")
    print(f"mean track-count diff {diff.mean():+.4f}")
    print(f"mean purity {purity.mean():.4f}, mean fake rate {fake.mean():.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
