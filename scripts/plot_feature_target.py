#!/usr/bin/env python3
"""Correlation of cluster input features with "belongs to a track"."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score


def load_features(npz: str):
    d = np.load(npz)
    f = d["features"].astype(np.float64)
    used = (d["label"] > 0).astype(np.int8)
    x1, y1, z1, x2, y2, z2 = (f[:, i] for i in range(6))
    r1 = np.hypot(x1, y1)
    r2 = np.hypot(x2, y2)
    mx, my, mz = 0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (z1 + z2)
    feats = {
        "sector": d["sector"].astype(np.float64),
        "layer": d["layer"].astype(np.float64),
        "x1": x1, "y1": y1, "z1": z1,
        "x2": x2, "y2": y2, "z2": z2,
        "detector": d["detector"].astype(np.float64),
        "mid_x": mx, "mid_y": my, "mid_z": mz,
        "r1": r1, "r2": r2,
        "r_mid": np.hypot(mx, my),
        "phi1": np.arctan2(y1, x1),
        "phi2": np.arctan2(y2, x2),
        "phi_mid": np.arctan2(my, mx),
        "endpoint_length": np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2),
    }
    return feats, used


def binary_stats(x: np.ndarray, y: np.ndarray) -> dict:
    corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 else 0.0
    auc = float(roc_auc_score(y, x))
    ks = ks_2samp(x[y == 1], x[y == 0])
    return {
        "corr": corr,
        "auc": auc,
        "auc_strength": max(auc, 1.0 - auc),
        "ks": float(ks.statistic),
        "used_mean": float(np.mean(x[y == 1])),
        "noise_mean": float(np.mean(x[y == 0])),
        "used_median": float(np.median(x[y == 1])),
        "noise_median": float(np.median(x[y == 0])),
    }


def plot_histograms(feats, used, stats, out):
    raw = ["sector", "layer", "x1", "y1", "z1", "x2", "y2", "z2"]
    extra = ["detector", "r_mid", "mid_z", "endpoint_length"]
    names = raw + extra
    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    for ax, name in zip(axes.ravel(), names):
        x = feats[name]
        y = used
        if name == "sector":
            bins = np.arange(0.5, 19.5)
        elif name == "layer":
            bins = np.arange(0.5, 7.5)
        elif name == "detector":
            bins = np.array([-0.5, 0.5, 1.5])
        else:
            lo, hi = np.percentile(x, [0.1, 99.9])
            if hi <= lo:
                hi = lo + 1
            bins = np.linspace(lo, hi, 70)
        ax.hist(x[y == 0], bins=bins, density=True, alpha=0.55,
                color="#bdbdbd", label="noise")
        ax.hist(x[y == 1], bins=bins, density=True, alpha=0.55,
                color="#1f77b4", label="on track")
        s = stats[name]
        ax.set_title(f"{name}\nAUC={s['auc']:.3f}  r={s['corr']:+.3f}  KS={s['ks']:.3f}",
                     fontsize=10)
        ax.set_xlabel(name)
        ax.set_ylabel("density")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Cluster input features: on-track vs noise (normalised distributions)",
                 fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_correlations(feats, stats, out):
    names = list(feats)
    names = sorted(names, key=lambda n: abs(stats[n]["corr"]), reverse=True)
    corr = [stats[n]["corr"] for n in names]
    auc = [stats[n]["auc"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(15, 8), sharey=True)
    y = np.arange(len(names))
    axes[0].barh(y, corr, color=["#d62728" if v < 0 else "#1f77b4" for v in corr])
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("point-biserial correlation with 'on track'")
    axes[0].set_title("Pearson correlation")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].set_xlim(-0.45, 0.45)
    for i, v in enumerate(corr):
        axes[0].text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.3f}",
                     va="center", ha="left" if v >= 0 else "right", fontsize=8)

    axes[1].barh(y, auc, color="#2ca02c")
    axes[1].axvline(0.5, color="k", lw=0.8, ls="--")
    axes[1].set_xlabel("ROC AUC for separating on-track from noise")
    axes[1].set_title("Feature discriminative power")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].set_xlim(0.0, 1.0)
    for i, v in enumerate(auc):
        axes[1].text(min(v + 0.01, 0.98), i, f"{v:.3f}", va="center", fontsize=8)
    fig.suptitle("Which cluster inputs correlate with being used by a track?", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_occupancy(d, out):
    det = d["detector"].astype(np.int64)
    layer = d["layer"].astype(np.int64)
    sector = d["sector"].astype(np.int64)
    used = (d["label"] > 0).astype(np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    for dv, name, color in [(0, "BST", "#1f77b4"), (1, "BMT", "#ff7f0e")]:
        xs, ys, es = [], [], []
        for l in range(1, 7):
            m = (det == dv) & (layer == l)
            n = int(m.sum())
            if n:
                p = float(used[m].mean())
                xs.append(l)
                ys.append(p)
                es.append(np.sqrt(p * (1 - p) / n))
        axes[0].errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=name, color=color)
    axes[0].set_xticks(range(1, 7))
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("fraction used by a track")
    axes[0].set_title("Used fraction vs detector layer")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    xs, ys, es = [], [], []
    for s in range(1, 19):
        m = sector == s
        n = int(m.sum())
        if n:
            p = float(used[m].mean())
            xs.append(s)
            ys.append(p)
            es.append(np.sqrt(p * (1 - p) / n))
    axes[1].errorbar(xs, ys, yerr=es, marker="o", capsize=3, color="#2ca02c")
    axes[1].set_xticks(range(1, 19))
    axes[1].set_xlabel("sector")
    axes[1].set_ylabel("fraction used by a track")
    axes[1].set_title("Used fraction vs sector")
    axes[1].grid(alpha=0.25)
    fig.suptitle("Detector geometry and the on-track label", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_2d(d, out, max_points=250000):
    rng = np.random.default_rng(7)
    n = len(d["label"])
    idx = rng.choice(n, size=min(max_points, n), replace=False)
    f = d["features"][idx].astype(np.float64)
    used = d["label"][idx] > 0
    x = 0.5 * (f[:, 0] + f[:, 3])
    y = 0.5 * (f[:, 1] + f[:, 4])
    z = 0.5 * (f[:, 2] + f[:, 5])
    r = np.hypot(x, y)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for row, (u, lab) in enumerate([(False, "noise"), (True, "on track")]):
        m = used == u
        h = axes[row, 0].hist2d(x[m], y[m], bins=100, range=[[-25, 25], [-25, 25]],
                                cmap="viridis", norm=matplotlib.colors.LogNorm())
        axes[row, 0].set_title(f"x-y midpoints: {lab} ({m.sum()} sampled)")
        axes[row, 0].set_xlabel("x [cm]")
        axes[row, 0].set_ylabel("y [cm]")
        fig.colorbar(h[3], ax=axes[row, 0], label="clusters / bin")
        h = axes[row, 1].hist2d(r[m], z[m], bins=100, range=[[0, 25], [-25, 25]],
                                cmap="viridis", norm=matplotlib.colors.LogNorm())
        axes[row, 1].set_title(f"r-z midpoints: {lab}")
        axes[row, 1].set_xlabel("r [cm]")
        axes[row, 1].set_ylabel("z [cm]")
        fig.colorbar(h[3], ax=axes[row, 1], label="clusters / bin")
    fig.suptitle("Spatial distribution of on-track and noise clusters", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    npz = "data/cvt_clusters.npz"
    outdir = Path("reports/plots")
    outdir.mkdir(parents=True, exist_ok=True)
    feats, used = load_features(npz)
    stats = {name: binary_stats(x, used) for name, x in feats.items()}
    report = {
        "npz": npz,
        "n_clusters": int(len(used)),
        "used_fraction": float(used.mean()),
        "features": stats,
    }
    with open("reports/feature_target_stats.json", "w") as f:
        json.dump(report, f, indent=2)
    import csv
    with open("reports/feature_target_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "corr", "auc", "auc_strength", "ks",
                    "used_mean", "noise_mean", "used_median", "noise_median"])
        for name, s in stats.items():
            w.writerow([name, s["corr"], s["auc"], s["auc_strength"], s["ks"],
                        s["used_mean"], s["noise_mean"], s["used_median"], s["noise_median"]])

    plot_histograms(feats, used, stats, outdir / "feature_target_histograms.png")
    plot_correlations(feats, stats, outdir / "feature_target_correlations.png")
    plot_occupancy(np.load(npz), outdir / "feature_target_occupancy.png")
    plot_2d(np.load(npz), outdir / "feature_target_2d.png")
    print(json.dumps({k: stats[k] for k in
                      sorted(stats, key=lambda n: abs(stats[n]["corr"]), reverse=True)[:8]},
                     indent=2))
    print(f"wrote {outdir}/feature_target_*.png and reports/feature_target_stats.*")


if __name__ == "__main__":
    main()
