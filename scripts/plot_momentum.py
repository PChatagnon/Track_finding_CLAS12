#!/usr/bin/env python3
"""Validation plots for the momentum and charge predictions."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.cluster import candidate_probability_matrix, predict_event
from src.data import ClusterEvents, collate_eval
from src.model import ClusterGNN
from src.momentum import match_groups, predict_groups, property_metrics


def groups_from_pred(pred):
    ids = np.unique(pred[pred > 0])
    return [np.flatnonzero(pred == int(t)) for t in ids], ids


@torch.no_grad()
def collect(model, ds, device):
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0,
                        collate_fn=collate_eval)
    p_t, p_p, q_t, q_p = [], [], [], []
    event_idx = 0
    for batch in loader:
        g = batch["g"].to(device)
        mask = batch["mask"].to(device)
        h, node_logits = model(g, mask)
        node_prob = torch.sigmoid(node_logits).cpu().numpy()
        g_np = batch["g"].cpu().numpy()
        for k in range(len(batch["lengths"])):
            n = int(batch["lengths"][k])
            prob = node_prob[k, :n]
            cand = np.flatnonzero(prob >= 0.5)
            P = candidate_probability_matrix(model, h, g, k, cand, device)
            pred = predict_event(g_np[k, :n], prob, P, cand,
                                 tau_edge=0.5, tau_complete=0.2,
                                 min_size=3, linkage="complete")
            groups, pids = groups_from_pred(pred)
            pp, qq = predict_groups(model, h, g_np[k, :n], k, groups, device)
            ev = ds[event_idx]
            event_idx += 1
            pairs = match_groups(ev.y, pred, min_overlap_frac=0.5)
            if not pairs:
                continue
            j_of = {int(pid): j for j, pid in enumerate(pids)}
            i_of = {int(tid): i for i, tid in enumerate(ev.track_tids)}
            for tid, pid, _ in pairs:
                if tid in i_of and pid in j_of:
                    p_t.append(float(ev.track_p[i_of[tid]]))
                    p_p.append(float(pp[j_of[pid]]))
                    q_t.append(float(ev.track_q[i_of[tid]]))
                    q_p.append(float(qq[j_of[pid]]))
    return (np.asarray(p_t), np.asarray(p_p),
            np.asarray(q_t), np.asarray(q_p))


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load("models/cvt_gnn_momentum.pt", map_location=device, weights_only=False)
    model = ClusterGNN(**ck["config"]).to(device)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    splits = np.load("data/split.npz")
    ds = ClusterEvents("data/cvt_clusters.npz", splits["test"])
    p_t, p_p, q_t, q_p = collect(model, ds, device)
    met = property_metrics(p_t, p_p, q_t, q_p)
    print(json.dumps(met, indent=2))
    with open("reports/momentum_plot_stats.json", "w") as f:
        json.dump(met, f, indent=2)

    ok = (p_t > 0) & np.isfinite(p_p)
    p_t, p_p = p_t[ok], p_p[ok]
    q_t, q_p = q_t[ok], q_p[ok]
    rel = (p_p - p_t) / p_t
    absrel = np.abs(rel)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    ax = axes[0, 0]
    hb = ax.hexbin(p_t, p_p, gridsize=55, bins="log", cmap="viridis",
                   extent=(0, 2.4, 0, 2.4), mincnt=1)
    lim = [0, 2.4]
    ax.plot(lim, lim, "r--", lw=1, label="p_pred = p_true")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("true p [GeV/c]")
    ax.set_ylabel("predicted p [GeV/c]")
    ax.set_title(f"Momentum: median |dp|/p = {met['p_rel_med']:.3f}, "
                 f"68th = {met['p_res68']:.3f}")
    fig.colorbar(hb, ax=ax, label="matched tracks / bin")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    ax.hist(rel, bins=np.linspace(-1.0, 1.0, 80), color="#1f77b4", alpha=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("(p_pred - p_true) / p_true")
    ax.set_ylabel("matched tracks / bin")
    ax.set_title(f"Momentum bias (median = {met['p_bias_med']:+.3f}), "
                 f"within 20% = {met['p_frac_within_20']:.2f}")
    ax.grid(alpha=0.25)
    ax.set_xlim(-1, 1)

    ax = axes[1, 0]
    cm = np.zeros((2, 2), dtype=float)
    for t, p in zip(q_t, q_p):
        cm[0 if t < 0 else 1, 0 if p < 0 else 1] += 1
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cmn[i,j]:.3f}\n({int(cm[i,j])})", ha="center",
                    va="center", color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks([0, 1], ["q_pred = -1", "q_pred = +1"])
    ax.set_yticks([0, 1], ["q_true = -1", "q_true = +1"])
    ax.set_title(f"Charge: accuracy = {met['charge_acc']:.3f}")
    fig.colorbar(im, ax=ax, label="row-normalised fraction")

    ax = axes[1, 1]
    bins = np.linspace(0.2, 2.0, 16)
    which = np.digitize(p_t, bins) - 1
    xs, meds, q16, q84 = [], [], [], []
    for b in range(len(bins) - 1):
        m = which == b
        if m.sum() < 10:
            continue
        xs.append(0.5 * (bins[b] + bins[b + 1]))
        meds.append(np.median(absrel[m]))
        q16.append(np.percentile(absrel[m], 16))
        q84.append(np.percentile(absrel[m], 84))
    ax.errorbar(xs, meds, yerr=[np.array(meds) - q16, np.array(q84) - np.array(meds)],
                marker="o", capsize=3, color="#d62728")
    ax.set_xlabel("true p [GeV/c]")
    ax.set_ylabel("median |dp|/p")
    ax.set_title("Relative momentum resolution vs momentum")
    ax.grid(alpha=0.25)
    ax.set_ylim(0, max(0.6, 1.2 * max(meds) if meds else 0.6))
    fig.suptitle("Momentum and charge prediction on held-out tracks", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("reports/plots/momentum_charge_validation.png", dpi=160)
    plt.close(fig)
    print("wrote reports/plots/momentum_charge_validation.png")


if __name__ == "__main__":
    main()
