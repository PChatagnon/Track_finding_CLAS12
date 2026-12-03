#!/usr/bin/env python3
"""Tune the node/edge/clustering thresholds on the validation split."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.cluster import candidate_probability_matrix, predict_event
from src.data import ClusterEvents, collate_eval, split_event_ids
from src.metrics import aggregate_metrics, evaluate_event
from src.model import ClusterGNN


@torch.no_grad()
def cache_events(model, ds, device, min_node_threshold=0.15, batch_size=8):
    """Cache node probs and edge probs among a permissive candidate pool."""
    cache = []
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate_eval)
    ei = 0
    for batch in loader:
        g = batch["g"].to(device)
        mask = batch["mask"].to(device)
        h, node_logits = model(g, mask)
        node_prob = torch.sigmoid(node_logits).cpu().numpy()
        g_np = batch["g"].cpu().numpy()
        y_np = batch["y"].cpu().numpy()
        for k in range(len(batch["lengths"])):
            n = int(batch["lengths"][k])
            prob = node_prob[k, :n]
            pool = np.flatnonzero(prob >= min_node_threshold)
            P = candidate_probability_matrix(model, h, g, k, pool, device)
            cache.append(dict(
                g=g_np[k, :n].copy(), y=y_np[k, :n].astype(np.int64),
                prob=prob, pool=pool, P=P,
            ))
            ei += 1
    return cache


def grid_search(cache, node_thresholds, tau_edges, tau_completes, min_sizes, linkages):
    results = []
    for nt, te, tc, ms, lk in itertools.product(
        node_thresholds, tau_edges, tau_completes, min_sizes, linkages
    ):
        rows = []
        for c in cache:
            mask = c["prob"][c["pool"]] >= nt
            cand = c["pool"][mask]
            if len(cand) < 2:
                pred = np.full(len(c["g"]), -1, np.int32)
            else:
                # map candidate global indices to positions in the cached pool
                pool_pos = {int(x): i for i, x in enumerate(c["pool"])}
                idx = np.array([pool_pos[int(x)] for x in cand])
                Psub = c["P"][np.ix_(idx, idx)]
                pred = predict_event(c["g"], c["prob"], Psub, cand,
                                     tau_edge=te, tau_complete=tc, min_size=ms,
                                     linkage=lk)
            rows.append(evaluate_event(c["y"], pred))
        met = aggregate_metrics(rows)
        met["node_threshold"] = nt
        met["tau_edge"] = te
        met["tau_complete"] = tc
        met["min_size"] = ms
        met["linkage"] = lk
        results.append(met)
    return results


def score(met):
    def m(k):
        v = met.get(k, 0.0)
        return 0.0 if not np.isfinite(v) else float(v)
    return (m("ari_used") + 0.5 * m("track_eff") + 0.5 * m("track_found50")
            - 0.3 * m("fake_rate") + 0.2 * m("purity"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cvt_clusters.npz")
    ap.add_argument("--checkpoint", default="models/cvt_gnn.pt")
    ap.add_argument("--out", default="reports/best_params.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-events", type=int, default=300)
    args = ap.parse_args()

    device = torch.device(
        "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ClusterGNN(**ck["config"]).to(device)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    splits = np.load("data/split.npz")
    val_ids = splits["val"][: args.max_events]
    val_ds = ClusterEvents(args.npz, val_ids)
    print("caching validation edges...", flush=True)
    cache = cache_events(model, val_ds, device)
    print(f"cached {len(cache)} events", flush=True)

    results = grid_search(
        cache,
        node_thresholds=[0.40, 0.50, 0.60],
        tau_edges=[0.20, 0.30, 0.40, 0.50],
        tau_completes=[0.20, 0.30, 0.40],
        min_sizes=[3],
        linkages=["complete"],
    )
    results.sort(key=score, reverse=True)
    best = results[0]
    print(json.dumps({k: best[k] for k in [
        "node_threshold", "tau_edge", "tau_complete", "min_size", "linkage",
        "ari_used", "ari_all", "track_eff", "track_found50", "track_found70",
        "purity", "fake_rate", "used_recall", "noise_rejection", "acc_matched",
    ]}, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"best": best, "top10": results[:10]}, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
