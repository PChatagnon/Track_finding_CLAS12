#!/usr/bin/env python3
"""Apply a trained CVT cluster GNN and write per-cluster track ids."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.cluster import candidate_probability_matrix, predict_event
from src.data import ClusterEvents, collate_eval
from src.model import ClusterGNN
from src.metrics import align_labels_to_true
from src.momentum import groups_from_labels, predict_groups


@torch.no_grad()
def predict_dataset(
    model: ClusterGNN,
    dataset: ClusterEvents,
    device: torch.device,
    batch_size: int = 8,
    node_threshold: float = 0.5,
    tau_edge: float = 0.5,
    tau_complete: float = 0.4,
    min_size: int = 3,
    linkage: str = "complete",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    model.eval()
    labels = np.full(len(dataset.g), -1, dtype=np.int32)
    cluster_p = np.full(len(dataset.g), np.nan, dtype=np.float32)
    cluster_q = np.full(len(dataset.g), np.nan, dtype=np.float32)
    n_pred = np.zeros(len(dataset.event_ids), dtype=np.int16)
    track_records: list[dict] = []

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=collate_eval,
    )
    offset = 0
    event_pos = 0
    for batch in loader:
        g = batch["g"].to(device)
        mask = batch["mask"].to(device)
        h, node_logits = model(g, mask)
        node_prob = torch.sigmoid(node_logits).cpu().numpy()
        g_np = batch["g"].cpu().numpy()
        for k in range(len(batch["lengths"])):
            n = int(batch["lengths"][k])
            prob = node_prob[k, :n]
            cand = np.flatnonzero(prob >= node_threshold)
            P = candidate_probability_matrix(model, h, g, k, cand, device)
            pred = predict_event(
                g_np[k, :n], prob, P, cand,
                tau_edge=tau_edge, tau_complete=tau_complete, min_size=min_size,
                linkage=linkage,
            )
            labels[offset : offset + n] = pred
            groups, pids = groups_from_labels(pred)
            p_pred, q_pred = predict_groups(
                model, h, g_np[k, :n], k, groups, device
            )
            for j, pid in enumerate(pids):
                members = np.flatnonzero(pred == pid)
                cluster_p[offset + members] = p_pred[j]
                cluster_q[offset + members] = 1.0 if q_pred[j] >= 0.0 else -1.0
                track_records.append(dict(
                    event=int(dataset.event_ids[event_pos]),
                    track_label=int(pid),
                    p=float(p_pred[j]),
                    charge=1 if q_pred[j] >= 0.0 else -1,
                    n_clusters=int(len(members)),
                ))
            offset += n
            event_pos += 1
    # Count predicted tracks per event (no model calls).

    for j, ie in enumerate(dataset.event_ids):
        lo, hi = dataset.offsets[int(ie)], dataset.offsets[int(ie) + 1]
        n_pred[j] = len(np.unique(labels[lo:hi][labels[lo:hi] > 0]))
    return labels, n_pred, cluster_p, cluster_q, track_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help=".npz from extract_data.py or .hipo file")
    ap.add_argument("--checkpoint", default="models/cvt_gnn_momentum.pt")
    ap.add_argument("--out", default="data/cvt_track_assignments.npz")
    ap.add_argument("--csv", default="", help="optional CSV output path")
    ap.add_argument("--node-threshold", type=float, default=0.5)
    ap.add_argument("--tau-edge", type=float, default=0.5)
    ap.add_argument("--tau-complete", type=float, default=0.2)
    ap.add_argument("--min-size", type=int, default=3)
    ap.add_argument("--linkage", default="complete", choices=["complete", "average", "single"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--align-truth", action="store_true",
                    help="evaluation only: rename predicted tracks to matched true ids")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    npz = args.input
    if args.input.suffix == ".hipo":
        npz = Path("data/cvt_clusters.npz")
        print(f"extracting {args.input} -> {npz}")
        subprocess.run(
            [sys.executable, "scripts/extract_data.py", str(args.input), "-o", str(npz)],
            check=True,
        )

    device = torch.device(
        "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    print("device:", device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ClusterGNN(**ck["config"]).to(device)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    ds = ClusterEvents(npz)
    labels, n_pred, cluster_p, cluster_q, track_records = predict_dataset(
        model, ds, device,
        batch_size=args.batch_size,
        node_threshold=args.node_threshold,
        tau_edge=args.tau_edge,
        tau_complete=args.tau_complete,
        min_size=args.min_size,
        linkage=args.linkage,
    )

    raw = np.load(npz)
    offsets = raw["offsets"]
    event = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    cluster_id = raw["cluster_id"]
    detector = raw["detector"]  # 0=BST, 1=BMT
    sector = raw["sector"]
    layer = raw["layer"]

    if args.align_truth:
        # Evaluation-only: rename groups by maximum overlap with true trkIDs.
        true_all = raw["label"]
        for ie in ds.event_ids:
            ie = int(ie)
            lo, hi = int(offsets[ie]), int(offsets[ie + 1])
            old = labels[lo:hi]
            new = align_labels_to_true(true_all[lo:hi], old)
            mapping = {int(o): int(n) for o, n in zip(old, new) if o > 0}
            for rec in track_records:
                if rec["event"] == ie:
                    rec["track_label"] = mapping.get(
                        int(rec["track_label"]), int(rec["track_label"])
                    )
            labels[lo:hi] = new

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        track_label=labels,
        event=event,
        row=np.arange(len(labels), dtype=np.int64),
        detector=detector,
        cluster_id=cluster_id,
        sector=sector,
        layer=layer,
        n_pred_tracks=n_pred,
        true_label=raw["label"],
        track_p=cluster_p,
        track_charge=cluster_q,
    )
    print(f"wrote {out}: {len(labels)} clusters, "
          f"{(labels > 0).sum()} assigned, {len(n_pred)} events")

    tracks_out = out.with_name(out.stem + "_tracks.npz")
    if track_records:
        tr = track_records
        np.savez_compressed(
            tracks_out,
            event=np.array([x["event"] for x in tr], np.int64),
            track_label=np.array([x["track_label"] for x in tr], np.int32),
            p=np.array([x["p"] for x in tr], np.float32),
            charge=np.array([x["charge"] for x in tr], np.int8),
            n_clusters=np.array([x["n_clusters"] for x in tr], np.int32),
        )
    print(f"wrote {tracks_out}: {len(track_records)} tracks")

    if args.csv:
        import csv

        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["event", "row", "detector", "cluster_id", "sector", "layer",
                        "track_id", "momentum", "charge"])
            for r in range(len(labels)):
                w.writerow([
                    int(event[r]), int(r), "BST" if detector[r] == 0 else "BMT",
                    int(cluster_id[r]), int(sector[r]), int(layer[r]), int(labels[r]),
                    "" if not np.isfinite(cluster_p[r]) else f"{cluster_p[r]:.6f}",
                    "" if not np.isfinite(cluster_q[r]) else int(cluster_q[r]),
                ])
        print(f"wrote {csv_path}")
        if track_records:
            track_csv = csv_path.with_name(csv_path.stem + "_tracks.csv")
            with open(track_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["event", "track_label", "momentum", "charge", "n_clusters"])
                for x in track_records:
                    w.writerow([x["event"], x["track_label"], f"{x['p']:.6f}",
                                x["charge"], x["n_clusters"]])
            print(f"wrote {track_csv}")


if __name__ == "__main__":
    main()
