#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data import ClusterEvents
from src.metrics import aggregate_metrics
from src.model import ClusterGNN
from scripts.train import evaluate_tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cvt_clusters.npz")
    ap.add_argument("--checkpoint", default="models/cvt_gnn.pt")
    ap.add_argument("--params", default="reports/best_params.json")
    ap.add_argument("--out", default="reports/test_metrics.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device(
        "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ClusterGNN(**ck["config"]).to(device)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    p = json.load(open(args.params))["best"]
    splits = np.load("data/split.npz")
    test_ds = ClusterEvents(args.npz, splits["test"])
    metrics, rows = evaluate_tracks(
        model, test_ds, np.arange(len(test_ds)), device,
        node_threshold=p["node_threshold"],
        tau_edge=p["tau_edge"],
        tau_complete=p["tau_complete"],
        min_size=p["min_size"],
        linkage=p.get("linkage", "complete"),
    )
    print(json.dumps(metrics, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"params": p, "metrics": metrics}, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
