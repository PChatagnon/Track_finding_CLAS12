#!/usr/bin/env python3
"""Evaluate momentum/charge predictions on the held-out test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_momentum import eval_end_to_end, eval_true_tracks
from src.data import ClusterEvents
from src.model import ClusterGNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cvt_clusters.npz")
    ap.add_argument("--checkpoint", default="models/cvt_gnn_momentum.pt")
    ap.add_argument("--params", default="reports/best_params.json")
    ap.add_argument("--out", default="reports/momentum_metrics.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-events", type=int, default=-1)
    args = ap.parse_args()

    device = torch.device(
        "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ClusterGNN(**ck["config"]).to(device)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print("missing keys:", missing, "unexpected:", unexpected)
    model.eval()

    splits = np.load("data/split.npz")
    test_ids = splits["test"]
    if args.max_events > 0:
        test_ids = test_ids[: args.max_events]
    ds = ClusterEvents(args.npz, test_ids)

    true_metrics = eval_true_tracks(model, ds, device, batch_size=16)
    clustering, pred_metrics = eval_end_to_end(
        model, ds, device, batch_size=8,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "events": int(len(ds)),
        "true_grouping": true_metrics,
        "predicted_grouping": pred_metrics,
        "clustering": clustering,
    }
    print(json.dumps(result, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
