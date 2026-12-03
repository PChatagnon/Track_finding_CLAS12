#!/usr/bin/env python3
"""Train the CVT cluster GNN."""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.cluster import candidate_probability_matrix, predict_event
from src.data import (
    ClusterEvents,
    Event,
    collate_eval,
    collate_train,
    split_event_ids,
)
from src.metrics import aggregate_metrics, evaluate_event
from src.model import ClusterGNN


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def batch_losses(
    model: ClusterGNN,
    batch: dict[str, torch.Tensor],
    node_pos_weight: float = 4.0,
    edge_pos_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g, mask, y = batch["g"], batch["mask"], batch["y"]
    h, node_logits = model(g, mask)
    node_target = (y > 0).float()
    node_loss = F.binary_cross_entropy_with_logits(
        node_logits[mask], node_target[mask], pos_weight=torch.tensor(node_pos_weight, device=g.device)
    )
    if batch["edge_label"].numel():
        edge_logits = model.edge_logits(
            h, g, batch["edge_b"], batch["edge_i"], batch["edge_j"]
        )
        edge_loss = F.binary_cross_entropy_with_logits(
            edge_logits,
            batch["edge_label"],
            pos_weight=torch.tensor(edge_pos_weight, device=g.device),
        )
    else:
        edge_loss = torch.zeros((), device=g.device)
    return node_loss, edge_loss, node_logits


def evaluate_loss(
    model: ClusterGNN,
    events: list[Event],
    device: torch.device,
    rng: np.random.Generator,
    batch_size: int,
    node_pos_weight: float,
    edge_pos_weight: float,
) -> tuple[float, float]:
    model.eval()
    node_losses, edge_losses = [], []
    with torch.no_grad():
        for start in range(0, len(events), batch_size):
            chunk = events[start : start + batch_size]
            batch = to_device(collate_train(chunk, rng), device)
            nl, el, _ = batch_losses(model, batch, node_pos_weight, edge_pos_weight)
            node_losses.append(float(nl))
            edge_losses.append(float(el))
    return float(np.mean(node_losses)), float(np.mean(edge_losses))


@torch.no_grad()
def evaluate_tracks(
    model: ClusterGNN,
    dataset: ClusterEvents,
    event_ids: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    node_threshold: float = 0.5,
    tau_edge: float = 0.5,
    tau_complete: float = 0.4,
    min_size: int = 3,
    linkage: str = "complete",
    max_events: int | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    model.eval()
    ids = event_ids if max_events is None else event_ids[:max_events]
    rows = []
    for start in range(0, len(ids), batch_size):
        evs = [dataset[int(i)] for i in ids[start : start + batch_size]]
        batch = to_device(collate_eval(evs), device)
        h, node_logits = model(batch["g"], batch["mask"])
        node_prob = torch.sigmoid(node_logits).cpu().numpy()
        g_np = batch["g"].cpu().numpy()
        y_np = batch["y"].cpu().numpy()
        for k, ev in enumerate(evs):
            n = len(ev.g)
            prob = node_prob[k, :n]
            cand = np.flatnonzero(prob >= node_threshold)
            P = candidate_probability_matrix(model, h, batch["g"], k, cand, device)
            pred = predict_event(
                g_np[k, :n], prob, P, cand,
                tau_edge=tau_edge, tau_complete=tau_complete, min_size=min_size,
                linkage=linkage,
            )
            rows.append(evaluate_event(y_np[k, :n].astype(np.int64), pred))
    return aggregate_metrics(rows), rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cvt_clusters.npz")
    ap.add_argument("--out", default="models/cvt_gnn.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--node-weight", type=float, default=1.0)
    ap.add_argument("--edge-weight", type=float, default=1.0)
    ap.add_argument("--node-pos-weight", type=float, default=4.0)
    ap.add_argument("--edge-pos-weight", type=float, default=1.0)
    ap.add_argument("--max-edges", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--val-events", type=int, default=200)
    ap.add_argument("--patience", type=int, default=15)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("device:", device)

    full = ClusterEvents(args.npz)
    splits = split_event_ids(len(full))
    train_ids, val_ids, test_ids = splits["train"], splits["val"], splits["test"]
    np.savez("data/split.npz", **splits)
    print(f"events train/val/test: {len(train_ids)}/{len(val_ids)}/{len(test_ids)}")

    train_ds = ClusterEvents(args.npz, train_ids)
    val_ds = ClusterEvents(args.npz, val_ids)
    test_ds = ClusterEvents(args.npz, test_ids)
    val_events = [val_ds[i] for i in range(len(val_ds))]

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=partial(collate_train, rng=rng, max_edges=args.max_edges),
        drop_last=True,
    )

    model = ClusterGNN(
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params/1e6:.2f} M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best = -1e9
    best_epoch = -1
    bad = 0
    history = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        nl_sum = el_sum = 0.0
        nb = 0
        for batch in train_loader:
            batch = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            nl, el, _ = batch_losses(
                model, batch, args.node_pos_weight, args.edge_pos_weight
            )
            loss = args.node_weight * nl + args.edge_weight * el
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            nl_sum += float(nl.detach())
            el_sum += float(el.detach())
            nb += 1
        sched.step()
        train_loss = (nl_sum / nb, el_sum / nb)

        val_rng = np.random.default_rng(1234)
        val_loss = evaluate_loss(
            model, val_events, device, val_rng, args.batch_size,
            args.node_pos_weight, args.edge_pos_weight,
        )
        # End-to-end validation on a fixed subset (cheap, informative).
        metrics, _ = evaluate_tracks(
            model, val_ds, np.arange(len(val_ds)), device, batch_size=args.batch_size,
            max_events=min(args.val_events, len(val_ds)),
        )
        def _m(name, default=0.0):
            v = metrics.get(name, default)
            return default if not np.isfinite(v) else float(v)

        score = (
            _m("ari_used")
            + 0.5 * _m("track_eff")
            + 0.5 * _m("track_found50")
            - 0.3 * _m("fake_rate")
        )
        history.append(
            dict(epoch=epoch, train_node=train_loss[0], train_edge=train_loss[1],
                 val_node=val_loss[0], val_edge=val_loss[1], **metrics)
        )
        dt = time.time() - t0
        print(
            f"ep {epoch:3d} | train n/e {train_loss[0]:.4f}/{train_loss[1]:.4f} "
            f"| val n/e {val_loss[0]:.4f}/{val_loss[1]:.4f} "
            f"| eff {metrics.get('track_eff', float('nan')):.3f} "
            f"found70 {metrics.get('track_found70', float('nan')):.3f} "
            f"purity {metrics.get('purity', float('nan')):.3f} "
            f"fake {metrics.get('fake_rate', float('nan')):.3f} "
            f"| {dt:.1f}s",
            flush=True,
        )

        if score > best:
            best = score
            best_epoch = epoch
            bad = 0
            torch.save(
                dict(model=model.state_dict(), config=model.config, epoch=epoch,
                     metrics=metrics, args=vars(args)),
                out_path,
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch} (best {best_epoch})")
                break

    with open(out_path.with_suffix(".history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"best epoch {best_epoch}, checkpoint {out_path}")


if __name__ == "__main__":
    main()
