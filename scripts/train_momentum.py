#!/usr/bin/env python3
"""Train the track-level momentum/charge head on the CVT cluster GNN."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.cluster import candidate_probability_matrix, predict_event
from src.data import ClusterEvents, collate_eval, collate_train, split_event_ids
from src.metrics import aggregate_metrics, evaluate_event
from src.model import ClusterGNN
from src.momentum import (
    groups_from_labels,
    match_groups,
    predict_groups,
    property_metrics,
)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def forward_losses(model, batch, args):
    g, mask, y = batch["g"], batch["mask"], batch["y"]
    h, node_logits = model(g, mask)
    node_target = (y > 0).float()
    node_loss = F.binary_cross_entropy_with_logits(
        node_logits[mask], node_target[mask],
        pos_weight=torch.tensor(args.node_pos_weight, device=g.device),
    )
    if batch["edge_label"].numel():
        edge_logits = model.edge_logits(
            h, g, batch["edge_b"], batch["edge_i"], batch["edge_j"]
        )
        edge_loss = F.binary_cross_entropy_with_logits(
            edge_logits, batch["edge_label"],
            pos_weight=torch.tensor(args.edge_pos_weight, device=g.device),
        )
    else:
        edge_loss = torch.zeros((), device=g.device)

    p, q_logit = model.track_predict(h, batch["track_mask"], batch["track_feat"])
    valid = batch["track_valid"]
    if valid.any():
        target_log = torch.log(batch["track_p"].clamp(0.05, 20.0))
        pred_log = torch.log(p.clamp_min(1e-4))
        p_loss = F.smooth_l1_loss(pred_log[valid], target_log[valid], beta=0.1)
        q_loss = F.binary_cross_entropy_with_logits(
            q_logit[valid], (batch["track_q"] > 0).float()[valid]
        )
    else:
        p_loss = torch.zeros((), device=g.device)
        q_loss = torch.zeros((), device=g.device)
    return node_loss, edge_loss, p_loss, q_loss, h


@torch.no_grad()
def eval_true_tracks(model, dataset, device, batch_size=16):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_eval)
    ps_t, ps_p, qs_t, qs_p = [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        h, _ = model(batch["g"], batch["mask"])
        p, q = model.track_predict(h, batch["track_mask"], batch["track_feat"])
        valid = batch["track_valid"].cpu().numpy()
        ps_t.append(batch["track_p"].cpu().numpy()[valid])
        ps_p.append(p.cpu().numpy()[valid])
        qs_t.append(batch["track_q"].cpu().numpy()[valid])
        qs_p.append(q.cpu().numpy()[valid])
    return property_metrics(
        np.concatenate(ps_t), np.concatenate(ps_p),
        np.concatenate(qs_t), np.concatenate(qs_p),
    )


@torch.no_grad()
def eval_end_to_end(model, dataset, device, batch_size=8,
                    node_threshold=0.5, tau_edge=0.5, tau_complete=0.2,
                    min_size=3):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_eval)
    ps_t, ps_p, qs_t, qs_p = [], [], [], []
    rows = []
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
                tau_edge=tau_edge, tau_complete=tau_complete,
                min_size=min_size, linkage="complete",
            )
            ev = dataset[len(rows)]
            rows.append(evaluate_event(ev.y, pred))
            groups, pids = groups_from_labels(pred)
            p_pred, q_pred = predict_groups(
                model, h, g_np[k, :n], k, groups, device
            )
            pairs = match_groups(ev.y, pred, min_overlap_frac=0.5)
            if not pairs:
                continue
            j_of = {int(pid): j for j, pid in enumerate(pids)}
            i_of = {int(tid): i for i, tid in enumerate(ev.track_tids)}
            for tid, pid, _ in pairs:
                if tid not in i_of or pid not in j_of:
                    continue
                ps_t.append(float(ev.track_p[i_of[tid]]))
                ps_p.append(float(p_pred[j_of[pid]]))
                qs_t.append(float(ev.track_q[i_of[tid]]))
                qs_p.append(float(q_pred[j_of[pid]]))
    props = property_metrics(
        np.asarray(ps_t), np.asarray(ps_p),
        np.asarray(qs_t), np.asarray(qs_p),
    )
    return aggregate_metrics(rows), props


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cvt_clusters.npz")
    ap.add_argument("--init-checkpoint", default="models/cvt_gnn.pt")
    ap.add_argument("--out", default="models/cvt_gnn_momentum.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--node-weight", type=float, default=1.0)
    ap.add_argument("--edge-weight", type=float, default=1.0)
    ap.add_argument("--p-weight", type=float, default=1.0)
    ap.add_argument("--q-weight", type=float, default=1.0)
    ap.add_argument("--node-pos-weight", type=float, default=4.0)
    ap.add_argument("--edge-pos-weight", type=float, default=1.0)
    ap.add_argument("--max-edges", type=int, default=6000)
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--val-events", type=int, default=200)
    ap.add_argument("--e2e-events", type=int, default=150)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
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
    train_ds = ClusterEvents(args.npz, train_ids)
    val_ds = ClusterEvents(args.npz, val_ids)
    n_eval = min(args.e2e_events, len(val_ds))
    val_eval = Subset(val_ds, np.arange(n_eval, dtype=np.int64))
    print(f"events train/val/test: {len(train_ids)}/{len(val_ids)}/{len(test_ids)}")

    ck = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
    model = ClusterGNN(**ck["config"]).to(device)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print("missing keys:", len(missing), "unexpected:", len(unexpected))

    if args.freeze_encoder:
        for name, param in model.named_parameters():
            param.requires_grad = bool(name.startswith("track_"))
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable parameters:", sum(p.numel() for p in params) / 1e6, "M")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
        collate_fn=lambda evs: collate_train(evs, rng, args.max_edges),
        drop_last=True,
    )

    best = -1e9
    best_epoch = -1
    bad = 0
    history = []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        sums = np.zeros(4)
        nb = 0
        for batch in loader:
            batch = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            nl, el, pl, ql, _ = forward_losses(model, batch, args)
            loss = (args.node_weight * nl + args.edge_weight * el
                    + args.p_weight * pl + args.q_weight * ql)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sums += np.array([nl.item(), el.item(), pl.item(), ql.item()])
            nb += 1
        sched.step()

        true_metrics = eval_true_tracks(
            model, val_eval, device, batch_size=args.batch_size * 2
        )
        e2e_metrics, e2e_props = eval_end_to_end(
            model, val_eval, device, batch_size=args.batch_size,
            min_size=3,
        )
        eff = e2e_metrics.get("track_eff", float("nan"))
        qacc = true_metrics["charge_acc"]
        dpm = true_metrics["p_rel_med"]
        score = (
            0.55 * (eff if np.isfinite(eff) else 0.0)
            + 0.20 * (qacc if np.isfinite(qacc) else 0.0)
            + 0.25 * max(0.0, 1.0 - dpm if np.isfinite(dpm) else 0.0)
        )
        dt = time.time() - t0
        history.append(dict(epoch=epoch, **{k: float(v) for k, v in zip(
            ["node", "edge", "p", "q"], sums / max(nb, 1))},
            true=true_metrics, e2e=e2e_props, clustering=e2e_metrics, score=score))
        print(
            f"ep {epoch:3d} | loss n/e/p/q {sums[0]/nb:.4f}/{sums[1]/nb:.4f}/"
            f"{sums[2]/nb:.4f}/{sums[3]/nb:.4f} | "
            f"true qacc {true_metrics['charge_acc']:.3f} "
            f"dP {true_metrics['p_rel_med']:.3f} | "
            f"e2e eff {eff:.3f} qacc {e2e_props['charge_acc']:.3f} "
            f"dP {e2e_props['p_rel_med']:.3f} | {dt:.1f}s",
            flush=True,
        )
        if score > best:
            best = score
            best_epoch = epoch
            bad = 0
            torch.save(
                dict(model=model.state_dict(), config=model.config, epoch=epoch,
                     metrics={**true_metrics, **e2e_props, **e2e_metrics},
                     args=vars(args)),
                out,
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch} (best {best_epoch})")
                break

    with open(out.with_suffix(".history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"best epoch {best_epoch}, checkpoint {out}")


if __name__ == "__main__":
    main()
