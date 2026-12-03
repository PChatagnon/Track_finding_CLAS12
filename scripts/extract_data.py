#!/usr/bin/env python3
"""Extract CVT cluster -> track associations from a CLAS12 HIPO file.

The only per-cluster quantities used as *inputs* by the network are:
    detector, sector, layer, x1, y1, z1, x2, y2, z2
`trkID` is read only to build the supervised labels.  `CVT::Tracks::ID`
is used only to cross-check the label bookkeeping.

Output: data/cvt_clusters.npz (concatenated over events, CSR-style offsets).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    import hipopy
    from hipopy import hipopybind
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "hipopy is required. Install with: pip install hipopy"
    ) from exc

CLUSTER_BANKS = ("BMT::Clusters", "BST::Clusters")
DETECTOR_ID = {"BST": 0, "BMT": 1}
FEATURES = ("x1", "y1", "z1", "x2", "y2", "z2")

_GETTER = {
    "F": hipopybind.getFloats,
    "S": hipopybind.getShorts,
    "I": hipopybind.getInts,
    "B": hipopybind.getBytes,
    "L": hipopybind.getLongs,
    "D": hipopybind.getDoubles,
}


def schema_map(hipofile, bank: str) -> dict[str, str]:
    schema = json.loads(hipofile.dictionary.getSchema(bank).getSchemaStringJson())
    return {e["name"]: e["type"] for e in schema["entries"]}


def read_column(hipofile, bank: str, column: str, types: dict[str, str]) -> np.ndarray:
    raw = hipofile.banklist[bank]
    hipofile.event.getStructure(raw)
    return np.asarray(_GETTER[types[column]](raw, column))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hipo", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=Path("data/cvt_clusters.npz"))
    ap.add_argument("--max-events", type=int, default=-1)
    args = ap.parse_args()

    hipofile = hipopy.hipofile(str(args.hipo))
    hipofile.open()
    n_events = len(hipofile)
    if args.max_events > 0:
        n_events = min(n_events, args.max_events)

    types = {b: schema_map(hipofile, b) for b in CLUSTER_BANKS + ("CVT::Tracks",)}

    feats: list[np.ndarray] = []      # (n_i, 6) float32  x1 y1 z1 x2 y2 z2
    sector: list[np.ndarray] = []      # (n_i,) int8
    layer: list[np.ndarray] = []       # (n_i,) int8
    detector: list[np.ndarray] = []    # (n_i,) int8  0=BST 1=BMT
    cluster_id: list[np.ndarray] = []  # (n_i,) int16 original bank ID
    label: list[np.ndarray] = []       # (n_i,) int16 -1 = not used by a track
    offsets = np.zeros(n_events + 1, dtype=np.int64)
    track_offsets = np.zeros(n_events + 1, dtype=np.int64)
    n_tracks = np.zeros(n_events, dtype=np.int16)
    cvt_ids: list[np.ndarray] = []
    track_q: list[np.ndarray] = []
    track_p: list[np.ndarray] = []
    track_pt: list[np.ndarray] = []
    track_chi2: list[np.ndarray] = []
    track_ndf: list[np.ndarray] = []

    for ie in range(n_events):
        hipofile.goToEvent(ie)
        event_feats, event_sector, event_layer = [], [], []
        event_det, event_cid, event_lab = [], [], []

        for bank in CLUSTER_BANKS:
            # Register bank *after* goToEvent; hipopy requires this per event.
            hipofile.event.getStructure(hipofile.banklist[bank])
            n = hipofile.getRows(bank)
            if n == 0:
                continue
            det = DETECTOR_ID[bank.split("::")[0]]
            event_feats.append(
                np.stack([read_column(hipofile, bank, c, types[bank]) for c in FEATURES], axis=1)
            )
            event_sector.append(read_column(hipofile, bank, "sector", types[bank]))
            event_layer.append(read_column(hipofile, bank, "layer", types[bank]))
            event_det.append(np.full(n, det, dtype=np.int8))
            event_cid.append(read_column(hipofile, bank, "ID", types[bank]))
            event_lab.append(read_column(hipofile, bank, "trkID", types[bank]))

        if event_feats:
            f = np.concatenate(event_feats).astype(np.float32)
            s = np.concatenate(event_sector).astype(np.int8)
            l = np.concatenate(event_layer).astype(np.int8)
            d = np.concatenate(event_det)
            cid = np.concatenate(event_cid).astype(np.int16)
            lab = np.concatenate(event_lab).astype(np.int16)
        else:
            f = np.zeros((0, 6), np.float32)
            s = np.zeros(0, np.int8)
            l = np.zeros(0, np.int8)
            d = np.zeros(0, np.int8)
            cid = np.zeros(0, np.int16)
            lab = np.zeros(0, np.int16)

        feats.append(f)
        sector.append(s)
        layer.append(l)
        detector.append(d)
        cluster_id.append(cid)
        label.append(lab)
        offsets[ie + 1] = offsets[ie] + len(f)

        hipofile.event.getStructure(hipofile.banklist["CVT::Tracks"])
        nt = hipofile.getRows("CVT::Tracks")
        if nt:
            cvt_ids.append(
                read_column(hipofile, "CVT::Tracks", "ID", types["CVT::Tracks"])
            )
            track_q.append(
                read_column(hipofile, "CVT::Tracks", "q", types["CVT::Tracks"])
            )
            track_p.append(
                read_column(hipofile, "CVT::Tracks", "p", types["CVT::Tracks"])
            )
            track_pt.append(
                read_column(hipofile, "CVT::Tracks", "pt", types["CVT::Tracks"])
            )
            track_chi2.append(
                read_column(hipofile, "CVT::Tracks", "chi2", types["CVT::Tracks"])
            )
            track_ndf.append(
                read_column(hipofile, "CVT::Tracks", "ndf", types["CVT::Tracks"])
            )
            n_tracks[ie] = nt
        else:
            cvt_ids.append(np.zeros(0, np.int16))
            track_q.append(np.zeros(0, np.int8))
            track_p.append(np.zeros(0, np.float32))
            track_pt.append(np.zeros(0, np.float32))
            track_chi2.append(np.zeros(0, np.float32))
            track_ndf.append(np.zeros(0, np.int16))
        track_offsets[ie + 1] = track_offsets[ie] + nt

        if (ie + 1) % 500 == 0:
            print(f"  read {ie + 1}/{n_events} events", flush=True)

    data = dict(
        features=np.concatenate(feats).astype(np.float32),
        sector=np.concatenate(sector),
        layer=np.concatenate(layer),
        detector=np.concatenate(detector),
        cluster_id=np.concatenate(cluster_id),
        label=np.concatenate(label),
        offsets=offsets,
        track_offsets=track_offsets,
        track_id=np.concatenate(cvt_ids).astype(np.int16),
        track_q=np.concatenate(track_q).astype(np.int8),
        track_p=np.concatenate(track_p).astype(np.float32),
        track_pt=np.concatenate(track_pt).astype(np.float32),
        track_chi2=np.concatenate(track_chi2).astype(np.float32),
        track_ndf=np.concatenate(track_ndf).astype(np.int16),
        n_tracks=n_tracks,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)

    # Cross-check that every positive label appears in CVT::Tracks and vice versa.
    bad = 0
    for ie in range(n_events):
        lo, hi = offsets[ie], offsets[ie + 1]
        labels = set(int(x) for x in label[ie] if x > 0)
        cvt = set(int(x) for x in cvt_ids[ie])
        if labels != cvt:
            bad += 1
    print(f"events={n_events} nodes={len(data['features'])}")
    print(f"events with cluster-label/CVT::Tracks mismatch: {bad}")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
