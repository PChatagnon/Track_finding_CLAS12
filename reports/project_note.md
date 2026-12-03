# CVT cluster-to-track GNN — project note

**Date:** 2026-12-03  
**Project:** track finding in CLAS12 CVT data with a graph neural network  
**Input file:** `flatgen_trainflat_testflat_garnet_V2_50nA_tr00.hipo`

## 1. Goal

Reconstruct which `BMT::Clusters` and `BST::Clusters` belong to the same
`CVT::Tracks` track, using only the eight cluster attributes

```text
sector, layer, x1, y1, z1, x2, y2, z2
```

plus a binary BST/BMT detector flag.

The number of tracks per event is not known in advance, and the `trkID`
attributes of the cluster banks are treated as unavailable at inference time.
They are used only to build training labels and to evaluate the result.

The output is a per-cluster track assignment: a track ID, or `-1` for a cluster
that is not assigned to any track. Predicted track IDs are arbitrary within an
event; only the grouping is meaningful.

## 2. Data

The HIPO file contains 5,000 events:

| Quantity | Value |
|---|---:|
| Clusters | 810,259 |
| BMT clusters | 191,768 |
| BST clusters | 618,491 |
| True tracks | 14,614 |
| Mean tracks/event | 2.92 (max 10) |
| Mean clusters/event | ~162 (max 352) |
| Noise clusters (`trkID = -1`) | 80.85% |
| Used fraction, BMT | 39.9% |
| Used fraction, BST | 12.7% |

Track properties:

- Mean 10.62 clusters per true track (min 5, max 13).
- 96.4% of tracks have at least one BMT cluster; 100% have at least one BST
  cluster; 3.6% are BST-only.
- The cluster `trkID` labels match `CVT::Tracks::ID` exactly in every event.
- Only 23 of 14,614 tracks have two clusters in the same `(detector, layer)`,
  so "at most one hit per `(detector, layer)`" is a safe clustering constraint.

The extracted dataset is `data/cvt_clusters.npz` (about 12 MB), produced by
`scripts/extract_data.py`.

### Why a full-event graph?

A same-track BMT/BST pair can be far apart: the mean cross-detector midpoint
distance is about 11.4 cm, while same-track nearest-neighbour distances average
1.8 cm. A local kNN graph therefore cannot reliably connect BMT and BST hits.
The model uses full attention over all clusters in an event, with padding and
attention masks to handle variable event sizes.

## 3. Method

### 3.1 Problem formulation

The problem is split into two learned tasks:

1. **Node task:** is a cluster used by a track, or is it noise?
2. **Edge task:** do two clusters belong to the same track?

The tracks are then obtained by clustering the high-probability same-track
edges. This avoids having to predict a fixed number of tracks.

### 3.2 Features

All features are deterministic functions of the eight allowed attributes and
the detector flag.

| Feature set | Dimension | Content |
|---|---:|---|
| Node features | 63 | endpoints, midpoint, radii, azimuths, direction, length, detector, sector/layer encodings |
| Attention pair bias | 15 | coordinate differences, distance, transverse distance, Δφ, Δlayer, sector, impact parameter, opening angle |
| Edge features | 45 | pair geometry, detector-pair one-hot, direction dot/cross products, impact parameter, z=0 crossing |
| Track-shape features | 54 | multiplicity, layer counts, radius/z/φ statistics, bend, circle fit, z–r slope |

The track-shape features are computed from the clusters assigned to a group and
are used only by the momentum/charge head.

### 3.3 Network

The model is a full-event graph-attention network with about **1.15 M
parameters**:

- `d_model = 128`, 4 attention heads, 4 blocks.
- Node encoder: `63 → 128 → 128` + LayerNorm.
- Pair-bias MLP: `15 → 64 → 4`, added to the attention logits.
- Each attention block: pre-LN multi-head self-attention, masked softmax,
  residual, then a `128 → 512 → 128` FFN with residual.
- Node head: `128 → 64 → 1`, used/noise logit.
- Edge head: concatenates `[h_i, h_j, h_i⊙h_j, |h_i−h_j|, 45 edge features]`,
  then `557 → 512 → 128 → 1`, same-track logit.
- Track head: masked mean, masked max, and attention pooling (`3 × 128`), plus
  the 54 track-shape features, then `438 → 256 → 128 → 2` outputs for
  `log p` and the charge logit.

A rendered diagram is in `reports/plots/model_architecture.png`; it is produced
by `scripts/plot_model.py`.

### 3.4 Training

- Loss: binary cross-entropy for node used/noise and edge same-track.
- Edge sampling: all pairs between true track clusters, balanced with negative
  pairs. Additional hard negatives are built from noise clusters nearest to
  used clusters, plus random mixed/noise pairs. At most 6,000 edges per batch.
- Node BCE uses `pos_weight = 4`.
- Optimizer: AdamW, learning rate `1e-3`, weight decay `1e-4`, cosine schedule,
  gradient clipping.
- The track finder was trained for 24 epochs and stopped; the best checkpoint
  was epoch 22 (`models/cvt_gnn.pt`).
- The momentum/charge head was then trained for 20 epochs with the encoder
  frozen, best epoch 18 (`models/cvt_gnn_momentum.pt`).

### 3.5 Clustering

The clustering is a separate post-processing step:

1. Keep clusters with node probability above `node_threshold`.
2. Consider candidate pairs and keep edges with same-track probability above
   `tau_edge`.
3. Merge edges in descending probability order.
4. Require complete-linkage compatibility: the minimum cross-group edge
   probability must be at least `tau_complete`.
5. Enforce at most one hit per `(detector, layer)`.
6. Keep groups with at least `min_size` clusters and at least one BST cluster;
   everything else becomes `-1`.

The tuned parameters used for the reported results are:

```text
node_threshold = 0.5
tau_edge       = 0.5
tau_complete   = 0.2
min_size       = 3
linkage        = complete
```

These were tuned on 300 validation events and then applied unchanged to 750
held-out test events.

## 4. Results

### 4.1 Track finding on held-out test events

750 events that were not used for training or tuning:

| Metric | Value |
|---|---:|
| Hungarian-matched accuracy | **0.8722** |
| ARI, used clusters | **0.7840** |
| ARI, all clusters | **0.7811** |
| Track efficiency | **0.8628** |
| Tracks found with ≥50% of hits | **0.9370** |
| Tracks found with ≥70% of hits | **0.8612** |
| Purity (cluster-weighted) | **0.9024** |
| Fake-track rate | **0.2363** |
| Used-cluster recall | **0.9273** |
| Noise rejection | **0.9431** |
| Predicted tracks/event | **4.036** |
| True tracks/event | **2.931** |

Interpretation:

- About 86% of each true track's hits are captured on average.
- About 94% of true tracks are found with at least half of their hits.
- Noise rejection is about 94%.
- The model over-splits: it produces about 1.1 more tracks per event than the
  truth, and about 24% of predicted groups are fake or dominated by noise.

### 4.2 Momentum and charge

Evaluated on the same 750 held-out events with the momentum/charge checkpoint:

| Evaluation set | Charge accuracy | Median \|Δp\|/p | Within 20% | Median signed bias |
|---|---:|---:|---:|---:|
| Predicted groups (2,033 tracks) | **0.9346** | **0.0958** | **0.7846** | **+0.0518** |
| True grouping (2,198 tracks) | 0.9568 | 0.0947 | 0.7975 | +0.0522 |

The predicted-group result includes clustering mistakes, so the small
degradation relative to the true-grouping result is expected.

Charge performance is asymmetric:

- True charge `−1`: about 86.5% accuracy.
- True charge `+1`: about 96.9% accuracy.

The momentum estimate has a small positive bias: it tends to overestimate `p`
by about 5% at the median.

### 4.3 Full-sample output

Running the final model on all 5,000 events produced:

- 810,259 clusters processed.
- **183,530 clusters assigned** to a track.
- **19,763 reconstructed tracks**.
- **0 duplicate `(track, detector, layer)` hits**.

Post-hoc metrics on the full sample, including events used in training:

| Metric | Value |
|---|---:|
| Matched accuracy | 0.9028 |
| ARI, used clusters | 0.8294 |
| ARI, all clusters | 0.8140 |
| Track efficiency | 0.8962 |
| Tracks found with ≥50% of hits | 0.9642 |
| Tracks found with ≥70% of hits | 0.8961 |
| Purity | 0.9124 |
| Fake-track rate | 0.2099 |
| Used-cluster recall | 0.9502 |
| Noise rejection | 0.9482 |
| Predicted tracks/event | 3.953 |
| True tracks/event | 2.923 |

These full-sample numbers are **not** a clean held-out result and should not
replace the 750-event test numbers above.

## 5. Output files

`scripts/predict.py` writes:

- `data/cvt_track_assignments.npz` — per-cluster `track_label`, `event`, `row`,
  `detector`, `cluster_id`, `sector`, `layer`, `n_pred_tracks`, `true_label`,
  `track_p`, `track_charge`.
- `data/cvt_track_assignments.csv` — the same assignment in CSV form.
- `data/cvt_track_assignments_tracks.npz` — one row per reconstructed track:
  `event`, `track_label`, `p`, `charge`, `n_clusters`.
- `data/cvt_track_assignments_tracks.csv` — CSV version.

Noise/unassigned clusters have `track_label = -1` and `NaN` momentum/charge.

Predicted track IDs are arbitrary per event. For evaluation or comparison with
`CVT::Tracks::ID`, use:

```bash
.venv/bin/python -m scripts.predict ... --align-truth
```

This renames each predicted group to the true track ID with the largest cluster
overlap. It does not change the grouping.

## 6. Plots and diagnostics

All plots are in `reports/plots/`:

| File | Content |
|---|---|
| `model_architecture.png` | Full model and attention-block diagram |
| `contact_pred_xy.png` | Predicted event displays for 12 selected events |
| `contact_true_xy.png` | Same events, true tracks |
| `event_XXXX_xy.png` | Individual event display, true left / predicted right |
| `diagnostics_test.png` | Accuracy, efficiency, track-count, and multiplicity diagnostics |
| `momentum_charge_validation.png` | Momentum and charge validation |
| `feature_target_histograms.png` | Input feature distributions for track vs noise |
| `feature_target_correlations.png` | Feature/target correlation summary |
| `feature_target_occupancy.png` | Used fraction by detector, layer, and sector |
| `feature_target_2d.png` | Two-dimensional feature/target maps |

Event-display conventions:

- BST clusters: circles at the cluster midpoint.
- BMT φ strips: diamonds at the point on the strip closest to the nearest BMT
  z strip of the same predicted/true group.
- BMT z strips: squares at their own layer.
- Dotted lines link a BMT φ point to the associated z strip.
- Legends show track momentum in GeV/c and charge sign, e.g. `T1 0.90/+1`.

### Feature/target finding

The strongest single-feature indicators of "on-track" are detector type,
endpoint radius, midpoint radius, and `z`; raw `x1, x2, y1, y2` are nearly
uncorrelated with the target. This is expected because the absolute azimuth of
a track is random, while radius and detector occupancy carry real information.

## 7. Limitations

- **Fake tracks and over-splitting:** about 24% of predicted groups on held-out
  data are fake or noise-dominated, and the model predicts about one extra
  track per event on average.
- **Imperfect efficiency:** track efficiency is about 86%; merged tracks and
  split tracks both contribute.
- **Momentum resolution:** median \|Δp\|/p is about 9.6%, with only 78% of
  tracks within 20%. There is a +5% median bias and a charge asymmetry.
- **Arbitrary track IDs:** predicted IDs are not CVT track IDs. Use
  `--align-truth` for comparison, or match groups afterwards.
- **Restricted inputs:** only the eight allowed cluster attributes and the
  detector flag are used. No timing, covariance, shared-hit information, or
  track-bank information enters the model.
- **Full-sample metrics are optimistic:** they include training events.

## 8. Reproducing the result

```bash
# 1. Extract clusters and truth labels
.venv/bin/python scripts/extract_data.py \
    flatgen_trainflat_testflat_garnet_V2_50nA_tr00.hipo \
    -o data/cvt_clusters.npz

# 2. Train the track finder
.venv/bin/python -m scripts.train --epochs 30 \
    --out models/cvt_gnn.pt --val-events 200

# 3. Tune clustering parameters on validation events
.venv/bin/python -m scripts.tune --checkpoint models/cvt_gnn.pt \
    --max-events 300

# 4. Evaluate on held-out test events
.venv/bin/python -m scripts.evaluate --checkpoint models/cvt_gnn.pt

# 5. Train the momentum/charge head
.venv/bin/python -m scripts.train_momentum --epochs 20 \
    --freeze-encoder --e2e-events 150 --patience 6 --lr 1e-3 \
    --out models/cvt_gnn_momentum.pt \
    --init-checkpoint models/cvt_gnn.pt

# 6. Evaluate momentum/charge
.venv/bin/python -m scripts.evaluate_momentum

# 7. Run inference on the full file
.venv/bin/python -m scripts.predict \
    flatgen_trainflat_testflat_garnet_V2_50nA_tr00.hipo \
    --checkpoint models/cvt_gnn_momentum.pt \
    --node-threshold 0.5 --tau-edge 0.5 --tau-complete 0.2 \
    --min-size 3 --linkage complete
```

Plotting:

```bash
.venv/bin/python -m scripts.plot_model
.venv/bin/python -m scripts.plot_events
.venv/bin/python -m scripts.plot_diagnostics
.venv/bin/python -m scripts.plot_momentum
.venv/bin/python -m scripts.plot_feature_target
```

## 9. File map

| Path | Purpose |
|---|---|
| `scripts/extract_data.py` | Read HIPO banks, build `data/cvt_clusters.npz` |
| `src/features.py` | Node, pair-bias, and edge feature builders |
| `src/track_features.py` | 54 track-shape features |
| `src/data.py` | Dataset, event batching, edge sampling, collation |
| `src/model.py` | `ClusterGNN` and attention block |
| `src/cluster.py` | Edge-graph clustering and track construction |
| `src/metrics.py` | Permutation-invariant assignment metrics |
| `scripts/train.py` | Track-finder training |
| `scripts/tune.py` | Clustering-parameter search |
| `scripts/evaluate.py` | Held-out track-finding evaluation |
| `scripts/train_momentum.py` | Momentum/charge head training |
| `scripts/evaluate_momentum.py` | Momentum/charge evaluation |
| `scripts/predict.py` | Full-file inference and output writing |
| `scripts/plot_events.py` | Event displays and contact sheets |
| `scripts/plot_diagnostics.py` | Test-set diagnostic plots |
| `scripts/plot_momentum.py` | Momentum/charge validation plots |
| `scripts/plot_feature_target.py` | Feature/target correlation plots |
| `scripts/plot_model.py` | Model architecture diagram |
| `models/cvt_gnn.pt` | Track-finder checkpoint |
| `models/cvt_gnn_momentum.pt` | Final track-finder + momentum/charge checkpoint |
| `reports/best_params.json` | Tuned clustering parameters |
| `reports/test_metrics.json` | Held-out test metrics |
| `reports/momentum_metrics.json` | Held-out momentum/charge metrics |

## 10. Summary

A GNN-based track finder for the CLAS12 CVT has been built, trained, tuned, and
evaluated. It uses only the eight permitted cluster attributes, discovers the
number of tracks per event through pairwise same-track classification and
graph clustering, and reaches:

- **86.3% track efficiency** and **93.7% of tracks with at least half their
  hits** on held-out data,
- **78.4% ARI** on used clusters and **87.2% matched accuracy**,
- **93.5% charge accuracy** and **9.6% median momentum resolution**.

The main remaining issues are the fake-track rate and track over-splitting, and
the momentum/charge performance could be improved with a track-level classifier
or additional training data.
