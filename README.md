# CVT cluster → track assignment with a GNN

This project trains a graph neural network that assigns every `BMT::Clusters`
and `BST::Clusters` hit in a CLAS12 event to a track, **without knowing in
advance how many tracks the event contains** and **without using the
`trkID` cluster attribute at inference time**.

A second track-level head predicts the **momentum** `p` and **charge** `q`
of each reconstructed track.  Its targets (`p`, `q`) are read from
`CVT::Tracks`, but its input is still only the cluster information below.
`trkID` and the track parameters are used only to build supervised labels
while training.

The network input is limited to the quantities requested:

```
sector, layer, x1, y1, z1, x2, y2, z2
```

plus a single binary `detector` flag (BST vs BMT) which is needed because the
two banks use the same column names but different detector geometries.  All
other features (midpoint, radius, azimuth, cluster direction, pair distances,
line/impact-parameter consistency, …) are deterministic functions of those
columns.

## Results at a glance

![Event 4360: true tracks on the left, predicted groups on the right](reports/plots/event_4360_xy.png)

*Event 4360 — true tracks (left) and predicted groups (right).  Marker shapes
and colours are explained in [Event displays](#event-displays).*

On 750 held-out events (never used for training or threshold tuning):

| Metric | Value |
|---|---:|
| Track efficiency | **86.3 %** |
| Tracks found with ≥ 50 % of hits | **93.7 %** |
| Hungarian-matched cluster accuracy | **87.2 %** |
| ARI over track clusters | **78.4 %** |
| Fake-track rate | 23.6 % |
| Noise rejection | 94.3 % |
| Charge accuracy (predicted groups) | **93.5 %** |
| Median relative momentum error | **9.6 %** |

Full definitions and tables are in [Held-out test results](#held-out-test-results)
and [Momentum and charge](#momentum-and-charge).

A self-contained PDF write-up is available at
[`reports/project_note.pdf`](reports/project_note.pdf), with its LaTeX source in
[`reports/project_note.tex`](reports/project_note.tex).

## Problem formulation

For each event:

* nodes = all BST and BMT clusters (typically ~160, up to ~350);
* true label = `trkID` (`-1` means the cluster is not used by a track);
* the number of true tracks is variable (0–10 in this file, mean ≈ 3);
* each true track contains ≈ 5 BST and ≈ 5 BMT clusters;
* ~81 % of all clusters are noise (`trkID = -1`), so noise rejection is part
  of the problem.

Because the number of tracks and the track numbering are both unknown, the
model does **not** classify into a fixed set of classes.  Instead it learns a
GNN representation of each cluster and a **pairwise same-track score**:

```
p_ij = P(cluster i and cluster j belong to the same track | event)
```

The final track number is obtained by clustering the high-probability edges
(complete-linkage agglomeration), so the number of tracks is discovered per
event.  Predicted track ids are arbitrary within an event (1, 2, …); what is
meaningful is which clusters share an id.

## Architecture

```
raw cluster (9 features)
        │
   node MLP  ──────────────────────────────►  h_i  (d = 128)
        │
   4 × graph-attention block over the complete event graph
        │            (pair-geometry bias in the attention logits)
        ├──► node head  →  P(cluster is used by a track)
        ├──► edge head  →  P(i, j same track)  from [h_i, h_j, h_i*h_j, |h_i-h_j|, pair features]
        └──► track head →  (p, q) from pooled {h_i} + 54 track-shape features
```

* **Complete graph per event.**  A local kNN graph is not sufficient: BMT and
  BST sit at different radii, and two hits of the same track can be ~10–15 cm
  apart.  Full-event attention lets the network combine several hits into a
  globally consistent track hypothesis.  Padding + attention masks allow
  variable-size events to be batched.
* **Pair-geometry attention bias.**  A small symmetric pair-feature MLP is
  added to the attention logits, so geometric compatibility directly guides
  message passing.
* **Three heads.**  The node head separates track hits from noise.  The edge
  head scores same-track pairs.  The track head regresses `p` and classifies
  the charge sign from the pooled node embeddings of a candidate track plus
  deterministic track-shape features.  All heads share the same encoder.
A rendered block diagram, including the internal structure of one attention
block, is in `reports/plots/model_architecture.png` and is produced by
`.venv/bin/python -m scripts.plot_model`.

* **Edge sampling.**  For every event, all pairs between true track clusters
  are kept (balanced positive/negative set).  Pairs involving noise are
  sampled, with emphasis on hard negatives: noise clusters nearest to a used
  cluster.  This avoids the extreme ~1 % positive rate of all-pairs training.

### Feature summary

**Node features (63):** both endpoints, midpoint, endpoint radii and azimuths,
endpoint difference / direction / length, detector flag, sector and layer
(sin/cos + one-hot), detector–layer one-hot.

**Attention-bias features (15):** |Δx|, |Δy|, |Δz|, distance, transverse
distance, |Δr|, |Δφ|, cos Δφ, same detector, detector sum, |Δlayer|, same
sector, cos Δsector, impact parameter of the line joining the two clusters,
opening angle at the origin.

**Edge features (45):** the same geometric differences plus the absolute
differences of all six raw coordinates, detector-pair one-hot, sector/layer
differences, cluster-direction dot/cross products, impact parameter, and the
point where the line joining the two clusters crosses `z = 0`.

**Track features (54):** for a candidate group of clusters, the multiplicity
and per-layer counts, radial and azimuthal spans, sorted-by-radius `dφ/dr`
and `d²φ/dr²` (a charge-sensitive bend), a transverse circle fit and its
residual, the `z`-versus-radius slope, inner/outer hit positions, and mean
cluster direction.  These are deterministic functions of the same nine
cluster inputs.

## Clustering (unknown number of tracks)

For each event:

1. keep clusters with `P(used) ≥ node_threshold`;
2. compute `p_ij` for every remaining pair;
3. greedily merge pairs in decreasing `p_ij` with two safeguards:
   * **complete linkage** — the weakest cross-pair between the two candidate
     groups must also exceed `tau_complete`, which prevents single-linkage
     chaining/merging of two tracks;
   * **one hit per (detector, layer)** — a real track cannot contain two
     clusters in the same detector layer (true for 14 591 / 14 614 tracks in
     this file; the 23 exceptions are duplicate/overlapping hits);
4. groups with at least `min_size` clusters and at least one BST hit become
   tracks; everything else is labelled `-1` (noise).

Thresholds are tuned on the validation split with a grid search
(`scripts/tune.py`).

## Momentum and charge

After the clusters have been grouped into tracks, the same GNN encoder is
reused for a track-level prediction:

1. mask-pool the node embeddings of the track (mean, max, and attention pool);
2. concatenate the 54 deterministic track-shape features;
3. a small MLP outputs `log(p)` and a charge logit.

Training targets come from `CVT::Tracks`:

```
p      = CVT::Tracks::p       (total momentum, GeV/c)
charge = CVT::Tracks::q       (+1 or -1)
```

The momentum loss is a smooth-L1 loss on `log(p)` so that the wide momentum
range is treated multiplicatively; charge is a binary cross-entropy.  The
track head is trained first with the encoder frozen, which preserves the
track-finding efficiency.  `q` is predicted as `sign(charge_logit)`.

### Held-out momentum/charge results

750 unseen test events, using predicted track groups and one-to-one matching
to true tracks by cluster overlap:

| quantity | value |
|---|---:|
| matched tracks | 2033 |
| charge accuracy | **0.935** |
| median relative momentum error `|Δp|/p` | **0.096** |
| 68th-percentile relative error | 0.148 |
| fraction within 20 % | 0.785 |
| median signed bias `(p_pred-p_true)/p_true` | +0.052 |

With true cluster grouping (isolating the track head from clustering errors):
charge accuracy **0.957**, median relative momentum error **0.095**.  A
constant momentum prediction has a median relative error of about 0.37, so
the track head is using real shape information, not just the prior.

## Training

Track-finding loss:

```
L = BCE(node_logits, cluster is used)
  + BCE(edge_logits, same true track)
```

with `pos_weight = 4` for the node head.  AdamW, cosine LR schedule, gradient
clipping, early stopping on a validation score combining ARI, track efficiency
and fake rate.

Momentum/charge loss:

```
L_track = SmoothL1(log p, log p_true) + BCE(charge_logit, q_true > 0)
```

The current final checkpoint (`models/cvt_gnn_momentum.pt`) keeps the
track-finder encoder frozen and trains the track head for 18 epochs.  This
keeps validation track efficiency at **0.887**, above the requested 85 %.

Split: 70 % train / 15 % validation / 15 % test, by event (seed 42).

> **Repository data.** The input HIPO file and the generated `data/` contents
> are not committed (see `.gitignore`).  Run step 1 below to recreate
> `data/cvt_clusters.npz` from the HIPO file.  The two trained checkpoints are
> included in `models/`.

## Usage

```bash
python3 -m venv .venv
.venv/bin/pip install hipopy numpy torch scipy scikit-learn matplotlib

# 1. extract clusters + labels from HIPO (fast, ~2 s for 5000 events)
.venv/bin/python scripts/extract_data.py \
    flatgen_trainflat_testflat_garnet_V2_50nA_tr00.hipo \
    -o data/cvt_clusters.npz

# 2. train the track finder
.venv/bin/python -m scripts.train --epochs 30 --out models/cvt_gnn.pt

# 3. tune clustering thresholds on validation
.venv/bin/python -m scripts.tune --checkpoint models/cvt_gnn.pt

# 4. train the momentum/charge head (encoder frozen)
.venv/bin/python -m scripts.train_momentum \
    --init-checkpoint models/cvt_gnn.pt \
    --out models/cvt_gnn_momentum.pt --epochs 20 --freeze-encoder

# 5. held-out momentum/charge metrics
.venv/bin/python -m scripts.evaluate_momentum \
    --checkpoint models/cvt_gnn_momentum.pt

# 6. predict per-cluster track ids + per-track p/q (accepts .npz or .hipo)
.venv/bin/python -m scripts.predict \
    data/cvt_clusters.npz --checkpoint models/cvt_gnn_momentum.pt \
    --node-threshold 0.5 --tau-edge 0.5 --tau-complete 0.2 --min-size 3 \
    --out data/cvt_track_assignments.npz \
    --csv data/cvt_track_assignments.csv
```

The prediction file contains, for every cluster:

```
track_label   predicted track number (-1 = not assigned to a track)
event         event index in the file
row           global row index (matches the concatenated cluster arrays)
detector      0 = BST, 1 = BMT
cluster_id    original ID from BMT::Clusters / BST::Clusters
sector, layer
n_pred_tracks number of tracks found in the event
true_label    original trkID, included only for evaluation
track_p       predicted momentum p [GeV/c] repeated for each cluster of the track
track_charge  predicted charge (-1 or +1) repeated for each cluster
```

A second file, `data/cvt_track_assignments_tracks.npz`, has one row per
predicted track:

```
event, track_label, p, charge, n_clusters
```

and the CSV equivalent is `data/cvt_track_assignments_tracks.csv`.

## Evaluation

Track numbers are permutation-invariant, so the main metrics are:

* `acc_matched` — Hungarian-matched accuracy over true track clusters
  (the direct "did we put each cluster in the right track" number);
* `ari_used` — adjusted Rand index over true track clusters;
* `track_eff` / `track_found50` / `track_found70` — fraction of each true
  track recovered by its best predicted track;
* `purity`, `fake_rate` — how clean the predicted tracks are;
* `used_recall`, `noise_rejection`.

Results are written to `reports/test_metrics.json`; the per-epoch training
history is written to `models/cvt_gnn.history.json` when a training run
finishes normally, and the console log is kept in `reports/train.log`.

### Held-out test results

The checkpoint used below is the best validation epoch (epoch 22).  Thresholds
were tuned on the validation split only; these numbers are on the 750 events
that were never used for training or tuning.

| metric | value |
|---|---:|
| Hungarian-matched cluster accuracy | 0.872 |
| ARI over track clusters (used) | 0.784 |
| ARI over all clusters | 0.781 |
| track efficiency | 0.863 |
| tracks found with ≥ 50 % hits | 0.937 |
| tracks found with ≥ 70 % hits | 0.861 |
| predicted-track purity | 0.902 |
| fake-track rate | 0.236 |
| used-cluster recall | 0.927 |
| noise rejection | 0.943 |
| mean predicted tracks / event | 4.04 |
| mean true tracks / event | 2.93 |

So about 87 % of the clusters that belong to a track are assigned to the
correct predicted group, while 94 % of true noise is rejected.  The predicted
track count is slightly high: some low-multiplicity or noisy groups survive the
`min_size = 3` cut.  On the full 5 000-event file, inference assigns 183 530 of
810 259 clusters and produces no duplicate `(track, detector, layer)` hits.

The tuned parameters are
`node_threshold = 0.5`, `tau_edge = 0.5`, `tau_complete = 0.2`,
`min_size = 3`, complete linkage (`reports/best_params.json`).

## Event displays

Two plotting helpers are included:

```bash
# XY displays of predicted vs true groups for a curated set of test events
.venv/bin/python -m scripts.plot_events

# Per-event performance distributions on the held-out test split
.venv/bin/python -m scripts.plot_diagnostics
```

`scripts.plot_events` writes:

```
reports/plots/contact_pred_xy.png    predicted groups for 12 test events
reports/plots/contact_true_xy.png    the same events, true trkID groups
reports/plots/event_XXXX_xy.png      true and predicted side by side, one file/event
```

In every display the horizontal axis is cluster `x` and the vertical axis is
cluster `y`, both in cm.

Grey concentric circles mark the nominal BST and BMT layer radii.  **True
tracks are shown on the left and predicted groups on the right.**  Each
predicted track has its own colour; light grey markers are noise or clusters
the algorithm did not assign.  The legend on each panel shows the track
momentum and charge in the compact form `T1 p/q` (momentum in GeV/c, charge as
±1).  By default, predicted display IDs are matched one-to-one to true track
IDs by maximum cluster overlap, so `T1` in the predicted panel corresponds to
`T1` in the true panel whenever that track was found.  This changes only the
displayed ID, not the predicted grouping.  Use `--no-align-truth` to show the
raw predicted IDs instead.  In production, without truth, predicted track
numbers remain arbitrary.

Cluster geometry:

* **BST** clusters are drawn as circles at the midpoint of their two endpoints.
* **BMT φ strips** (azimuthal strips, layers 1, 4, 6) are drawn as **diamonds**
  at the point on the strip closest to the nearest BMT z-strip cluster of the
  same track (or the nearest z-strip cluster for noise).  A thin dotted line
  connects the diamond to that z-strip cluster.
* **BMT z strips** (axial strips, layers 2, 3, 5) are drawn as **squares** at
  their own layer position.

The grey layer circles are at the nominal radii:

- BST: 6.61, 6.95, 9.35, 9.69, 12.08, 12.43 cm
- BMT: 14.76, 16.26, 17.76, 19.26, 20.76, 22.26 cm

Earlier versions plotted the BMT **chord midpoint**, which can lie far inside
the layer (down to ~8.4 cm); the current version places the φ-strip marker on
the strip itself and the z-strip marker at its own layer.

To plot different events:

```bash
.venv/bin/python -m scripts.plot_events --events 1296,707,574
```

`reports/plots/diagnostics_test.png` shows the per-event Hungarian accuracy,
track-efficiency distribution, track-count bias, and predicted-vs-true
multiplicity.  The current model has a mean track-count bias of
`+1.11` tracks/event, which is the main source of the fake-track rate.

`reports/plots/momentum_charge_validation.png` shows predicted vs true
momentum, the `Δp/p` distribution, the charge confusion matrix, and the
relative resolution versus momentum:

```bash
.venv/bin/python -m scripts.plot_momentum
```

## Feature correlations with the on-track label

The second analysis asks which of the raw cluster inputs correlate with a
cluster belonging to a track (`trkID > 0`) rather than being noise
(`trkID = -1`):

```bash
.venv/bin/python -m scripts.plot_feature_target
```

Outputs:

```
reports/plots/feature_target_histograms.png    on-track vs noise distributions
reports/plots/feature_target_correlations.png  point-biserial r and ROC AUC
reports/plots/feature_target_occupancy.png     used fraction vs layer and sector
reports/plots/feature_target_2d.png            x-y and r-z spatial maps
reports/feature_target_stats.json / .csv       numerical summary
```

Over all 810 259 clusters, 19.15 % are used by a track.  The strongest single
inputs are:

| feature | correlation with on-track | ROC AUC |
|---|---:|---:|
| detector (BST=0, BMT=1) | +0.293 | 0.658 |
| endpoint radius `r1` | +0.243 | 0.657 |
| endpoint radius `r2` | +0.243 | 0.658 |
| midpoint radius | +0.189 | 0.603 |
| sector | −0.149 | 0.377 |
| `z1` | +0.137 | 0.621 |
| midpoint `z` | +0.105 | 0.596 |

The raw transverse coordinates `x1`, `x2`, `y1`, `y2` have almost no
*individual* correlation with the label (|r| < 0.01, AUC ≈ 0.50), and
`layer` alone is also flat (AUC = 0.501).  The separation comes from the
detector/radius/acceptance geometry and from **combinations** of coordinates,
which is why the GNN uses the full event graph rather than a per-cluster
threshold.  The occupancy plot also shows a strong sector dependence: sectors
1–3 have a much larger used fraction than the rest.

## Files

```
scripts/extract_data.py   HIPO → concatenated cluster arrays (.npz)
scripts/train.py          training loop
scripts/tune.py           validation threshold grid search
scripts/evaluate.py       held-out test metrics
scripts/train_momentum.py  track-level p/charge training
scripts/evaluate_momentum.py  held-out p/charge metrics
scripts/predict.py        per-cluster track-id + per-track p/q inference
scripts/plot_events.py    XY event displays (predicted vs true)
scripts/plot_diagnostics.py  held-out-test summary plots
scripts/plot_momentum.py  momentum/charge validation plots
scripts/plot_model.py     model architecture block diagram
scripts/plot_feature_target.py  input-feature vs on-track correlations
src/features.py           all node/pair feature engineering
src/track_features.py     54 deterministic track-shape features
src/data.py               dataset, event splitting, edge sampling, batching
src/model.py              graph-attention network and all heads
src/momentum.py           track matching and p/charge helpers
src/cluster.py            complete-linkage track clustering
src/metrics.py            permutation-invariant metrics
data/cvt_clusters.npz     extracted dataset + p/q targets (generated, not committed)
models/cvt_gnn.pt         track-finder checkpoint
models/cvt_gnn_momentum.pt  track finder + momentum/charge head
reports/project_note.pdf  PDF project note
reports/project_note.tex  LaTeX source for the project note
reports/                  training logs, tuned thresholds, metrics, plots
.gitignore                excludes the HIPO file, data/ and the virtualenv
```

## Notes / limitations

* `trkID` is never an input.  It is read only by `extract_data.py` to create
  the supervised target and is kept in the prediction file for evaluation.
* The detector flag is metadata, not a measured cluster attribute.  Without it
  the model cannot know whether a `(sector, layer)` pair refers to BST or BMT.
* Predicted track ids are arbitrary per event.  If one needs the actual
  `CVT::Tracks` ids, predicted groups can be matched to CVT tracks after the
  fact (e.g. Hungarian matching on shared clusters); the grouping itself does
  not depend on that mapping.
* `p` and `q` are training targets only, read from `CVT::Tracks`; they are
  never network inputs.  The track head is trained on true track groups and
  applied to predicted groups at inference.
* The momentum target is total momentum `p`, not `pT`.  The momentum loss
  clips targets to 20 GeV/c for numerical stability; a handful of pathological
  track-bank fits lie above that and are not expected to be reconstructed
  accurately.
* Charge prediction is asymmetric: in the held-out sample, `q = +1` tracks
  are identified more reliably than `q = -1` tracks (96.9 % vs 86.5 % in the
  predicted-group matching).
* The model is trained on one HIPO file.  For production, retrain or fine-tune
  on the full dataset and check the threshold tuning on a run-by-run basis.
