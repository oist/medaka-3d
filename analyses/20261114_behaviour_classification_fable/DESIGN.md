# Registered design, version 2: independent behaviour-classification re-analysis (fable)

This file is frozen at registration (its SHA-256 and the registration time are in
`design/design_registration.json`). Later changes are listed in `README.md`,
"Attempts and changes", and never edit this file.

**Version history.** Version 1 was registered 2026-11-14T00:29:20Z and shown to
the supervisor. It was never run on a test or holdout recording. It is kept
unchanged, with the job lists and the scripts it hashed, in `design/v1/`. The
supervisor's review (received 2026-11-14 16:54 JST) approved the basic plan and
asked for the changes listed next; this version carries them. No further
confirmation was requested.

Written 2026-11-14 after exploring the four training recordings only
(K_1_1, K_1_2, P_1_1, P_1_2), including a run of every new code path of
version 2 on those four recordings. No test or holdout recording had been
clustered, scored or plotted. What had been read from test and holdout
recordings before registration is input inventory only: file hashes, ID-pass
coverage, the agreement of review-package positions with the chain, node
coverage, and the count, duration and usability of annotated bouts.

The registration hashes the scripts that compute (`s00`-`s07`, `bc_*.py`).
Reporting scripts (tables, figures, `claims.csv`) are written afterwards; they
only read the outputs of the registered scripts and apply the read-out rules
stated here.

## Changes from version 1

1. **Settings are chosen across trials in the main analyses.** Version 1 chose
   the score smoothing window, the threshold and the network training length
   from leave-one-*recording*-out scores, so a model that set a threshold for
   K_1_1 had seen K_1_2, the same fish. Version 2 scores every training
   recording with a model fitted on the *other training trials* and chooses all
   settings on those scores. Cluster lookups use a partition fitted on exactly
   the recordings of the fold, so the held-out trial does not shape the
   partition either. Analyses whose training set is one trial cannot do this;
   they are flagged and are not main analyses.
2. **H5 keeps a four-arm comparison at identical settings** (base, + third
   fish, + temporal order, + both), in split J and in every
   leave-one-trial-out task, next to each arm at its own selected setting.
3. **Results without score smoothing are reported next to the selected
   window**, for every model, with their own training-side threshold.
4. **Pose versions are compared on identical frames** in the clustering and in
   detection (the principal-component analysis already did).
5. **Retention of the original bouts** (annotated -> evaluable) is reported
   with every bout count, and recall is given against both denominators.
6. **Scope statements** bound what the fish-versus-vocabulary contrast, the
   identity-free detector and the partially reviewed holdout can show.
7. Consequences of 1-2: leave-one-trial-out runs all models (version 1: a
   subset); a state absent from a fold's partition scores the base rate
   (version 1: zero); the cluster-versus-behaviour read-out for H3 is written
   out; the read-out rules for H4-H6 are stated.

## Questions

Q1 paper baseline, Q2 principal components and filled points, Q3 why clusters
fragment, Q4 distance / state / cluster detection of quick-circle-type bouts,
Q5 third fish and temporal order for attacks, Q6 same fish versus unseen fish.
H1-H6 of the earlier analysis are treated as hypotheses. Its numbers were not
opened before this registration.

## Units

- Recording = one day. Trial = group + trial (`medaka3d.cohort`). K_1, P_1,
  E_1, G_1 are four trials of four groups; K_2 is the same three fish as K_1.
  Every count reports `n_trials` and `n_recordings`; recordings of one trial
  are repeated measures.
- Three unordered pairs per recording: F-M1, F-M2, M1-M2. The names M1/M2 are
  used only inside a recording; no model uses which male is which.

## Poses and usable frames

- Positions: chain slots (`C34-label`, lambda 0.767), pectoral anchor. Mouth
  and tail: `medaka3d.aquarium.reconstruct_pose` (triangulated from the stored
  detection rows; nothing interpolated).
- Names: ID-pass review through the existing adapter
  (`analyses/20261108_six_recording_identity/build_references.py`): a slot
  takes the name of the review segment containing the frame. Frames outside
  every segment (the reviewer's unusable marks and gaps) have no name and are
  not used. Frames the reviewer marked `pose_bad` for a fish are not used for
  that fish.
- Body-length check: mouth-pectoral 3.5-10.0 mm and pectoral-tail 9.0-25.0 mm
  (medians 7.0 and 17.7 mm on K_1_1), else the pose of that fish is unusable.
- Primary pose version `sg` (the paper's preprocessing at this frame rate):
  gaps of at most 8 frames (0.05 s) filled linearly inside name-known time,
  Savitzky-Golay order 2 over 15 frames (0.09 s), runs shorter than 15 frames
  dropped. Filled samples are flagged. Sensitivity version `raw`: triangulated
  values only, nothing filled or smoothed; where a speed is needed it is the
  central difference over +-1 frame.
- **Identical frames.** `sg` has frames `raw` lacks (filled gaps) and lacks
  frames `raw` has (short runs). A comparison of the two on each version's own
  frames mixes the coordinates with the frame selection. Every pose comparison
  is therefore also made on the *common* frames: those on which the quantity
  exists in both versions (the pair state for clustering, the usable pair
  frame for detection, all four versions for the principal components).
- Analysis window: recording time >= 300 s on the acquisition clock
  (`frametimes.npy`), the delivery policy. Sensitivity: from the reviewer's
  analysis-start frame (31-91 s), which is what the earlier analysis used.
- A pair frame is usable when both fish have a complete `sg` pose inside the
  window. Annotation frames: `round(Time * 166)`.

## Pair state (Q1)

- `D`: 3D distance between pectoral points. `theta_i`: signed horizontal angle
  from the bearing (pectoral i -> pectoral j) to the heading (pectoral -> mouth)
  of i; 0 = facing the other fish. Sign convention ours (counter-clockwise
  positive from above); the paper does not state one.
- Grid as in the paper and its released scripts: theta in 20 bins over
  [-pi, pi), D in 20 bins of 10 mm over [0, 200) mm; frames with D >= 200 mm
  are outside the grid (as in the paper, where the range is 0-20 cm).
- Ordered pairs: female-male with the male first (two per recording);
  male-male with both orders. Female-male and male-male are analysed
  separately.
- Transition counts s(t) -> s(t + tau) over every frame with both ends usable;
  states without outgoing transitions removed; rows normalised; directed
  weighted graph; `igraph.Graph.community_infomap(edge_weights, trials)` with
  Python's `random` seeded before each call (seed and trials recorded).
- tau: the paper's 0.1 s is 16.6 frames here; **tau = 17 frames (0.102 s)** is
  the primary setting, 500 trials. Sweep at 20 trials: 3, 5, 8, 12, 15, 17,
  20, 23, 25, 33, 42, 50, 66, 83, 125, 166 frames (0.018-1.0 s).
  On the training recordings 20 and 500 trials differ by 3% in cluster count.
- The paper's own rule for tau (largest cluster "suddenly jumps", choose just
  below) is applied as a secondary reading: tau_jump = the first sweep value
  at which the largest cluster's share of time is at least 0.15 and at least
  twice its value at the previous sweep value; tau-star = the sweep value before
  it. If no value qualifies, that is the result. If tau-star exists and is not 17,
  the partition at tau-star is recomputed with 500 trials (job
  `q1_<pairtype>_taustar_t500`) and given the same read-outs.
- Reported per run: number of clusters, number covering 95% of time, effective
  number exp(H), largest cluster's share of time, singleton clusters,
  retention (share of transitions that stay in their cluster) and its chance
  value (sum of squared cluster masses), Infomap code length, implied
  time scales -tau/ln|lambda| of the leading eigenvalues (values above 600 s
  are disconnected components and are listed, not interpreted).
- The paper selects the 16 clusters covering 95% of *fight-bout* time. There
  are no fight bouts here; the corresponding count is reported over all usable
  time, over frames with D < 50 mm, and over annotated-bout frames.
- Nulls: (N1) usable states permuted in time within each sequence (keeps
  occupancy, removes all dynamics); (N2) partner time shift: fish j of each
  ordered pair circularly shifted by a random lag of at least 60 s (keeps each
  fish's own motion and the tank geometry, removes the interaction). "More
  structure than shuffled" is answered against both. N2 at tau = 8, 17, 33,
  66 frames, three seeds.
- Pose sensitivity: `raw` on its own frames, and `sg` and `raw` on the common
  frames (jobs `q1_*_sg_common`, `q1_*_raw_common`).
- Data: the twelve fully reviewed recordings (K_1, P_1, E_1, G_1), pooled and
  per trial. The 15 recordings without a full ID-pass are not used: pair type
  needs names, and the chain's slot labels alone drift (six-recording study).
- H2 read-out: "more structure than a shuffle" = retention above its chance
  value and a code length below both nulls; "far more clusters than 56" = the
  cluster count and the count covering 95% of time at tau = 17 and across the
  sweep. Both are reported against N2 as well as N1, because N1 removes all
  dynamics and N2 only the interaction.

## Principal components (Q2)

- The paper's 14-dimensional co-rotating representation (origin at the
  midpoint of the pectoral points, X' along the horizontal w -> l direction,
  Z' = Z lab; X', Z' of w's pectoral point and X', Y', Z' of both mouths and
  tails). Female-male: w = male. Male-male: both orders.
- Reading the components: variance along the rigid "apart horizontally" and
  "apart vertically" directions, and the squared projection of PC1-PC4 on them.
  H1 is "PC1 is the vertical direction and PC2 the horizontal one".
- Subsets: all usable frames, D < 100, 60, 40, 20 mm. Pooled and per recording.
- Also reported, because they decide between readings of H1: second moments
  per axis (E[dz^2] against E[dx^2 + dy^2] / 2), and the split of var(dz) into
  a slow part (60 s running mean) and the rest.
- Filled points: the same PCA and the body-bend statistics (yaw bend angle,
  lateral and vertical tail offset from the body axis) on four pose versions:
  `sg`, `raw`, the review package's `nodes3d` (before its body-model fill) and
  `nodes3d_filled` (after), on each version's own frames and on the frames
  common to all four; bend statistics separately for filled and measured
  frames of `nodes3d_filled`. The before/after-fill statement is made from the
  common frames; own-frame numbers are given next to them.

## Fragmentation (Q3)

tau = 17 frames, 20 trials, twelve recordings, per pair type, fully crossed:

- data amount: all data, and random halves, quarters, eighths (10 s blocks,
  three seeds each);
- distance range with the same 10 mm bins: all (< 200 mm), < 100 mm, < 50 mm;
- grid: 20, 12, 8, 6 bins per variable over the full ranges; and 20, 12, 8
  bins with D rescaled to [0, 50) mm;
- the N2 null at full data for every condition.

Read-out: cluster count, count covering 95% of time and effective number
against the number of transitions and the median transitions per visited
state. A factor "explains" fragmentation to the extent that changing it moves
these counts with the others held fixed. The tau sweep of Q1 is the fourth
factor.

## Clusters and behaviours (H3)

Partition: the pooled twelve-recording partition of the paper state at
tau = 17 (500 trials), per pair type; the tau-star partition if there is one; and,
for the six-variable state, the partition fitted on K_1 + P_1 (six
recordings). Frames: usable frames of the nine annotated recordings, directed
pairs with a male actor; a frame is positive when a bout of the group with
that actor and target covers it. Quick-circle type on the female-male
partition; attack type on the male-male and on the female-male partition.

Per cluster c: frames n_c, positive frames b_c, purity b_c / n_c. Reported per
pair type and group: the largest purity among clusters with n_c >= 500 frames
(3 s) and the share of the behaviour that cluster holds; the number of
clusters needed to hold 50% and 90% of the behaviour's frames and the pooled
purity of those sets; the share of the behaviour's frames in clusters of
purity >= 0.5 and >= 0.2; the same per trial. H3 counts as reproduced if no
cluster with n_c >= 500 has purity >= 0.5 for either group. The partition is
unsupervised and includes the test recordings; this is a description of a
partition, not a detector, and no threshold is tuned on it.

## Detection (Q4-Q6)

- Groups (fixed by the request): quick-circle type = quick circle, incomplete
  qc, courtship; attack type = attack, attempted att, dash; wrap separate (not
  a positive of either, not evaluated: 0-5 bouts per recording). Everything
  else is background. Narrow definitions (quick circle only; attack only)
  checked once, on the P_1 recordings, the only ones whose vocabulary has them.
- Evaluated pairs: quick-circle type on the two female-male pairs; attack type
  on all three pairs (primary), and male-male only / female-male only as
  breakdowns. Quick-circle-type bouts annotated between the two males (three
  bouts in P_1) are out of scope and counted.
- Models score directed pairs with a male actor; the score of an unordered
  pair is the maximum over its directions, so a male-male bout is evaluated
  once. Label of a directed pair: bouts with that actor and target.
  - `dist`: minus D.
  - `state3`: P(bout | paper state), a lookup with shrinkage to the base rate
    (pseudo-count 50 frames), separate tables for male->female and male->male.
  - `clust3`: the same lookup on the Infomap clusters of the paper state
    (tau = 17, 500 trials), the partition fitted on the recordings the lookup
    is fitted on.
  - `state6`: lookup on a six-variable state: horizontal distance (8 bins,
    edges 0, 8, 16, 24, 32, 48, 80, 130 mm), height difference (5 bins, edges
    +-10, +-30 mm), both headings (8 bins of 45 degrees centred on "facing"),
    both speeds (4 bins, edges 15, 50, 120 mm/s); 40,960 states.
  - `clust6`: lookup on the Infomap clusters of the six-variable state
    (tau = 17, 50 trials), fitted likewise.
  - `mlp:six`: a small network (2 x 64, dropout 0.2, three seeds averaged) on
    the same six variables, continuous.
  - Attack only: `mlp:six+third` (instantaneous position, heading and speed of
    the third fish relative to both), `mlp:six+order` (temporal order inside
    the pair: closest approach in +-0.5 s and its time, peak speeds and which
    fish peaks first, closing speed, the target's change of speed and heading
    over +-0.2 s, separation afterwards, angle swept by the actor around the
    target over the past 1 s and 2 s), `mlp:six+third+order`, and
    `mlp:six+third+order+order_third` (adds the angle swept by actor and
    target around the third fish, e.g. around the female for a male-male
    pair, and the third fish's closest approach and peak-speed timing).
  - A lookup gives a frame without a state the score 0 and a state absent
    from its table or partition the base rate.
- **Training-side selection, by trial.** Every training recording is scored by
  a model fitted on the other training *trials* (two folds in every main
  analysis). On those scores only, per task, model and pair set: the training
  length of a network (300 or 1000 steps; best mean out-of-fold AP on the
  group's first pair set), the smoothing window of the score (none, 0.05, 0.1,
  0.25, 0.5, 1.0, 2.0 s; most out-of-fold bouts detected, then higher AP, then
  shorter), and for every window the threshold (next item). In split J the two
  training trials differ in fish *and* in annotation vocabulary, so the
  selection is made on cross-vocabulary scores; that is what trial-level
  selection means with these data and it is stated with the results.
  A training set of one trial uses leave-one-recording-out inside the trial
  (`threshold_source = train_oof_recording_same_trial`), a single recording
  uses in-sample scores (`train_in_sample`); neither is a trial-level
  selection and neither supports a main claim.
- Metrics per recording: average precision over usable pair frames and the
  chance level (positive fraction); bouts detected / evaluable / original at
  the threshold giving 0.5 false-detection intervals per pair-minute on the
  training side; the realised false rate on the test recording. A bout is
  evaluable with at least one usable frame and detected when at least half of
  its usable frames reach the threshold. A false-detection interval is a run
  of usable frames at or above the threshold containing no annotated frame of
  the group for that pair.
- **Without smoothing.** Every row is written for every smoothing window and
  every training length, each with its own training-side threshold. The
  primary number of a model is at its selected window and training length; the
  number at window 0 (per-frame scores) is always reported next to it. AP is
  quoted on unsmoothed scores unless stated.
- **Original bouts.** For every recording, group and pair set: bouts in the
  annotation file (original), bouts with a frame inside the analysis window,
  evaluable bouts, and bouts lost by main reason (before 300 s, identity
  unusable, pose incomplete, pose marked bad, position missing). Retention =
  evaluable / original. Recall is given as detected / evaluable and as
  detected / original; the second treats an unevaluable bout as missed.
- **Main analyses**, both with all models:
  - Leave one trial out among K_1, P_1, E_1 (train six recordings of two
    trials, test the three of the third). This is the trial-level test: three
    held-out trials, each of fish never seen in training.
  - J (shared with the earlier analysis): train K_1_1, K_1_2, P_1_1, P_1_2;
    test K_1_3, P_1_3 (same fish, another day) and E_1_1, E_1_2, E_1_3 (other
    fish).
- **H4 read-out.** `state6` against `dist`, and `clust6` against `state6`
  (`clust3` against `state3`), on quick-circle-type bouts: per test recording
  the difference in AP and in bouts detected, summarised per held-out trial.
  H4 counts as reproduced if `state6` exceeds `dist` on every held-out trial
  and the cluster lookup does not exceed its state lookup on a majority.
- **H5 read-out: four arms at identical settings.** Arms: A0 `mlp:six`,
  A1 `mlp:six+third`, A2 `mlp:six+order`, A3 `mlp:six+third+order`. Identical
  across arms: training recordings and frames (every arm uses the pair's
  usable frames; a missing third fish is flagged and imputed, so no arm drops
  frames), the seeded draw of negatives, seeds, mini-batch indices, network
  size, the evaluated frames, bouts and pair sets, and the threshold rule.
  A common setting c = (training length, smoothing window) is applied to all
  four; thresholds are set per arm on the training side by the same rule.
  The primary common setting c* maximises the sum over the four arms of
  out-of-fold bouts detected on the training side (ties: larger summed mean
  out-of-fold AP, then shorter window, then shorter training). Reported next
  to it: the common settings without smoothing at both training lengths, and
  each arm at its own selected setting. Per test recording and per held-out
  trial: AP and bouts detected / evaluable / original for the four arms, and
  the interaction (A3 - A2) - (A1 - A0). H5 predicts A3 well above A0 with A1
  and A2 near A0. The fifth arm (`+order_third`) is reported separately.
  Tasks: split J and the three leave-one-trial-out tasks; all three pairs
  primary, male-male and female-male as breakdowns.
- **H6 read-out.** Recall (both denominators), realised false rate and AP on
  recordings of fish absent from training (all leave-one-trial-out tests; E_1
  in split J) against recordings of the training fish on another day (K_1_3
  and P_1_3 in split J).
- Secondary analyses (settings not chosen across trials; descriptive):
  - K only (K_1_1, K_1_2) and P only (P_1_1, P_1_2), each tested on K_1_3,
    P_1_3 and E_1.
  - One training recording (K_1_1, K_1_2, P_1_1 or P_1_2 alone).
  - Narrow definitions: P only -> P_1_3.
  - Reviewer analysis start instead of 300 s: split J.
  - Pose versions on identical frames: split J with `sg` and with `raw`, both
    restricted to the common frames, for `dist`, `state3`, `state6`, `mlp:six`.
- Identity-free sensitivity (`s06_identity_free.py`): minus the smallest
  distance between any two chain slots, tank-level labels, evaluated on all
  frames, on name-known frames only, and on the reviewer's unusable time only,
  for every smoothing window.

## Scope of three analyses

- **Fish versus vocabulary.** The cells that exist: trained on K (Courtship /
  Dash), tested on K_1_3 (same fish, same vocabulary), E_1 (other fish, same
  vocabulary), P_1_3 (other fish, other vocabulary); trained on P (quick
  circle / incomplete qc / attack / attempted att), tested on P_1_3 (same
  fish, same vocabulary), K_1_3 and E_1 (other fish, other vocabulary). There
  is no "same fish, other vocabulary" cell, the "other fish, same vocabulary"
  cell is one trial in one direction, and trial is confounded with the
  detector run (K_1: uncapped s16; others: S14), the annotation session and
  the day. The cells are reported side by side with their bout counts. The
  analysis can show that a pattern is *compatible* with a fish effect or with
  a vocabulary effect; it cannot separate them, and no such separation is
  claimed. Training amount (one recording against two) is read only within a
  trial.
- **Identity-free detector.** It evaluates one score (distance, tank level)
  on frames with and without names. It can show whether annotated frames are
  more frequent inside the reviewer's unusable intervals and whether that one
  score ranks them better or worse there. It cannot attribute a detection to
  a pair, says nothing about state or network detectors on unnamed frames
  (they need names), and its threshold is tuned in sample on the training
  recordings (the score has no fitted parameter). It is not a candidate
  detector and no detection rate from it enters H4-H6.
- **Partially reviewed holdout.** K_2_1 (same fish as K_1, 15 days later, v2
  vocabulary) has an ID-pass for frames 6,804-86,850 only, about 220 s after
  the 300 s start: 2 attack-type and 3 quick-circle-type bouts have a usable
  frame. It is opened once, last (`design/detection_tasks_holdout.json`). It
  can show that the pipeline runs on a recording never used and how those five
  bouts and those 220 s were scored. Counts are reported as counts; no rate,
  no AP comparison and no statement about H1-H6 is drawn from it.

## What is not done

No scoring of automatic identity against the E_1 / G_1 reviews. No use of the
earlier analysis' code or intermediate files. No dataset-wide inference:
three annotated trials. No recording without a full ID-pass enters any
analysis except the holdout above.
