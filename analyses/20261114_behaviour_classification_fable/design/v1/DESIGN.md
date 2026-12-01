# Registered design: independent behaviour-classification re-analysis (fable)

This file is frozen at registration (its SHA-256 and the registration time are in
`design/design_registration.json`). Later changes are listed in `README.md`,
"Attempts and changes", and never edit this file.

Written 2026-11-14 after exploring the four training recordings only
(K_1_1, K_1_2, P_1_1, P_1_2). No test or holdout recording had been clustered,
scored or plotted. What had been read from test and holdout recordings before
registration is input inventory only: file hashes, ID-pass coverage, the
agreement of review-package positions with the chain, node coverage, and the
count, duration and usability of annotated bouts.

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
  values only.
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
  twice its value at the previous sweep value; tau* = the sweep value before
  it. If no value qualifies, that is the result.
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
- Data: the twelve fully reviewed recordings (K_1, P_1, E_1, G_1), pooled and
  per trial. The 15 recordings without a full ID-pass are not used: pair type
  needs names, and the chain's slot labels alone drift (six-recording study).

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
  frames of `nodes3d_filled`.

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
    (training recordings, tau = 17, 500 trials).
  - `state6`: lookup on a six-variable state: horizontal distance (8 bins,
    edges 0, 8, 16, 24, 32, 48, 80, 130 mm), height difference (5 bins, edges
    +-10, +-30 mm), both headings (8 bins of 45 degrees centred on "facing"),
    both speeds (4 bins, edges 15, 50, 120 mm/s); 40,960 states.
  - `clust6`: lookup on the Infomap clusters of the six-variable state
    (tau = 17, 50 trials).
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
    H5's "both" is tested with and without those joint features.
- Tuned on the training side only, per task, model and pair set: the smoothing
  window of the score (none, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0 s; most out-of-fold
  bouts detected) and, for networks, the training length (300 or 1000 steps;
  best mean out-of-fold AP). Cluster partitions are unsupervised and shared by
  the out-of-fold label tables.
- Metrics per recording: average precision over usable pair frames and the
  chance level (positive fraction); bouts detected / evaluable at the
  threshold giving 0.5 false-detection intervals per pair-minute on the
  training side (leave-one-recording-out scores); the realised false rate on
  the test recording. A bout is evaluable with at least one usable frame and
  detected when at least half of its usable frames reach the threshold. A
  false-detection interval is a run of usable frames at or above the threshold
  containing no annotated frame of the group for that pair.
- Splits:
  - J (shared with the earlier analysis): train K_1_1, K_1_2, P_1_1, P_1_2;
    test K_1_3, P_1_3, E_1_1, E_1_2, E_1_3. All models.
  - Leave one trial out among K_1, P_1, E_1 (train six recordings, test
    three). Models: dist, state6, mlp:six (+ the full attack network).
  - K only (K_1_1, K_1_2) and P only (P_1_1, P_1_2), each tested on K_1_3,
    P_1_3 and E_1: same fish / other fish crossed with same / other
    annotation vocabulary (K and E use Courtship / Dash; P uses quick circle /
    incomplete qc / attack / attempted att).
  - One training recording (K_1_1, K_1_2, P_1_1 or P_1_2 alone) for training
    amount; window and threshold are then tuned in sample and flagged.
  - Narrow definitions: P only -> P_1_3.
  - Reviewer analysis start instead of 300 s: split J.
- Exclusions are tabulated for every recording, group and pair type: bouts
  annotated, evaluable, and lost by reason (before 300 s, identity unusable,
  pose incomplete, pose marked bad).
- Identity-free sensitivity (`s06_identity_free.py`): minus the smallest
  distance between any two chain slots, tank-level labels, evaluated on all
  frames, on name-known frames only, and on the reviewer's unusable time only.
  It measures what the exclusion of unusable intervals does to a detector that
  does not need names.

## Holdout

No recording has annotation, a full ID-pass and no earlier use. The nearest is
K_2_1 (same fish as K_1, 15 days later, v2 vocabulary), whose ID-pass covers
frames 6,804-86,850 only: 2 attack-type and 3 quick-circle-type bouts have a
usable frame after 300 s. It is opened once, last
(`design/detection_tasks_holdout.json`), and reported as five bouts, not as a
test of anything.

## What is not done

No scoring of automatic identity against the E_1 / G_1 reviews. No use of the
earlier analysis' code or intermediate files. No dataset-wide inference:
three annotated trials, of which two are in training for split J.
