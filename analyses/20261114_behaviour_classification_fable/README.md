# Behaviour classification after O'Shaughnessy et al., rebuilt independently (fable)

**Status: run complete 2026-11-14.** Design version 2 was registered at
08:14:46Z (17:14 JST) and run; its results were saved at 18:16 JST, before the
earlier analysis' numbers were opened. **Amendment 1** (09:20:37Z, 18:20 JST)
then corrected one evaluation rule that versions 1 and 2 had implemented
wrongly; it was made after the registered test results had been seen. The
numbers below are the amended ones; the registered ones are kept and shown
next to them where they differ. Version 1 (registered 00:29:20Z) was never run
on a test recording and is kept in `design/v1/`. This is one of two
independent re-analyses of the same request (the other session writes to its
own folder; neither reads the other's).

## Question and ownership

- Question: do the main conclusions of the collaborator's unsupervised behaviour
  classification of medaka trios (H1-H6 below) hold in an implementation built
  from the paper's Methods and the raw inputs, and where do alternative readings
  remain? Method: O'Shaughnessy et al., "Dynamics of Dominance in Interacting
  Zebrafish", PRX Life 2, 043006 (2024); bioRxiv 10.1101/2023.11.21.567896;
  authors' scripts github.com/liamshock/Dynamics_of_dominance (read for bin
  edges, normalisation and the igraph call).
- Owner: research supervisor; execution by Claude Code (Claude Fable 5.2).
- Issue/PR: not opened. Nothing committed; no branch switched.
- Completion criterion: `claims.csv`, `comparison_with_jingyi.csv`, figures and
  tables under the output directory, and this record.

Hypotheses under test (the earlier analysis' conclusions, treated as hypotheses):

- H1: PC1 of the two-fish configuration is the height difference, PC2 the
  horizontal distance (the reverse of the paper).
- H2: the transition matrix has more structure than a shuffle, but far more
  clusters than the paper's 56.
- H3: no cluster collects only quick circles or only attacks.
- H4: quick circles are detected clearly better from a six-variable state than
  from distance alone, and Infomap clusters do not improve on the states.
- H5: attack detection rises strongly when third-fish information and
  temporal-order variables are combined, and not with either alone.
- H6: on fish absent from training, hardly anything is detected by any method.

## Inputs, fixed and read-only

Paths are relative to the data parent (parent of the configured `raw_data_dir`).
Every input is copied once to the local staging directory and hashed
(`<local_stage>/inputs/stage_manifest.json`, 160 entries); scripts refuse a
staged file whose hash differs. Repository revision at the start: `ad610fd`.

- Trajectories: `work/c34_microflip/<rec>__chain-c28-c33-c30v4-c34/C34-label__<rec>__lam0.767.npz`
  (pectoral anchor per slot and the detection rows it was built from).
- Detections: `work/c01_s16_predictions/` (K_1) and `.../bottomup/` (others).
- Calibration: `calibration/fixed_refractive_192x192x186/phase1-calibration-preserve-20260802T180200JST-60e13a7746d1/calibration`.
- ID-pass: `review_packages/<rec>/<pkg>/id_pass/` and
  `reconstruction_3d/<rec>/<pkg>/<pkg>_3d.csv`; `<pkg>` is
  `s16_bottomup_3node_uncapped_m3dfull` for K_1 and
  `s14_bottomup_3node_reviewed_m3dfull` otherwise.
- Pre- and post-fill node positions for Q2: `review_packages/<rec>/<pkg>/review_data.npz`
  (`nodes3d`, `nodes3d_filled`, `node_source`).
- BORIS: `oist/medaka-mating-pipeline`, branch `batch-bottomup-pipeline`, commit
  `9ce2a46cd4a058bd737a7578fb82087c8d0b0850` (branch head on 2026-11-14, contains
  `4f95aef`), `archive/boris/` extracted with `git archive` (no checkout).
  Frame = `round(Time * 166)`.

Which BORIS copy is current (checked 2026-11-14 against
`assets/groundtruth/boris/`): the branch copy is newer wherever the two differ.
K_1_2: the branch moves six Courtship bouts and one Wrap (292.7-393.3 s) from
`m1tf` to `m2tf` (the 2026-11-10 correction). P_1_1 and P_1_3: the branch
repairs START/STOP pairing (the assets copies pair a STOP with the next START
for `m1tm2 attempted att` and `m2tf follow`, and leave a `parallel circle`
without subject). K_1_3: same events, different bytes. E_1, G_1, K_1_1, P_1_2:
identical. The assets copies are therefore stale for K_1_2, P_1_1 and P_1_3.

### Recordings with trajectories, a full ID-pass and annotation

27 recordings have chain output. A full-length ID-pass exists for 12 (K_1, P_1,
E_1, G_1); K_2_1 has a partial one (frames 6,804-86,850). BORIS files exist for
all 13, but **the three G_1 files hold no behaviour bouts** (one `Ready` point
each, one `Jerk`), so G_1 enters only the unsupervised parts. Annotated,
fully reviewed recordings: nine, in three trials (K_1, P_1, E_1).

| Recording | Trial | Role | Vocabulary | Chain SHA-256 | BORIS SHA-256 | Reviewer start (s) | Fish-frames named after 300 s | with complete `sg` pose |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 20251225_K_1_1_FCMC | K_1 | train | v1 | `0b544009ba43f622` | `d591f919a1377511` | 34.9 | 98.0% | 97.5% |
| 20251225_K_1_2_FCMC | K_1 | train | v1 | `a025af23eab56862` | `a054693e0b764969` | 46.6 | 95.7% | 95.5% |
| 20251225_K_1_3_FCMC | K_1 | test | v1 | `80ba89da6d151aee` | `79aec8413f56d715` | 31.4 | 94.2% | 93.6% |
| 20260112_P_1_1_FCMC | P_1 | train | v2 | `314969c5bdacbd6b` | `6054c8c6c6b2dab5` | 45.6 | 96.4% | 95.2% |
| 20260113_P_1_2_FCMC | P_1 | train | v2 | `7870d014bca2e057` | `c8c9b13e08ba93d5` | 48.5 | 98.1% | 97.1% |
| 20260112_P_1_3_FCMC | P_1 | test | v2 | `1e5163da1573b973` | `268c83c1dd6f23c8` | 91.4 | 99.2% | 98.7% |
| 20251220_E_1_1_FCMC | E_1 | test | v1 | `983edacde6a55a35` | `add9f746c1693974` | 64.0 | 95.9% | 95.0% |
| 20251220_E_1_2_FCMC | E_1 | test | v1 | `d9e5e7ab427367df` | `de3bfee31619ea36` | 42.3 | 98.5% | 98.3% |
| 20251220_E_1_3_FCMC | E_1 | test | v1 | `3bbda2c65fb5932e` | `8998f44fa280c829` | 49.6 | 96.4% | 96.1% |
| 20251223_G_1_1_FCMC | G_1 | unsupervised only | none | `b3b9a3285f8b1883` | `aa9dadfb5bdfa716` | 53.3 | 100.0% | 99.9% |
| 20251223_G_1_2_FCMC | G_1 | unsupervised only | none | `24adcc53fb502a78` | `e86275f33be45989` | 44.6 | 99.9% | 99.9% |
| 20251223_G_1_3_FCMC | G_1 | unsupervised only | none | `4befb4034547b2f8` | `0257057ff4cddba2` | 38.5 | 99.9% | 99.9% |
| 20260109_K_2_1_FCMC | K_2 | holdout (partial) | v2 | `ed070ff472e108c2` | `e72e6aedf9a33d3b` | 41.0 | 12.3% | 12.2% |

Hashes are the first 16 hex digits; the full values are in the stage manifest
and in each run's provenance. v1 = Courtship / Dash / Chase / Wrap ...;
v2 = quick circle / incomplete qc / attack / attempted att / follow / wrap ....
In every one of the 13 recordings each measured (non-interpolated) position of
the review package equals the chain slot of the same index, so the ID-pass is
read onto the chain directly.

Input checks made before registration (inventory, not results):

- Annotated males agree with ID-pass names on the training recordings: during
  every male-to-female quick-circle-type bout the annotated male is the nearer
  male (37/37, 52/52, 13/13, 13/13).
- Attack-type bouts fall disproportionately inside the reviewer's unusable
  intervals: on the four training recordings 28 of 102 attack-type bouts have
  no usable frame because the review names no fish there, against 1 of 119
  quick-circle-type bouts. The full table is produced with the results.
- Bout durations differ by vocabulary: Dash 0.17-0.20 s (median), attack and
  attempted att 0.06-0.09 s (10-15 frames); Courtship 1.5-2.2 s, quick circle
  and incomplete qc 1.0-1.4 s.

## Design

The registered design is [DESIGN.md](DESIGN.md) (version 2, frozen), with the
machine-readable job and task lists in `design/` and their hashes and time in
`design/design_registration.json`. Version 1 and the scripts it hashed are in
`design/v1/`, unchanged (every file there matches the hash in
`design/v1/design_registration.json`).

Registration history:

| Version | Registered (UTC) | What happened |
| --- | --- | --- |
| 1 | 2026-11-14T00:29:20Z | Shown to the supervisor. Not run on any test or holdout recording. |
| 2 | 2026-11-14T08:14:46Z | Supervisor's review received 16:54 JST: proceed, with changes. Registered before any test or holdout recording was scored or clustered; then run. |
| 2 + amendment 1 | 2026-11-14T09:20:37Z | Frames of behaviours outside the three groups left out of fitting and evaluation, as the request states. Made **after** the registered test results had been seen. `design/amendment_1/`, `s12_amendment_1.py`. |

What version 2 changed (full text in DESIGN.md, "Changes from version 1"):
settings of the main analyses are chosen across training *trials*, not
recordings; H5 keeps a four-arm comparison at identical settings; results
without score smoothing, pose versions on identical frames, and the retention
of the original bouts are reported alongside; the fish-versus-vocabulary
contrast, the identity-free detector and the partial holdout carry explicit
scope limits.

Scripts, in order:

| Script | Purpose |
| --- | --- |
| `s00_stage_inputs.py` | copy and hash the inputs |
| `s01_register_design.py` | write and stamp the job and task lists |
| `s02_build_dataset.py` | named three-node poses, masks, bout table with usability |
| `s03_infomap_jobs.py` | transition matrices and Infomap (Q1, Q3, partitions) |
| `s04_pca.py` | principal components and filled points (Q2) |
| `s05_detection.py` | detectors and the fixed evaluation (Q4-Q6) |
| `s06_identity_free.py` | what excluding unusable intervals does to a distance detector |
| `s07_cluster_behaviour.py` | annotated frames over Infomap clusters (H3) |
| `s08_tables.py` | reporting: flatten run outputs into tables |
| `s09_figures.py` | reporting: figures from the tables |
| `s10_claims.py` | reporting: `claims.csv` |
| `s11_publish.py` | copy results to the output directory on shared storage |
| `s12_amendment_1.py` | stamp amendment 1 and write its task lists |
| `s13_comparison.py` | reporting: `comparison_with_jingyi.csv` |

`bc_common.py`, `bc_states.py`, `bc_detect.py` hold the shared code. Reusable
pieces stay in this folder; promotion to `src/medaka3d/` is the supervisor's
decision. `igraph` 1.0.0 (and `texttable`) were installed into the project
`.venv` with `uv pip install` on the supervisor's instruction; `pyproject.toml`
and `uv.lock` are unchanged, so `uv sync` removes them.

## What was explored before registration (training recordings only)

Only K_1_1, K_1_2, P_1_1 and P_1_2 were clustered, scored or plotted. These
numbers shaped the design and are not results:

- Paper state at tau = 17 frames: 358 (female-male) and 250 (male-male)
  clusters at 500 trials; the partner-time-shift null gives 328 and 288, the
  time permutation one cluster. The largest cluster's share jumps between
  tau = 66 and 83 frames (female-male) rather than near 0.12 s.
- PCA: PC1 is the vertical direction for both pair types on all frames; the
  per-axis second moments of horizontal and vertical separation are similar;
  the review package's fill changes 1.2% of fish-frames.
- Detection out of fold: per-frame scores without smoothing detect no bout at
  the registered false rate, which is why a training-side smoothing window is
  part of the design; a network on six continuous variables beats the binned
  six-variable lookup for attacks; adding third-fish and temporal-order
  features did not help out of fold at 3000 training steps, so the training
  length is chosen on the training folds.

## Findings

Every number is in `claims.csv` with its split, `n_trials` and `n_recordings`;
the comparison with the earlier analysis is `comparison_with_jingyi.csv`. All
of it rests on four trials (twelve recordings) for the unsupervised parts and
three annotated trials (nine recordings) for detection: descriptive, not a
dataset-wide estimate. Detection numbers are after amendment 1.

Verdicts on the hypotheses: **H1 reproduced** (with a different reading),
**H2 reproduced** (the shuffle it beats does not test interaction), **H3
reproduced**, **H4 reproduced**, **H5 not reproduced** as stated, **H6 not
reproduced**.

**Q1 / H2. Paper baseline (3 variables, 20 x 20 x 20, tau = 0.102 s, 500 trials).**

- 209 clusters for female-male pairs and 171 for the male-male pair; 135 and
  111 cover 95% of time (paper: 56, of which 16 cover 95% of fight time).
- Against a time permutation the structure is clear: 0.67 of transitions stay
  in their cluster (0.011-0.013 for random labels), code length 9.58 / 9.81
  bits against 12.81 / 12.86.
- Against a partner shifted by at least 60 s (each fish's own motion kept, the
  interaction removed) it is not: 182 against 197 clusters (female-male, 20
  trials), 155 against 171 (male-male), retention 0.674 against 0.672, code
  length 9.71 against 9.59 bits. The two differ at longer lags: at 0.40 s the
  largest cluster holds 0.32 of time against 0.16, and the slowest implied
  time scale is 5.2 s against 3.2-3.4 s (female-male).
- Lag: the count falls from 1,783 / 1,572 at 0.018 s to 71 (female-male,
  0.40 s) and 66 (male-male, 0.30 s), then rises. The paper's rule (largest
  cluster jumps) gives tau = 50 frames (0.30 s) for female-male pairs, where
  500 trials give 82 clusters, 31 covering 95% of time; for the male-male pair
  the largest cluster grows gradually and no step meets the rule.
- Sensitivities (20 trials, female-male / male-male): triangulated-only poses
  204 / 171; on identical frames smoothed 228 / 176 and triangulated-only
  204 / 162; reviewer start 212 / 178. Two seeds at one setting differ by up
  to 20%, so these are within the run-to-run spread. One trial alone (three
  recordings): 314-452 / 188-425.

**Q2 / H1. Principal components.**

- All frames, twelve recordings pooled: PC1 57.3% (female-male) and 53.5%
  (male-male) is the vertical direction (squared projection 0.98 / 1.00), PC2
  37.6% / 40.8% the horizontal one. Per recording PC1 is vertical in 10 of 12
  for each pair type and horizontal in the other two.
- At close range PC1 stays vertical down to D < 40 mm (0.93 / 0.88 / 0.73 at
  D < 100 / 60 / 40 mm, female-male) and is neither direction below 20 mm. So
  H1 is not an effect of time spent far apart.
- But the fish do not spread more in depth than along a horizontal axis: the
  second moment per axis is equal (ratio 1.03, female-male) or larger
  horizontally (0.78, male-male). In the co-rotating frame the height
  difference is signed and the horizontal separation is a non-negative length
  whose variance leaves out its mean; var(dz)/var(dxy) is 1.49 / 1.29.
- Body bend: the last six components hold 0.02% of variance (0.39% at
  D < 20 mm). On identical frames the spectrum is the same for smoothed,
  triangulated-only, pre-fill and post-fill poses (PC1 share within 0.0006 at
  D < 40 mm). The review package's fill touches 1.0% of fish-frames; those
  frames bend more (bend SD 29 against 14 degrees) but are too few to matter.
  Lateral tail variance is about 10 mm^2 per fish against 12,500 mm^2 in
  total, so the absence is a matter of scale, not of the fill.

**Q3. Why the clusters fragment (tau = 0.102 s, 20 trials, female-male).**

- Data per state: with the paper grid, half the data gives 278 clusters and
  one eighth 497, against 197 with all of it.
- Time far apart: restricting to D < 100 mm gives 128, to D < 50 mm 81.
- Grid: 12 / 8 / 6 bins per variable give 116 / 89 / 69, and from 8 bins down
  the count no longer depends on the data amount (96 at one eighth).
- All three act, and they combine: 8 bins with D < 50 mm gives 24 clusters.
  The partner-shift null gives the same count in every condition, so the
  count reflects the state space and single-fish kinematics.

**H3. Behaviours over clusters (nine annotated recordings).**

- Paper state: the purest cluster is 0.18 quick circle (0.05 attack); eight
  clusters hold half of the quick-circle frames at purity 0.07. No cluster
  with at least 500 frames reaches 0.5.
- Six-variable state (described on K_1 + P_1, where it was fitted): 27
  clusters hold half of the quick-circle frames at purity 0.20; ten small
  clusters exceed 0.5 and together hold 16% of the frames (male close and
  fast, female slow); none exceeds 0.2 for attacks.

**H4. Quick-circle type (female-male pairs; AP on unsmoothed scores).**

| Held-out trial (fish unseen) | Evaluable / original bouts | distance | 3-var state | 3-var clusters | 6-var state | 6-var clusters | 6-var network |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K_1, AP (chance 0.022) | | 0.089 | 0.116 | 0.127 | 0.166 | 0.191 | 0.320 |
| K_1, bouts detected | 130 / 137 | 2 | 6 | 0 | 61 | 23 | 99 |
| P_1, AP (chance 0.007) | | 0.094 | 0.120 | 0.104 | 0.179 | 0.161 | 0.255 |
| P_1, bouts detected | 38 / 45 | 3 | 7 | 3 | 28 | 23 | 24 |
| E_1, AP (chance 0.002) | | 0.019 | 0.025 | 0.023 | 0.055 | 0.036 | 0.062 |
| E_1, bouts detected | 17 / 21 | 2 | 6 | 2 | 10 | 5 | 1 |

- The six-variable state beats distance on every held-out trial; clusters do
  not beat their states (fewer bouts on all three trials, AP higher on one).
- Realised false rates were 0.08-0.85 per pair-minute against a training-side
  target of 0.5. Every model chose the longest smoothing window (2 s);
  **without smoothing no quick-circle bout is detected** at the target rate
  (0-1 per trial), so bout counts rest on that window while AP does not.

**H5. Attack type, four arms at identical settings (all three pairs).**

| Test trial | Evaluable / original | six variables | + third fish | + temporal order | + both |
| --- | --- | --- | --- | --- | --- |
| K_1 held out, bouts | 38 / 54 | 4 | 9 | 22 | 23 |
| P_1 held out, bouts | 82 / 109 | 17 | 40 | 71 | 72 |
| E_1 held out, bouts | 13 / 19 | 0 | 1 | 7 | 8 |
| K_1 / P_1 / E_1 held out, AP | | 0.13 / 0.46 / 0.19 | 0.10 / 0.31 / 0.14 | 0.15 / 0.36 / 0.31 | 0.15 / 0.34 / 0.29 |

- Temporal order alone gives most of the gain; adding the third fish to it
  adds 1 bout per trial. The interaction (both - order) - (third - base) is
  0, -4 and -22 bouts. In split J on the male-male pair the four arms find
  10 / 15 / 22 / 30 of 54 bouts.
- AP does not always follow: on P_1 the base arm has the highest AP (0.46).
  Realised false rates differ between arms (0.1-1.3 per pair-minute), so bout
  counts are not at equal false rates.
- Without smoothing (1000 steps) the picture is the same: 15 / 14 / 20 / 18,
  34 / 50 / 55 / 54 and 1 / 2 / 7 / 7.
- Distance alone finds no attack bout on any held-out trial; the paper state
  finds 0, 7 and 1 (K_1, P_1, E_1).

**H6. Fish absent from training.**

- Every leave-one-trial-out number above is on unseen fish: 47-74% of
  evaluable quick-circle bouts (six-variable state) and 58-88% of attack bouts
  (network with both blocks), at realised false rates of 0.3-1.1 per
  pair-minute.
- Split J: E_1 (unseen) 12 / 17 quick-circle bouts with the state against
  49 / 59 for the training fish on day 3; attacks 5 / 13 against 35 / 48.
- E_1 has the lowest AP everywhere (0.05-0.07 for quick circles), with a base
  rate of 0.2% of frames against 2% in K_1: about 25 times chance, no lower a
  lift than on the other trials.
- Fish against vocabulary (one trial per cell, settings chosen inside one
  trial, descriptive): trained on P_1 alone the network finds 40 / 44
  quick-circle bouts on K_1_3 and 13 / 17 on E_1 (other fish, other
  vocabulary; false rate 1.5-1.6); trained on K_1 alone 7 / 15 on P_1_3 and
  3 / 17 on E_1 (other fish, same vocabulary). No cell has the same fish with
  the other vocabulary, so the two cannot be separated.
- One training recording instead of two changes little for K_1 (26-28
  against 29 of 44) and more for P_1 (6-10 against 14 of 15).
- Narrow definitions (P_1 only, 10 and 8 evaluable bouts): quick circle alone
  9 / 10 and attack alone 4 / 8 with the six-variable network, which still
  beats distance in AP (0.23 against 0.10; 0.13 against 0.04).

**Exclusions.**

- Of 182 attack-type bouts in the nine recordings 133 are evaluable (73%); 41
  lie wholly inside identity-unusable intervals and 8 before 300 s. Of 203
  quick-circle-type bouts on female-male pairs 185 are evaluable (91%; 16
  before 300 s, 2 identity). Recall against the original bouts is in
  `claims.csv` (`recall_original`).
- Identity-free distance score (tank level): attack-type frames are 1.19% of
  the frames the review leaves unnamed against 0.13% of the named ones; 23%
  of all attack frames lie in the 3% of time without names. Quick-circle
  frames are not denser there (1.3% against 2.4%). This says the excluded
  intervals are where attacks concentrate; it does not say what a pair-level
  detector would do there.
- Reviewer start instead of 300 s (split J): same ranking of models; 10 more
  quick-circle bouts and 5 more attack bouts become evaluable.
- Pose versions on identical frames (split J): the same model ranking. With
  triangulated-only poses the network's AP is lower for quick circles on all
  three test trials (by 0.01-0.08) and mixed for attacks (-0.03 to +0.04).
- Amendment 1 changed P_1 most (33-45 pair-minutes of `follow` left out per
  three recordings; quick-circle AP of the state 0.12 -> 0.18 with P_1 held
  out) and K_1 and E_1 hardly at all. No verdict changed
  (`tables/amendment_1_effect.csv`, `pre_amendment_1/`).

**Holdout (K_2_1, partial review; counts only).** 3 quick-circle-type and 2
attack-type bouts are evaluable in 4.7 and 8.1 usable pair-minutes. Trained on
split J: 2 of 3 (state), 1 of 3 (network), 2 of 2 attacks (network with all
blocks). No conclusion is drawn from five bouts.

Figures are under `figures/` in the output directory; each title states what
it shows.

## Attempts and changes

| Date (JST) | Change or attempt | Evidence | Outcome |
| --- | --- | --- | --- |
| 2026-11-14 | First dataset build stopped at E_1_1 | the copied 0.995 match guard of the six-recording adapter | E_1_1's package interpolates 1.0% of positions across chain gaps; all measured positions match. Guard changed to "measured positions match and same index" in `s02_build_dataset.py`. |
| 2026-11-14 | BORIS files without START/STOP events (G_1) broke the bout parser | traceback | Empty bout tables handled. |
| 2026-11-14 | Per-frame scores, no smoothing | 0 bouts detected out of fold at 0.5 false intervals per pair-minute | Smoothing window chosen on the training side added before registration. |
| 2026-11-14 | Threshold search over 400 quantiles on full arrays | minutes per model | Replaced by a search over the top 5% of scores (250 quantiles), verified equal to the dense count. |
| 2026-11-14 16:54 | Supervisor's review of design version 1 | review message | Version 1 archived in `design/v1/` (hashes verified) before any file was edited. |
| 2026-11-14 | Version 2 code paths (trial-level folds, fold-specific partitions, rows for every window and training length, `raw` pose and common frames, test branch) run end to end on the four training recordings only, with K_1_2 and P_1_2 standing in as "test" | `explore/smoke2` in the local stage | All paths ran. No test recording was read. |
| 2026-11-14 17:14 | Design version 2 registered | `design/design_registration.json` | 452 Infomap jobs, 28 detection tasks, 6 holdout tasks. |
| 2026-11-14 17:41 | Follow-up job required by the registered tau rule | `design/infomap_jobs_taustar.json` (written after the sweep; not part of the hashed lists) | The rule gives tau-star = 50 frames for female-male pairs and no value for the male-male pair, so one job, `q1_FM_taustar_t500`, was added as DESIGN.md prescribes. |
| 2026-11-14 | Reporting scripts written after registration: `s09_figures.py`, `s10_claims.py`, `s11_publish.py`, `s13_comparison.py` | script hashes in the provenance sidecars | They read the outputs of the registered scripts only. Every file hashed at registration (`s00`-`s08`, `bc_*.py`, `config.toml`, `DESIGN.md`, the job and task lists) still matched its hash after the registered runs. |
| 2026-11-14 18:16 | Own results (registered design) saved to the output directory | `MANIFEST.json`, `bc_publish.provenance.json` | 1,032 files. The earlier analysis' report and tables were opened only after this. |
| 2026-11-14 18:20 | **Amendment 1.** While explaining a gap to the earlier analysis (its report says frames of other behaviours are "unknown, not evaluated"), the request's rule "follow, chase, approach etc. are excluded from the evaluation" was found to have been implemented as "background" in versions 1 and 2 | `design/amendment_1/amendment_registration.json`; in P_1_3 `follow` covers 1,457 s of one female-male pair | Rule corrected in `bc_detect.py`, `s05`, `s06`, `s07` (their registered hashes no longer match; the registered versions are in `design/v1/` for version 1 and in the provenance of the registered runs). All 28 detection tasks, the holdout, the identity-free and the cluster-behaviour read-outs were re-run (`run_amendment_1/`). Registered results kept in `run/` and `pre_amendment_1/`. `s08_tables.py` gained `--amend` and the before/after table. |
| 2026-11-14 | Checked after the run: does any verdict depend on amendment 1? | `tables/amendment_1_effect.csv` | No. P_1 numbers rise (AP of the six-variable state on P_1_3 0.13 -> 0.22), K_1 and E_1 barely move. |

## Limitations

- Three annotated trials, four for the unsupervised parts. Recordings of one
  trial are repeated measures; every held-out number is one trial.
- **Amendment 1 was made after the registered test results had been seen.**
  It applies a rule the request fixed, changes nothing else, and no verdict
  differs between the registered and the amended numbers; both are kept.
- Realised false rates on test recordings (0.1-1.3 per pair-minute) differ
  from the training-side target of 0.5 and between models, so bout counts of
  two models are not at equal false rates. AP is threshold-free.
- Quick-circle bout counts depend on a 2 s smoothing of the score, chosen on
  the training side; without it none is detected at the target rate.
- 27% of attack-type bouts are not evaluable (23% because the review names no
  fish there, 4% before 300 s); attacks concentrate in exactly those intervals.
- One reviewer per ID-pass, one annotator per BORIS file, two annotation
  vocabularies; fish and vocabulary are confounded, and trial is confounded
  with the detector run (K_1: uncapped s16; others: S14).
- The partner-shift null keeps tank geometry and each fish's motion; it does
  not keep slow joint drifts (both fish near the same wall), so "no
  difference at 0.1 s" is about fast structure.
- The six-variable partition used for H3 is described on the recordings it
  was fitted on.
- The holdout is five bouts.
- M1/M2 are not known to be the same males across days; no model uses which
  male is which.

## Next step

For the supervisor's discussion with the collaborator; open decisions are not
taken here. Candidates, each a single computation:

1. Bout-level recall of the four attack arms at equal *realised* false rate
   on the test recordings (separates a feature effect from an operating-point
   shift).
2. The partner-shift null for the six-variable state and at tau-star.
3. The four arms refitted as lookups on binned variables (tests whether the
   earlier "only when combined" comes from the model class).
4. A second reviewer on the identity-unusable intervals of one recording, to
   recover attack bouts there.
