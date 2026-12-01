# Independent behavior classification: Astra

Owner: research supervisor. Execution: Astra. Started **2026-11-14, Asia/Tokyo**.
Status: **Completed independent analysis, numerical comparison and scoped validation**. Updated 2026-11-14T03:35:50.394828+00:00.

Local outputs are under `_outputs/results/`. The shared delivery places
`claims.csv`, `comparison_with_jingyi.csv`, `figures/` and `tables/` directly
under configured `work_dir/analyses/behaviour_classification/Astra/`.
`FINDINGS.md` is the independent assessment saved before comparison;
`COMPARISON.md` explains the subsequent numerical comparison.
`RUNBOOK.md` gives reproduction commands and the layout of preserved evidence.

## Question, scope and output

Independently evaluate pair-configuration PCA, dynamical clustering, behavior
enrichment, pair-state detection, third-fish/temporal information and transfer
to different fish. Prioritize explanations in Q1-Q3 and Q6. Q4-Q5 are bounded
replication checks. Agreement with Jingyi's numbers is not a selection criterion.

This folder was copied from `analyses/_template/`; its synthetic fixture was
removed. All new calculations stay here by explicit user instruction. No shared
package, document, environment, branch, commit or push is changed. The only other
write destination is configured `work_dir/analyses/behaviour_classification/Astra/`.
Local inputs are in the existing Git-ignored `_outputs/inputs/`, inside this folder.

## Input inventory and versions

The read-only inventory found **27 specified C34 chains**, **12 complete ID-pass
reviews**, and **12 recordings with all three file types**. Only **nine recordings
have target behavior annotations**. File presence does not establish complete
negative behavioral annotation.

| Recording | C34 | Complete ID-pass | BORIS | Primary use |
| --- | --- | --- | --- | --- |
| 20251225_K_1_1_FCMC | yes | s16 | target labels | training |
| 20251225_K_1_2_FCMC | yes | s16 | corrected target labels | training |
| 20251225_K_1_3_FCMC | yes | s16 | target labels | same-trio test |
| 20260112_P_1_1_FCMC | yes | s14 | target labels | training |
| 20260113_P_1_2_FCMC | yes | s14 | BORIS filename starts 20260112 | training |
| 20260112_P_1_3_FCMC | yes | s14 | target labels | same-trio test |
| 20251220_E_1_1_FCMC | yes | s14 | target labels | unseen-trio test |
| 20251220_E_1_2_FCMC | yes | s14 | target labels | unseen-trio test |
| 20251220_E_1_3_FCMC | yes | s14 | target labels | unseen-trio test |
| 20251223_G_1_1_FCMC | yes | s14 | Ready and Jerk only | no target evaluation |
| 20251223_G_1_2_FCMC | yes | s14 | Ready only | no target evaluation |
| 20251223_G_1_3_FCMC | yes | s14 | Ready only | no target evaluation |

The other 15 chains are E_2, G_2, K_2, O_1 and P_2, three recordings each;
none has a complete ID-pass at the specified location. Their positions are not
promoted to supported identity trajectories. Full inventory and hashes:

- `_outputs/preflight/input_inventory.csv`: all 27 recordings, paths, extraction
  revisions, eligibility and chain/BORIS SHA-256.
- `_outputs/preflight/input_manifest.json`: original/cache paths, exact SHA-256,
  size and copy/source times for 205 shared files, approximately 2.90 GB.
- `_outputs/preflight/boris_version_comparison.csv`: selected versus asset hashes.
- `_outputs/preflight/astra_input_inventory.provenance.json`: provenance.
- `_outputs/training_input_checks/`: existing-loader checks, training only.

Inputs were copied once and rehashed locally. Before approval, test arrays
were copied only as bytes and BORIS inspection was limited to recording
identity and target-label presence. The frozen registration and test-opening
receipt precede all test feature/performance computation. G's labels were
inspected for holdout eligibility; its behavior features remain unopened.

BORIS is pinned to `archive/boris/` in `oist/medaka-mating-pipeline`, revision
`4f95aef4b8d4bbf4e54d9eaecebcc7e0a787b535` (2026-11-10 15:27:34 +09:00).
The available local `origin/batch-bottomup-pipeline` is a descendant with no
BORIS changes relative to that commit; no fetch/checkout occurred. K_1_2 SHA-256:
`66f4f80ad8074a661fdc7df0511d658189f2a0f250fa269c341370395e57fe92`.
Its asset copy is stale: 14 START/STOP rows differ in Subject, covering the six
courtship bouts and one wrap specified by the user. Other byte differences are
recorded without assuming semantic changes. P_1_2 is matched by the parsed
group/trial/day key and the supplied frame-mapping record; both names are retained.

Use lambda 0.767 C34-label from the specified chain, with per-file extraction
revision. Reuse `analyses/20261108_six_recording_identity/build_references.py`:
`load_package_positions`, `package_to_slots`, `id_pass_codes`, `to_slots`.
Require the CSV hash to match the review manifest, mutually unique position
matches within 1 mm, >=99.5% matching, and exact swap replay. All four training
recordings passed these contracts. Do not substitute appearance outputs or the
P_1_1 row-repaired rerun. Numeric slots never establish physical identities.

Supplemental nodes are from the same checksummed review NPZ: `nodes3d`,
`nodes3d_filled`, `node_source`, interpolation/despiking/orientation flags,
explicit frame, fish and node orders. Reuse the existing NPZ schema rather than
rebuilding reconstruction or identity. `nodes3d` is before final filling, **not
raw camera measurements**: robust and orientation processing may already be
present. Q2 cannot isolate every upstream body constraint from these arrays.

## Timing, support and exclusions

Primary window: `[300 s, recording end)` on top-camera acquisition time.
`frametimes.npy` row 0 contains one-based counters; array/C34/review indices are
zero-based. Verify origin, length, monotonicity and all three camera clocks.
The training check already establishes that acquisition time is not exactly
`frame / 166`. BORIS Time maps to source frame by `floor(Time * 166 + 0.5)`;
then index the acquisition clock. Check Image index agreement throughout.
Use inclusive START/STOP frames and preserve each original bout identifier.

Exclude unknown review intervals, explicit human danger intervals, affected
pose_bad fish, unmatched slots and missing required nodes. Machine warnings
inside accepted segments differ from human unusable marks. Never interpolate
identity. Break transitions, derivatives, plots and score runs at recording,
review-segment, local-track and validity boundaries; all intervening frames must
be usable. Do not concatenate surviving fragments as contiguous time.

Keep full post-300-s expected pair-time as the coverage denominator; separately
report usable pair-time, missing/rejected/unprocessed exposure and reasons.
Performance is conditional on its declared evaluable support. Sensitivities:
reviewer-start instead of 300 s; six-frame padding at review boundaries for the
documented old proxy seek error; and exclusion of P_1_2 `[235246,251093)` where
male identity remains disputed. Current review events have no swaps at those
instants. Do not automatically relabel them or score automatic identity.

## Literature and paper baseline: Q1

Reference: [O'Shaughnessy et al., PRX Life 2, 043006](https://doi.org/10.1103/PRXLife.2.043006),
Methods P, Q, U, V. Public author code was inspected for conventions only:
`figures_code/lib/coordinate_transformations.py` (blob
`cbf0863aca99f7c30a306668270ba8396425b620`) and `infomap_utils.py` (blob
`aa2d418f561453035cf0e067d7fd6dd68133dd20`). No author calculation is imported.
Publisher-indexed Methods were read; the publisher PDF was archived under
`_outputs/paper/` through its public Harvest endpoint after direct PDF access
returned 403. A local PDF text/rendering dependency is unavailable; no dependency
was installed to work around this.

1. State: pectoral-to-pectoral **3D** distance, 0-200 mm; two signed planar angles
   between each pectoral-to-mouth heading and its direction toward the partner.
   `atan2(cross,dot)`, angles in `[-pi,pi)`, 20 equal bins each, exactly 8,000
   states. Undefined headings/separations are missing. Distances >200 mm are
   reported out of range, never clipped. Include the final distance edge and
   wrap angular endpoints. F-M order is male/female; M-M uses both orderings
   with equal total weight per physical pair. No winner labels are inferred.
2. Paper-processing arm: head-pectoral <=12 mm and pectoral-tail <=25 mm;
   explicitly marked linear position filling for gaps <=0.05 s within one
   supported identity/local segment; resample at 100 Hz on acquisition time;
   order-2 Savitzky-Golay with 9 samples inside valid continuous stretches only.
   Remove four unsupported edge samples. Retain masks, report species-specific
   size exclusion, and compare a no-extra-fill, unfiltered raw-node arm.
3. Count every valid transition at 0.10 s (10 samples). Retain self-loops;
   remove no-outgoing-transition states, report lost mass and renormalize
   surviving rows. The directed graph uses row-normalized probabilities.
   An author tau-sweep script also has 21-distance-bin variants; those do not
   override the requested 20 x 20 x 20 baseline.
4. Infomap: **500 trials per fit**. Explicitly register Python `random` with
   igraph and seed immediately before each call. Primary seed 20261114;
   sensitivity seeds 20261115, 20261116. Never select partitions by matching
   56 clusters or maximizing test detection. Separate F-M and M-M training graphs.
5. Tau sweep: 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.50, 1.00 s; retain
   0.10 as primary. Report occupied states, transitions/state, components,
   cluster count, largest cluster by microstate fraction **and** time fraction,
   code length and within-cluster retention.
6. At primary tau, 19 within-recording/pair/segment state-order shuffles retain
   occupancy/masks. A second null independently circular-shifts each variable
   within segments >=10 s, offsets >=1 s from either end, preserving univariate
   temporal structure; report eligible exposure. Refit all null graphs with
   500 trials and fixed seeds. Also report transition mutual information and
   retention excess over independent marginals. A shuffle difference does not
   alone establish behaviorally meaningful clusters.

Secondary paper-style regime detection uses symmetric angular variables,
60-s windows at 30-s steps, >=80% valid exposure, Jensen-Shannon **distance** and
average linkage on training only. Fix a two-branch cut; name the lower-distance
branch an interaction regime, not proven fighting. Apply the 150-s merge/minimum
duration rule and two-second boundary refinement by nearest training window.
Show ambiguous dendrogram structure. This never gates short annotated attacks.
Report how many clusters cover 95% of the regime; do not force 16 or 10 clusters
or assign medaka meanings from zebrafish names. Apply frozen rules to test only
after approval. Native-rate lag matching is a declared sampling sensitivity.

## PCA and filling mechanisms: Q2

Covariance PCA in mm, **without z scoring**. Subtract pectoral midpoint; rotate
only about lab z to fix the planar pair axis. Retain 14 independent coordinates:
first fish pectoral x/z and both fish mouth/tail xyz. Separate F-M/M-M fits,
equal recording/pair weights. Training-fit axes supply confirmatory test
projections; per-trial refits are descriptive. Cross-day male names are not
treated as physical identity evidence.

Compare all valid frames and 3D separations <=20 and <=40 mm. Report eigenvalues,
loadings, squared correlations with signed height/horizontal separation, body
bend angles and denominators. Nearly equal eigenvalues make PC1/PC2 ordering
unstable; also inspect their joint subspace. For raw versus filled nodes, separate:

- changes on identical complete frames with identical weights;
- changes from including frames available only after filling;
- interaction with the paper's filtering.

Tabulate source categories and any changes to originally observed coordinates.
Repeat with all 18 centered coordinates as a representation-weighting sensitivity.
Do not call a selection effect a body-model effect. No new body model is fitted.

## Fragmentation mechanisms: Q3

On training data, change one factor at a time: (a) 10/25/50/100% of contiguous
30-s blocks, three fixed sampling seeds and equal recording contributions;
(b) all versus <=20/40 mm, both at natural size and matched transition budgets;
(c) 5/10/20 bins on identical transitions. Never bridge block boundaries.
Report occupied states, transitions/state, connected components, singleton and
cluster fractions alongside cluster counts. Compare close subsets with equally
small all-distance samples, and report state occupancy to distinguish data
quantity from distance scope. Registered contrasts are subsequently summarized
per held-out trial, without choosing settings from those results. The six-variable
representation is an additional contrast, not a replacement baseline.

## Behavior reference and pair detection: Q4

Broad vocabulary is exactly the user's: quick circle/incomplete qc/courtship;
attack/attempted att/dash; wrap separate. Normalize case and whitespace only;
export unmatched labels. Exclude non-target annotated behaviors such as follow,
chase and approach. Other target classes are negatives in one-versus-rest
evaluation. Unlabeled time is a provisional negative reference, not verified
absence. Narrow-definition sensitivity keeps quick circle and attack only,
masking dropped synonyms rather than changing them into negatives.

Primary supervised features use native-frame, unfiltered pre-fill package nodes.
This avoids erasing 0.05-s attacks with the paper's 0.09-s coordinate filter.
Compare paper-preprocessed inputs separately on common support. Primary score
smoothing is zero; 0.10-s averaging is a fixed sensitivity. Speed uses a 0.024-s
symmetric difference within a valid segment, with the actual time span recorded.

Compare distance only, paper state, six-variable state and each state's Infomap
clusters. Six variables: horizontal distance, signed height, two planar headings,
two 3D speeds. Fixed physical edges in config define 10 x 5 x 8 x 8 x 3 x 3 =
28,800 possible states; distance comparator uses identical horizontal edges,
with a secondary 3D-distance comparator. Categorical scores are
`(positive_frames + 20 * training_prevalence) / (frames + 20)`; unknown categories
receive training prevalence plus an explicit unseen-state flag. All maps,
priors and clusters fit only on the training side of each split.

Export class-conditioned cluster occupancy, cluster precision/enrichment and
numbers of clusters covering 50/90/95% of positive frames. Show supporting bout
counts and out-of-training persistence; a cluster holding one tiny bout does
not establish a behavior class.

**Frame metrics:** recording-level average precision (AP), grouping tied scores,
and target-frame prevalence on identical support. Report AP/prevalence when
defined. No-positive recordings have AP unavailable, not zero. Trial summaries
average recording metrics; show all three trials and their range, not biological
confidence intervals based on millions of adjacent frames.

**Bout metrics:** thresholds come from training-only leave-one-**trial**-out
predictions, refitting even unsupervised maps inside each fold. Target 0.5 false
intervals per unordered pair-minute. Scan unique scores from high to low; retain
the last threshold before the **first** rate exceedance. Counts can drop when
low-threshold intervals merge, so never exploit later low thresholds. Freeze
the achieved training rate/threshold before test evaluation. A false interval is
a contiguous above-threshold run with no target annotation frame; exclusions
break runs. Report test false rate, alarm-time fraction and predicted intervals.

Detect a bout when >=50% of its usable native frames exceed threshold. Primary
minimum is one usable frame, as requested; additionally require >=50% original
bout coverage in a sensitivity. Preserve original bouts across internal gaps.
For M-M, use the maximum directional score for the unordered pair, count its
exposure once and each original bout once. Actor-specific results are separate.

The per-bout audit records all exclusion flags and one ordered main reason:
before 300 s, outside annotation range, unresolved ID/unusable review, bad pose,
missing nodes, insufficient temporal context, partially usable, evaluable and
detected. Totals must reconcile. Compare loss by behavior and encounter status,
especially attack/wrap, and show partially retained bout coverage.

## Third fish and temporal information: Q5

Fixed 2 x 2 comparison with identical classifier and common frame support:
pair; pair+third; pair+time; pair+third+time. Use CPU histogram gradient boosting,
fixed parameters in config, no early stopping or test tuning, sine/cosine angles.
This supervised diagnostic is distinct from categorical lookup and Infomap.
All four arms are offline analyses: the base symmetric velocity difference uses
near-future coordinates. A past-only temporal window does not make the overall
detector causal or suitable for online use.

For attack the focal pair is male-male, third fish female; for courtship it is
male-female, third fish the other male. Static third-fish variables: distances,
signed heights and headings to both focal fish, speed, and distance asymmetry.
Past-0.10-s pair-only variables: nearest distance and its time, radial closing
speed peaks/order, bearing change, target speed response and heading change.
Absent peaks stay missing with indicators, never measured zero responses.

Orbit angle around the female over 0.50 s requires third-fish information for
a male-male pair, so belongs **only in the combined arm** there. Placing it in
time-only would invalidate the separation. For F-M it is pair-only. Separately
report an offline retrospective +/-0.10-s diagnostic, not a real-time detector.
Report factorial interaction `(both - third) - (time - baseline)` in AP and
bout detection, alongside false rates and denominators; this is not causal proof.

## Generalization and holdout: Q6

Primary training: K_1_1/K_1_2/P_1_1/P_1_2. Same-trio new-day test: K_1_3/P_1_3.
New-trio test: E_1_1/E_1_2/E_1_3. Also leave one whole trial out over K_1/P_1/E_1,
using all three days of retained trials, nested training-trial threshold
calibration. These overlapping evaluations are not independent replications.

Use `medaka3d.cohort.ExperimentId`. Here three trials are three distinct trios;
the current cohort module also recognizes repeated groups across trials, so
another trial of the same group would not establish unseen fish. M1/M2 cross-day
correspondence is unverified and is never used as a predictor.

Separate vocabulary (broad/narrow and per-label performance), training amount
(fixed 25/50/100% block learning curves and equal per-trial exposure), positive
training-bout counts, and unseen-state/feature support. Match positive-bout
budgets between training trials where feasible using whole-bout fixed-seed
subsampling, retaining negative exposure and recording changed priors. No test
subsampling or threshold changes. Fish, detector stratum and annotation style
can remain confounded; one unseen trio cannot establish general failure.

**No eligible fresh holdout exists:** G has no target labels, so it cannot be
treated as a verified negative holdout. Its behavior features remain unopened.
Other unused annotation files lack complete ID-pass. Do not relabel the already
used E recordings as a fresh holdout.

## Independence and access log

No collaborator feature intermediate was used for calculation, and no
collaborator analysis module was imported or executed. The requested
numerical summaries were opened only after the independent checkpoint. The
explicitly permitted `runs/behavior_features/README.md` was read for timing.
The previous identity README was read as requested; its identity results are
not behavior-classification evidence.

**Accidental exposure before design approval:** fetching commit 4f95aef to check
the BORIS correction returned a broad GitHub diff including collaborator notebook
and analysis-code changes. The visible response included design/code material
beyond BORIS and was truncated. A perfectly isolated reading history therefore
cannot be claimed. None of that code is used for computation, and no setting is
selected to match a collaborator number. Later access is path-limited to BORIS.
The requested numerical report/output directories were opened only after
the immutable independent-result checkpoint. The access receipts and
comparison-source checksums preserve that boundary.



## Approval, registration and execution

The user approved continuation after the Japanese design/dependency request.
The design and input manifest were registered at **2026-11-13T23:52:25.514771Z**
(2026-11-14 08:52 JST), before test opening. Immutable records are under
`_outputs/registration/v1/`; the historical config status flags are unchanged.

All **178 required Infomap fits** finished with 500 trials per fit, recorded
Python random seeds and independent output keys. All **699 recording evaluations**
were collected. Missing AP for recordings with no evaluable target is undefined,
not zero. The whole-trial and primary splits overlap and are not independent
biological replications. No eligible unused target-annotated trio exists.

Approved extra dependencies were isolated under `_outputs/deps/`, from verified
wheels. No shared environment or lockfile was changed by this session.
`AMENDMENTS.md` preserves A1-A10. A1/A3/A5/A9 document input or implementation
corrections; original outputs remain archived. A2/A4/A6/A8 are post-test
exploratory diagnostics. A7 matches null-control support. A10 is a descriptive
export of fixed training partitions on test data, not a new full Q3 sweep fitted
separately for every held-out trio. None replaces the frozen primary results.

## Results

| hypothesis | independent_verdict | qualification |
| --- | --- | --- |
| H1 | Reproduced globally; not at the closest range | Final filling is not sufficient to explain the global ordering. Upstream reconstruction effects remain unresolved. |
| H2 | Reproduced with a null-model qualification | Temporal persistence, state occupancy and discretization contribute; no biological maneuver count is established. |
| H3 | Supported for the paper-state baseline; not a universal literal claim | Purity depends on representation and support. Enrichment is not an exclusive validated behavior class. |
| H4 | Partially reproduced | Frame ranking does not imply useful calibrated bout detection. A universal no-benefit claim about clustering is unsupported. |
| H5 | No robust joint-only gain in the registered representation | The registered focal pair is M-M and the third fish is F. This does not directly test an F-M focal representation with the rival male as third fish. |
| H6 | Not supported as a universal unseen-fish failure | Only three trios are available. Vocabulary, prevalence, training amount and fish effects are not fully separable. |

Numerical anchors from the independent primary analysis:

- The paper-state baseline has 365 F-M and 268 M-M clusters at 0.1 s. In the
  F-M matched-budget contrast, <=20-mm frames give 64 clusters versus 605 at
  all distances, with exactly 87,984 transitions in each arm.
- At <=20 mm, PC1's squared association with signed height is 0.0244 for F-M
  and 0.000129 for M-M, despite the leading depth mode at all distances.
- Six-variable QC mean recording AP is 0.2059 on K/P new-day tests and 0.0347
  on E days. E is one unseen trio, and prevalence/vocabulary differ.
- Pair/third/history/both attack arms detect 0/1/1/2 of 39 usable M-M bouts
  from 73 original annotations. Actual false rates and source-coverage
  sensitivities accompany these counts; future context is a separate arm.
- A registered 17-frame score-smoothing sensitivity detects four E attack bouts
  with full source-frame coverage, while reducing overall usable-bout coverage.
  It remains a sensitivity result, not a detector selected on the test recordings.

For the numerical evidence, read `FINDINGS.md`, `claims.csv` and the recording-
and trial-level tables together. Each figure makes one claim and has its source
tables in `tables/figure_manifest.csv`. Coverage and bout-loss tables preserve
original annotations, evaluable counts and exclusions for every method.

## Numerical comparison after the freeze

Independent results were frozen at 2026-11-14 12:26:43 JST; comparator numerical
access began at 12:27:15 JST. `COMPARISON.md` and `comparison_with_jingyi.csv`
separate verified definition differences, effects tested within Astra and
unresolved explanations. The independent assessment above remains unchanged.

The global PCA ordering and broad QC state-ranking advantage agree in direction,
but the magnitude and close-range interpretation differ. The v6 parameter file
confirms single-order M-M PCA; Astra's primary uses both orders. The many-community
finding is shared, although state designs and null models differ. No stable
exclusive behavior class is established, and clustering is not uniformly harmful.

At the v8 FA0.5 operating point, attack counts are B 1/60, B+seq 3/60, T7+seq
26/60, T8+seq 3/60 and G8+seq 31/60. These have different coverage and model
definitions from Astra's 0/1/1/2 of 39 common-support bouts. The supplied v8
arms do not include a static-third-only comparison. Its G8 attack uses an M-M
base with female-relative context, so an F-M-versus-M-M focal mismatch is not
established for that particular arm. Its three E attack detections and four E
QC detections also qualify the universal unseen-fish-failure claim. See the
comparison's per-recording actual false rates and version-specific limitations.


The main explanatory contrasts are distance scope in PCA; data amount, distance
and grid resolution in clustering; state-order versus variable-shift nulls;
ranking versus fixed-threshold detection; vocabulary, target prevalence and
training-bout budget in transfer. They do not by themselves identify a unique
biological cause. `interpretation_alternatives.csv` lists competing explanations
and a distinguishing next calculation or observation.

## Validation and limitations

| check | exit_code | last_log_line |
| --- | --- | --- |
| ruff | 0 | All checks passed! |
| ruff_format | 0 | 70 files already formatted |
| pytest | 0 | 64 passed in 3.05s |
| git_status | 0 | ?? analyses/20261114_behaviour_classification_fable/ |

The final results notebook executed top-to-bottom in a fresh project
kernel. The whole repository pytest suite was not run. The scoped tests
cover analysis invariants, cohort structure and reviewed-identity loading;
they do not validate every upstream reconstruction or automatic-ID model.

Scientific export checks verify the 178 expected fits, seeds/trials, 699 evaluation
rows, original-bout accounting, no duplicated M-M bouts, threshold counts, matched
PCA support, conditional null denominators, pre-300-second masks, graph occupancy
fractions and the 570 fixed-partition transfer rows. Exact assertions and results
are in `checks/result_validation_final.json` in the evidence layout.

Material limits: only three trios and one primary unseen trio; vocabulary/trio
confounding; provisional negatives in unlabeled time; disputed P_1_2 identity;
unverified cross-day M1/M2 correspondence; disproportionate loss near attack/wrap;
pre-fill coordinates that already contain upstream processing; and the disclosed
accidental broad-diff exposure. The primary attack factorial uses M-M with F as
third fish, so it cannot directly adjudicate an F-M focal/rival-male mechanism.

Failures, scheduling-only restarts and unavailable checks are recorded in
`EXECUTION_NOTES.md`. No progress-report document or shared package was edited.
No E/G automatic-ID benchmark, branch switch, stash, commit or push was performed.

## Next step

Use a shared blinded annotation protocol across trios, inspect excluded bouts in
source video, compare curvature with upstream unconstrained observations where
available, and reserve a new trio for a genuinely untouched behavioral holdout.
Review the proposed wording changes in `tables/progress_report_revisions.csv`
before editing the progress report; this analysis does not edit that document.
