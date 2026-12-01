# Independent findings: Astra

Independent results completed before numerical comparator access. Written 2026-11-14T03:25:56.604580+00:00.
The three trios, not the nine recording days or millions of frames, are the
biological units. The primary split has two known trios on new days and one
unseen trio. This report does not establish population-wide behavior rules.

## Independent H1-H6 assessment

| hypothesis | independent_verdict | qualification |
| --- | --- | --- |
| H1 | Reproduced globally; not at the closest range | Final filling is not sufficient to explain the global ordering. Upstream reconstruction effects remain unresolved. |
| H2 | Reproduced with a null-model qualification | Temporal persistence, state occupancy and discretization contribute; no biological maneuver count is established. |
| H3 | Supported for the paper-state baseline; not a universal literal claim | Purity depends on representation and support. Enrichment is not an exclusive validated behavior class. |
| H4 | Partially reproduced | Frame ranking does not imply useful calibrated bout detection. A universal no-benefit claim about clustering is unsupported. |
| H5 | No robust joint-only gain in the registered representation | The registered focal pair is M-M and the third fish is F. This does not directly test an F-M focal representation with the rival male as third fish. |
| H6 | Not supported as a universal unseen-fish failure | Only three trios are available. Vocabulary, prevalence, training amount and fish effects are not fully separable. |

The assessment above is saved before opening the requested numerical comparison
files. It concerns this registered implementation and its declared support.
The later comparator table must distinguish agreement in direction from equality
of definitions, coverage, models or numeric values.

## Q1 and Q3: dynamical partitions depend on scale and support

At 20 x 20 x 20 states and a 0.10-second lag, the training graph has 365 F-M
clusters and 268 M-M clusters, compared with the paper's reported 56. Their
largest occupancy fractions are 0.0393 and 0.0267. Native acquisition-clock
sampling of the same filtered coordinates gives 362 and 260 clusters.
The number is not monotone in lag: F-M decreases from 1,823 at 0.02 seconds to
251 at 0.20 seconds, then rises to 555 at 1 second. Optimizer seeds also change
the partition; inspect `partition_stability.csv`, not only the cluster count.
Longer lags require longer continuously valid intervals, so retained transition
counts also change. The lag sweep is not a constant-transition-budget experiment.

| key | clusters | occupied_states | transitions | largest_time_fraction |
| --- | --- | --- | --- | --- |
| Q3_FM_grid5 | 67 | 125 | 1143950.0000 | 0.0861 |
| Q3_FM_grid10 | 140 | 1000 | 1143950.0000 | 0.0367 |
| Q3_FM_grid20 | 365 | 7875 | 1143950.0000 | 0.0393 |
| Q3_FM_close20 | 64 | 698 | 87984.0000 | 0.0975 |
| Q3_FM_matched_close20 | 605 | 4968 | 87984.0000 | 0.0223 |
| Q3_MM_grid5 | 53 | 125 | 562898.0000 | 0.0582 |
| Q3_MM_grid10 | 103 | 999 | 562898.0000 | 0.0285 |
| Q3_MM_grid20 | 268 | 7864 | 562898.0000 | 0.0267 |
| Q3_MM_close20 | 85 | 773 | 16644.0000 | 0.0824 |
| Q3_MM_matched_close20 | 457 | 3787 | 16644.0000 | 0.0099 |

Close-range and all-distance controls have exactly matched transition budgets
within each recording/pair stream. Close range also reduces occupied state space,
so this contrast does not isolate a behavioral cause. Block sampling is stratified
by recording/pair and retains the same fraction of eligible 30-second blocks;
it does not equalize the number of usable transitions across recordings.
The 100% block arm adds boundaries and therefore differs from the unbroken
primary baseline. Grid, sample amount and distance all contribute to subdivision.
Both primary baseline graphs have one weakly connected component: the many
Infomap communities are not simply hundreds of disconnected graph components.
`q3_frozen_partition_transfer.csv` applies all 38 fixed Q3 training maps to each
primary test recording at all/20/40-mm scopes. It reports coverage and occupancy
without refitting. This A10 export is descriptive and does not turn the K/P
new-day tests into unseen-trio tests or repeat the full Q3 fitting sweep per trio.
The paper-processed 20-bin maps assign at least 99.84% of geometry-valid test
frame occupancy in every recording/pair type. This establishes broad state-space
overlap, not successful behavior detection or identical conditional dynamics.

Observed transition MI exceeds state-order shuffles but not independent shifts
of the three state variables. The latter preserve much temporal structure.
The matched observed retention excess nevertheless exceeds all 19 variable-shift
values: F-M 0.6659 versus null mean 0.6570 (range 0.6532-0.6608), and M-M
0.6446 versus 0.6323 (0.6294-0.6407). These statistics answer different questions;
the shifted null does not establish that every form of interaction structure
has disappeared. It also changes the simultaneous joint state distribution.
Read `null_information_summary.csv` and `null_partition_summary.csv` together:
raw within-cluster retention can be high under a shuffle because nearly all
occupancy enters one large cluster. Retention above independent cluster marginals
is the appropriate reported contrast. Nineteen randomizations give a minimum
one-sided conditional Monte Carlo p of 0.05; they are not biological-replicate
tests, and no population significance claim is made.
The partition-independent MI table uses all transition counts; graph-fit MI
uses the graph after removal of no-outgoing states, so small numerical
differences between these two exports are expected and explicitly scoped.

The JS regime procedure imposes a two-branch cut. M-M branch distances are
112.86 and 114.52 mm; the branches are not validated fighting/non-fighting states.
The regime never gates short attacks. Cluster coverage is exported without
forcing 16 clusters or assigning ten zebrafish maneuver names.

## Q2: global depth organization is not a universal close-encounter mode

| pair_type | cutoff_mm | pc | variance_fraction | r2_signed_height | r2_horizontal_distance |
| --- | --- | --- | --- | --- | --- |
| FM | all | 1 | 0.5804 | 0.9713 | 0.0667 |
| FM | all | 2 | 0.3710 | 0.0280 | 0.9311 |
| FM | 20 | 1 | 0.3192 | 0.0244 | 0.0018 |
| FM | 20 | 2 | 0.2294 | 0.1087 | 0.1401 |
| FM | 40 | 1 | 0.3081 | 0.8741 | 0.2280 |
| FM | 40 | 2 | 0.1774 | 0.0009 | 0.0405 |
| MM | all | 1 | 0.5897 | 0.9993 | 0.0000 |
| MM | all | 2 | 0.3576 | 0.0000 | 0.9974 |
| MM | 20 | 1 | 0.2449 | 0.0001 | 0.0000 |
| MM | 20 | 2 | 0.2094 | 0.0818 | 0.0000 |
| MM | 40 | 1 | 0.2319 | 0.9089 | 0.0000 |
| MM | 40 | 2 | 0.1857 | 0.0533 | 0.0000 |

All-distance ordering persists in each trio's local refit and in the redundant
18-coordinate sensitivity. Symmetrizing the two male orders sharpens the
height/distance separation; the single-order diagnostic retains the broad order
with more mixing. M1/M2 are not claimed to be the same physical male across days.
At 40 mm the leading depth association remains, while at 20 mm it largely
disappears. This supports a distance-scope explanation of the global PCA.
A 3D-distance cutoff itself bounds vertical separation, however. The contrast
demonstrates conditional covariance, not that a social interaction causally
removes depth organization. Distance-matched annotated and unannotated encounters
would distinguish a behavioral interpretation from this geometric truncation.

Final filling barely changes global matched-frame covariance, but the near-range
bend SD changes more: F-M first-fish SD is 0.1711 to 0.1627 rad within 20 mm.
See A9's exact paired-support table; the original near-cutoff implementation
selected two to four different ordered training frames and remains archived.
Adding frames available only after filling is a different contrast. F-M support
within 20 mm expands from 168,534 to 181,168 ordered frames; bend SD becomes
0.1762/0.2032 rad for the male/female, compared with 0.1711/0.1756 before filling.
Thus the expanded sample can show more bending variation even when filling
slightly reduces variation on identical frames. Global PC1 variance fractions
remain 0.5794/0.5875 for expanded F-M/M-M data, so the global ordering persists.
The paper-processing arm reduces near-range bend SD further, but also changes
sampling and available support; it is not an isolated filter-only intervention.
The available pre-fill nodes already include upstream reconstruction processing.
Their comparison cannot rule out an earlier body-model effect. Unsigned curvature
also need not correlate linearly with coordinate PCs, so small PC correlations
are not proof of absent bending.

## Q4: enriched clusters, ranking and detected bouts are different results

| recording | cluster3 | cluster6 | distance | distance3d | state3 | state6 |
| --- | --- | --- | --- | --- | --- | --- |
| E_1_1 | 0.0138 | 0.0191 | 0.0102 | 0.0068 | 0.0142 | 0.0099 |
| E_1_2 | 0.0223 | 0.0161 | 0.0099 | 0.0095 | 0.0146 | 0.0199 |
| E_1_3 | 0.0211 | 0.0571 | 0.0204 | 0.0151 | 0.0236 | 0.0742 |
| K_1_3 | 0.1724 | 0.2381 | 0.0780 | 0.0861 | 0.1463 | 0.2857 |
| P_1_3 | 0.1710 | 0.1292 | 0.0440 | 0.0737 | 0.1335 | 0.1261 |

These are recording AP values on matched evaluation support; recording-specific
chance is in `primary_recording_metrics.csv`. Broad-label six-variable states
usually improve ranking over distance, while clustering can help a three-variable
state or hurt a six-variable state, depending on the recording. Do not replace
this with a universal claim that Infomap never helps.
The primary binned distance lookups have no nonempty threshold accepted before
the first 0.5-false-interval/pair-minute exceedance. Their threshold is therefore
infinity and the achieved training rate is zero, not exactly 0.5. Their zero
bout count must be read as this calibration outcome, not as proof that distance
carries no ranking information. All achieved training and test rates are saved.

The paper-state training partition spreads 95% of QC frames over 44 clusters
and 95% of attack frames over 42 clusters. Six-variable F-M cluster 48 contains
ten training frames from one bout, all QC; its one known-trio test frame and
16 unseen-trio test frames contain no QC. Cluster 597 is a more supported
association: training purity 0.646 across 37 bouts and two trios, known-trio test
purity 0.700, unseen-trio purity 0.170. These are descriptive, training-selected
examples, not detector selection or validated maneuver names.
Purity also depends on target prevalence, so its cross-trio drop alone does not
establish a change in the fish's movement repertoire.
For attack, the maximum training purity is 0.117 in the paper-state partition,
0.500 in the native three-variable partition (one positive bout), and 0.250 in
the native six-variable partition (three positive bouts across two trios).
The six-variable partition requires 186 clusters to cover 95% of eligible attack
frames. Occupied clusters on annotation-eligible support are distinguished from
the total number of communities in the geometry-only training graph.

Literal narrow definitions are evaluable only in P_1_3 among primary test days:
four QC bouts and five attack bouts for categorical support. Narrow QC AP is
0.0327 for distance and 0.0366 for the six-variable state. K/E use courtship/dash;
their narrow AP is undefined, not zero. This sensitivity cannot confirm a strong
cross-trio conclusion under a common literal vocabulary.

## Q5: joint third-fish/history gains are heterogeneous

| recording | both | pair | retrospective | third | time |
| --- | --- | --- | --- | --- | --- |
| E_1_1 | NA | NA | NA | NA | NA |
| E_1_2 | 0.2909 | 0.0875 | 0.2865 | 0.1515 | 0.1757 |
| E_1_3 | 0.3383 | 0.1801 | 0.1984 | 0.0803 | 0.3273 |
| K_1_3 | 0.0646 | 0.0896 | 0.0730 | 0.1018 | 0.0663 |
| P_1_3 | 0.3554 | 0.4674 | 0.2475 | 0.3342 | 0.3691 |

| test_relation | method | detected_bouts | evaluable_bouts | test_false_intervals_per_pair_minute |
| --- | --- | --- | --- | --- |
| same_trio_new_day | both | 2 | 28 | 0.5255 |
| same_trio_new_day | pair | 0 | 28 | 0.1672 |
| same_trio_new_day | retrospective | 9 | 28 | 0.6927 |
| same_trio_new_day | third | 1 | 28 | 0.1911 |
| same_trio_new_day | time | 1 | 28 | 0.3344 |
| unseen_trio | both | 0 | 11 | 0.0437 |
| unseen_trio | pair | 0 | 11 | 0.0437 |
| unseen_trio | retrospective | 3 | 11 | 0.3354 |
| unseen_trio | third | 0 | 11 | 0.2187 |
| unseen_trio | time | 0 | 11 | 0.2333 |

The four factorial arms use identical support, classifier settings and training
calibration rules. The focal attack pair is M-M, with F as the third fish.
There are 73 original M-M attack-family bouts in the primary test recordings,
39 with any usable factorial frames, and 27 retaining at least half of the
original annotated frames. The two combined-model detections satisfy that
additional coverage condition; the retrospective diagnostic falls from 12/39
to 9/27 under it. The complete exclusions remain part of the source-bout audit.
Female-centered orbit information consequently enters the combined arm only.
This is not a direct implementation of an F-M focal pair with a rival male added;
any collaborator comparison must retain that representation difference.

Future context is a separate offline diagnostic. It detects 12/39 primary attack
bouts, but three of those detections retain fewer than half of their original
annotated frames: two K_1_3 bouts retain only 2/14 and 3/12 frames, and one P_1_3
bout retains 2/7. The three detected E_1 bouts retain all their source frames.
Read the original-bout coverage sensitivity and actual false-interval rates.
The retrospective model does not consistently improve AP, and even the base
speed estimate uses a short symmetric difference; none of these arms is a
validated causal online detector.
Only the combined arm has this retrospective extension; a complete retrospective
2 x 2 factorial comparison was not performed. Its gain therefore cannot establish
that third-fish information is necessary once future pair responses are available.

The registered 17-frame score-smoothing sensitivity is another distinct result:
the combined model detects 15/27 usable bouts, or 11/21 after requiring half of
the original frames. Its training-calibrated threshold changes from 0.7365 to
0.1167 and usable-bout support shrinks from 39 to 27. K_1_3 has 2/2 detections
but 1.22 false intervals per pair-minute; P_1_3 has 9/16 and 0.408. E_1_2/E_1_3
have 2/6 and 2/3 with false rates 0.270/0.384, while E_1_1 has no attack annotation
and a false rate of 0.417. All four detected E bouts retain every source frame;
their durations exceed the score window. This is evidence against uniform
unseen-trio failure, but not a new selected detector or a full smoothing factorial.
Smoothing, eligible support and calibration change together, so the detection
gain alone is not evidence that short or missing bouts have become detectable.

## Q6: fish, annotation and calibration effects remain partly confounded

Primary six-variable QC mean AP is 0.2059 for the two known-trio test days and
0.0347 across E_1 days. The post-test A8 prior-standardization diagnostic reduces
some gaps without changing any score, threshold or bout count. It does not
establish identical annotation criteria. Training-bout budget controls and
learning curves show that training amount also matters; exposure balancing uses
weights, not a claim that equal numbers of unique frames were subsampled.

Whole-trial holdout results vary. Holding out P_1, the combined attack model
detects 18/47 usable bouts, but has 1.13 false intervals per pair-minute. Holding
out E_1 gives zero combined-model detections despite above-chance ranking.
Primary categorical bout detection can fail even on known-trio new days.
Thus neither zero bouts nor a low unstandardized AP alone identifies a fish effect.

K/E use courtship/dash while P uses quick circle/incomplete qc and
attack/attempted att. All post-300-second P_1_2 QC bouts overlap generic excluded
annotations under the frozen strict policy. A4 changes only that overlap
interpretation and is explicitly post-test exploratory. A2's optimistic training
resubstitution threshold raises both some detections and test false rates.
`implementation_sensitivity_contrasts.csv` pairs each saved registered or
exploratory sensitivity with the broad-label primary result. Changes can include
support, refitting and calibration; these within-Astra contrasts do not by
themselves establish the cause of any later between-implementation disagreement.

## Coverage, interpretation limits and next observations

Attack-annotated M-M frames have ID rejection fractions of about 21-29% across
trios, compared with 2-4% in their non-target-annotated frames. For F-M wrap the
corresponding annotated fractions are about 40-73%. The per-bout source and
per-model audits reconcile original frames, exclusions, usable frames and
detections. An evaluable bout can have only one usable frame under the specified
primary rule. No inference is made about detector success in the missing part.

`interpretation_alternatives.csv` gives competing explanations and one targeted
follow-up calculation or observation for each. Highest priorities are a shared
blind annotation protocol across trios, source-video review of excluded bouts,
raw-camera curvature checks, and a new untouched trio. G_1 has Ready/Jerk only,
so no eligible fresh behavior holdout exists in this delivery.

Unlabeled time is a provisional negative reference. Pre-fill coordinates are not
raw camera measurements. Three trios cannot separate all fish, vocabulary and
day effects. A broad commit lookup accidentally exposed collaborator design/code
before fitting; no collaborator analysis code was used, but perfectly isolated
reading history cannot be claimed. The numerical comparison boundary is recorded
separately. No E/G automatic-ID accuracy was scored and no progress report was
edited. See `EXECUTION_NOTES.md` for failures, restarts and unavailable checks,
and the actual final check logs for executed validation.
