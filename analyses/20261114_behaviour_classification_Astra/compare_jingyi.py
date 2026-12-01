"""Compare saved independent results with post-freeze collaborator summaries only."""

import json

from runtime import HERE, OUT, TABLES, json_write, now, pd, provenance, sha


def main():
    folder = OUT / "comparison"
    opening = json.loads((folder / "comparison_opening.json").read_text())
    frozen = json.loads((OUT / "results/independent_checkpoint.json").read_text())
    if opening["independent_frozen_at_utc"] != frozen["frozen_at_utc"]:
        raise RuntimeError("Independent checkpoint mismatch")
    v6 = folder / "summaries/20261109_pca_origin_qc_abc_v6"
    v8 = folder / "summaries/20261110_trio_focalB_v8"
    own = pd.read_csv(TABLES / "primary_recording_metrics.csv")
    own_qc = own[(own.target == "quick_circle") & (own.pair_type == "FM")]
    own_att = own[(own.target == "attack") & (own.pair_type == "MM")]
    side = []
    for target, own_data in (("qc", own_qc), ("att", own_att)):
        source = v8 / f"03_results__{target}__base__test.csv"
        frame = pd.read_csv(source)
        for row in frame.to_dict("records"):
            side.append(
                {
                    "source": "Jingyi_v8",
                    "target": target,
                    "recording": row["video"],
                    "method": row["method"],
                    "AP": row["AP"],
                    "prevalence": row["pos_rate"],
                    "detected": row["bouts_found@FA0.5"],
                    "evaluable": row["bouts@FA0.5"],
                    "test_false_intervals_per_pair_minute": row["false_alarms_per_min@FA0.5"],
                    "support_note": "Source v8 support and calibration; not matched to Astra",
                }
            )
        for row in own_data.to_dict("records"):
            side.append(
                {
                    "source": "Astra_registered_primary",
                    "target": target,
                    "recording": row["recording"],
                    "method": row["method"],
                    "AP": row["average_precision"],
                    "prevalence": row["chance_prevalence"],
                    "detected": row["detected_bouts"],
                    "evaluable": row["evaluable_bouts"],
                    "test_false_intervals_per_pair_minute": row["false_intervals_per_pair_minute"],
                    "support_note": "Frozen primary support; training-trio OOF calibration",
                }
            )
    bouts6 = pd.read_csv(v6 / "03_abc_bouts__MM__tau7-sm5-prior50__test.csv")
    assert not bouts6.duplicated(["video", "pair", "start_frame", "end_frame"]).any()
    qc_means = (
        own_qc[own_qc.recording.isin(["K_1_3", "P_1_3"])]
        .groupby("method")["average_precision"]
        .mean()
    )
    rows = [
        {
            "hypothesis": "H1",
            "astra_value": "All-distance PC1/PC2 variance: FM 58.04/37.10%; MM 58.97/35.76%. "
            "Within 20 mm PC1 height R2: FM 0.0244, MM 0.00013.",
            "jingyi_value": "v6 centroid PC1/PC2: FM 57.3109/38.0265%; MM 60.3338/34.2549%. "
            "Absolute PC1-height correlations: FM 0.9824, MM 0.9263.",
            "agreement": "Global ordering reproduced; close-range generalization not supported",
            "verified_definition_differences": "v6 params explicitly use M1M2 only for MM PCA; "
            "Astra primary symmetrizes orders. Origin, weights and preprocessing also differ.",
            "tested_within_astra": "Single-order MM retains the leading order with more mixing "
            "(PC1-height R2 0.8734). Exact paired pre/post-fill global PCA barely changes. "
            "The 20-mm restriction largely removes leading height association.",
            "unresolved_possible_causes": "Upstream body constraints and geometric truncation "
            "versus behavior-specific covariance remain unresolved; do not assign the entire "
            "between-analysis difference to ordering.",
            "source": "v6 01_pca_side_by_side; 01d_three_origins; params.json",
        },
        {
            "hypothesis": "H2",
            "astra_value": "Paper 8000-state baseline: FM 365, MM 268 clusters; largest "
            "occupancy 3.93/2.67%. Native six-variable graphs: FM 1806, MM 1936.",
            "jingyi_value": "v3b six-variable full partitions: FM 1203-1858, MM 1343-1851; "
            "largest occupancy 1.1-2.5%; reported retention 0.26-0.37 versus about 0.001 null.",
            "agreement": "Many communities and state-shuffle structure reproduced; numeric "
            "counts/null effects are not directly comparable",
            "verified_definition_differences": "Jingyi 16129 six-variable states and 200 final "
            "Infomap trials versus Astra paper 8000 states/500 trials. Reported cluster-label "
            "shuffle differs from refitted state-order and variable-shift nulls.",
            "tested_within_astra": "More data, a coarser grid and near-range restriction each "
            "reduce fragmentation in the registered controls. MI exceeds state-order nulls "
            "but not variable shifts; retention excess remains modestly above all 19 shifts.",
            "unresolved_possible_causes": "The relative contributions to Jingyi-Astra counts "
            "cannot be apportioned without matched inputs and definitions. Counts do not "
            "establish a number of biological maneuvers.",
            "source": "v3b numerical report, sections 4-5; v6 params.json",
        },
        {
            "hypothesis": "H3",
            "astra_value": "Paper baseline 95% target coverage: QC 44 clusters, attack 42. "
            "A pure six-variable QC training cluster has only 10 frames/one bout and loses "
            "purity in test. Paper attack maximum training purity 0.117.",
            "jingyi_value": "v3b QC 50% coverage needs 18-43 clusters, depending on lag; "
            "MM attack 50% coverage about 30 clusters. Reported maximum QC score about 0.60.",
            "agreement": "No stable exclusive category supported; literal no-pure-cluster "
            "claim is too strong",
            "verified_definition_differences": "Different grids/lags, training versus test "
            "support, 95% versus 50% coverage, and raw purity versus shrunk posterior scores.",
            "tested_within_astra": "Training-selected QC cluster 597 has purity 0.646 "
            "(37 bouts/two trios), 0.700 on known-trio new days and 0.170 on E.",
            "unresolved_possible_causes": "Prevalence and annotation criteria can change "
            "purity without changing movement repertoire. No manual validation of maneuver "
            "identity was performed.",
            "source": "v3b numerical report, behavior enrichment sections",
        },
        {
            "hypothesis": "H4",
            "astra_value": f"K/P new-day mean QC AP: 3D distance {qc_means['distance3d']:.6f}, "
            f"six-state {qc_means['state6']:.6f}, cluster6 {qc_means['cluster6']:.6f}. "
            "Primary categorical models detect zero bouts at the OOF-calibrated threshold.",
            "jingyi_value": "v6 K/P mean QC AP: distance 0.122033, state 0.489796, "
            "tau25 cluster 0.401949; state detects 26/48 K and 5/18 P bouts at source threshold.",
            "agreement": "Broad-label ranking advantage partly reproduced, smaller in Astra; "
            "clustering never helps is not supported in either source",
            "verified_definition_differences": "Grid 16129 versus 28800, prior 50 versus 20, "
            "124-frame QC score smoothing versus none primary, exclusion/overlap rules and "
            "coverage differ. v3b/v6 threshold is not Astra's training-trio OOF FA rule.",
            "tested_within_astra": "Clustering improves some recording/representation APs. "
            "Literal-only P QC AP is 0.0327 distance versus 0.0366 state6. Reviewer-start, "
            "overlap, score smoothing and threshold diagnostics are separately saved.",
            "unresolved_possible_causes": "No matched-support replay isolates the AP gap. "
            "Threshold changes affect bout counts, not AP. v6 predates the K12 correction "
            "commit, but its actual annotation checksum is unavailable.",
            "source": "v6 02_abc_main_table; 02_abc_per_video; run_log; params.json",
        },
        {
            "hypothesis": "H5",
            "astra_value": "Common-support pair/third/history/both: 0/1/1/2 detected of 39 "
            "usable attack bouts; both known 2/28, E 0/11. Registered smoothed both 15/27 "
            "(11/21 requiring half-original coverage), with changed threshold/support.",
            "jingyi_value": "v8 @FA0.5: B 1/60, B+seq 3/60, T7+seq 26/60, T8+seq 3/60, "
            "G8+seq 31/60. Actual overall test FP/min 0.630/0.611/0.460/0.618/0.668.",
            "agreement": "Large joint-only gain not reproduced in registered primary; "
            "necessity of both additions is not established by the supplied v8 arms",
            "verified_definition_differences": "v8 changes discrete state/backoff design "
            "or learner, includes 5-frame attack score smoothing, uses 300-iteration "
            "31-leaf/min200 continuous arm with balanced attack weights; Astra common "
            "HGB uses 100 iterations/15 leaves/min50/unweighted. No v8 third-only row. "
            "G8 attack parameters use MM base plus female-relative context, not FM only.",
            "tested_within_astra": "Future-context and registered score-smoothing arms raise "
            "counts but also change coverage/calibration. Resubstitution calibration raises "
            "detections and false intervals. They do not establish joint-only causation.",
            "unresolved_possible_causes": "The full v8 temporal formulas and threshold-fit "
            "procedure are not established by these summary/parameter files. No matched "
            "retrospective or smoothing 2x2 factorial, and no rival-male FM focal factorial.",
            "source": "v8 03_results__att; 06_totals__att; 02_class_weight_choice; params.json",
        },
        {
            "hypothesis": "H6",
            "astra_value": "QC state6 mean AP: known trios 0.205901, E 0.034681. Primary "
            "both attack E 0/11; registered smoothed both E 4/9, all four detections retain "
            "all source frames; actual E FP/min 0.417/0.270/0.384 across three days.",
            "jingyi_value": "v8 attack G8+seq @FA0.5: known K/P 28/45, E 3/15; E day2/day3 "
            "AP 0.246483/0.234696 and FP/min 0.694544/0.763572. QC G8+rot E 4/20.",
            "agreement": "Transfer deterioration reproduced for some methods; universal "
            "unseen-fish failure is unsupported, including by Jingyi's v8 tables",
            "verified_definition_differences": "One primary unseen trio, different retained "
            "bout denominators/calibration/smoothing. K/E courtship/dash vocabulary differs "
            "from P literal quick circle/attack, confounding biological and label effects.",
            "tested_within_astra": "Whole-trial holdouts vary; combined attack on held-out "
            "P detects 18/47 but FP/min is 1.13. Prevalence standardization reduces some AP "
            "gaps; learning-budget controls and overlap sensitivity also change results.",
            "unresolved_possible_causes": "Fish, annotation vocabulary, prevalence and training "
            "amount cannot be fully separated with three trios. G has no eligible target "
            "annotations, so no untouched behavioral holdout was available.",
            "source": "v8 03_results__att; 03_results__qc; 06_totals; frozen Astra Q6 tables",
        },
    ]
    report = """# Comparison after the independent-result freeze

The independent numerical checkpoint was saved at 2026-11-14 12:26:43 JST;
the named collaborator numerical outputs were first opened at 12:27:15 JST.
`FINDINGS.md` and the immutable snapshot retain the pre-comparison interpretation.
No collaborator feature intermediate, analysis module or state table was used
to calculate Astra results. This comparison reads only the saved report, selected
summary tables and two parameter files. Locations and SHA256 values are in
`selected_summary_manifest.json`, `parameter_manifest.json` and the report receipt
under the comparison evidence directory. The later hash audit checks every frozen
numerical export. A prior broad commit response did accidentally expose collaborator
design/code during annotation-version verification; perfect reading isolation
cannot be claimed. No collaborator code was imported or executed.

## What agrees and what does not

The main directional agreements are global height-first PCA, more communities
than the zebrafish paper, dispersed target behaviors, and a broad-label QC ranking
advantage for richer state descriptions. The strength and universality of these
claims do not all survive. Height is not the leading close-range mode within
20 mm. Clustering sometimes improves ranking. A large joint-only attack gain is
not reproduced by the registered common-learner factorial. Unseen-fish failure
is neither universal in Astra nor in the supplied latest Jingyi tables.

The six-row `comparison_with_jingyi.csv` separates verified definition differences,
effects experimentally checked within Astra, and unresolved explanations. A
definition difference is not itself proof of the cause of a numerical discrepancy.
`recording_comparison.csv` preserves each source's per-recording AP, chance level,
usable-bout count and actual test false-interval rate. It is a side-by-side table,
not a claim that the two sources have matched evaluation support.

## H1: male ordering is now a verified difference

Jingyi v6 centroid PCA explains 57.31/38.03% in the first two F-M components and
60.33/34.25% in M-M. Astra explains 58.04/37.10% and 58.97/35.76%, respectively.
Both associate PC1 with vertical separation and PC2 with horizontal separation.
The v6 parameter file explicitly selects only `M1M2` for M-M PCA, whereas Astra's
primary PCA includes both male orders with equal total pair weight. This resolves
the earlier uncertainty about that definition; it is not merely a guess from
the component correlations. Astra's pre-frozen single-order diagnostic retains
the leading order but increases height/distance mixing (PC1-height R2 0.8734
instead of 0.9993). It therefore demonstrates one plausible contribution, without
assigning the complete between-analysis difference to this choice. Origin choice
is small in Jingyi's own table: centroid versus pectoral midpoint changes PC1 by
about 0.06 percentage points in F-M and 0.32 in M-M.

Neither the supplied Jingyi global summaries nor Astra's available pre-fill nodes
answer the upstream body-model question. Astra shows that final filling barely
changes global PCA on identical frames, while near-range bending and the expanded
filled support behave differently. Raw-camera, independently reconstructed points
would be needed to test upstream suppression of bending. A 3D near-distance cut
also truncates height geometrically; matched annotated and unannotated encounters
are needed to distinguish truncation from interaction-specific covariance.

## H2-H3: community definitions and purity support matter

The paper-state reference in Astra has 365 F-M and 268 M-M communities at 0.1 s,
not 56. Jingyi's v3b report gives roughly 1,200-1,900 for six-variable states.
Those are different state designs: 16,129 states including contact in v3b, versus
8,000 in Astra's paper baseline and 28,800 in its six-variable arm. Astra's native
six-variable counts (1,806/1,936) are much closer in scale to the reported values.
This establishes representation dependence, not a replication of exact counts.
Infomap trials also differ (200 final in v6 parameters, 500 in every Astra fit).

Jingyi's reported cluster-label shuffle and Astra's refitted transition shuffles
test different null hypotheses. In Astra, state-order shuffling removes transition
information, but independent temporal shifts of variables preserve enough smooth
motion that observed transition MI is not greater. Observed excess retention
above cluster marginals is nevertheless slightly greater than all 19 matched
variable-shift controls. No single statistic justifies calling all temporal
structure a social interaction. The within-Astra data-amount, near-distance and
grid sweeps show several causes of fragmentation, without identifying their
relative contributions to the difference between implementations.

Behavior frames spread over many communities in both sources. The source's
50%-coverage summaries and shrunk scores cannot be equated to Astra's 95%-coverage
counts or raw purity. A perfectly pure Astra QC training cluster is supported by
only ten frames from one bout and loses purity in test. The warranted statement
is absence of a stable, well-supported exclusive behavior class in this analysis,
not the mathematical impossibility of any pure training cluster.

## H4: ranking and operating thresholds must be compared separately

For K_1_3/P_1_3, v6 QC AP is 0.0922/0.1519 for distance, 0.5061/0.4735 for state,
and 0.3476/0.4563 for the tau25 clustering. Astra's corresponding 3D-distance,
state6 and cluster6 values are 0.0861/0.0737, 0.2857/0.1261 and 0.2381/0.1292.
The broad direction agrees, but the richer-state advantage is much smaller in
Astra. Even v6 has a counterexample to "clustering never helps": tau7 cluster
AP in P_1_3 is 0.5173, above its state AP of 0.4735. This is descriptive evidence
of heterogeneity, not a reason to select a lag using those test results.

Verified differences include state edges, state counts, prior strength (50 versus
20 frames), QC score smoothing (124 native frames in v6 versus none in Astra's
primary), start-time exclusion, generic-annotation overlap and missing-data rules.
The v3b report describes missing state as a scored category; Astra excludes and
audits unusable frames. That report statement should not be silently extended to
every later v8 implementation detail. v6 false-rate tables use 70 pair-minutes
per F-M recording, whereas Astra reports actual usable pair-time and preserves
expected post-300-second time separately as its coverage denominator.

Threshold selection explains neither AP nor its difference: AP is a ranking
statistic. It can explain detected-bout and false-interval differences. The
v3b/v6 operating rule is training-F1 based, whereas Astra uses held-out training
trios to fix a first-exceedance threshold at at most 0.5 false intervals per
pair-minute. Tied distance scores can produce no permissible nonempty alarm
set, so their achieved training false rate is zero, not exactly 0.5. All primary
categorical bout counts are zero even on known-trio new days. The registered
smoothing and exploratory overlap/calibration contrasts are retained separately;
none establishes a single verified explanation for the AP gap.

The v6 run metadata and log place execution on November 9, before the November 10
K_1_2 annotation correction commit. Its input annotation checksum is not present
in these selected summaries. This is a version-chronology risk, not proof that
v6 used the stale male assignment. The actual stale copy was confirmed only for
the asset copy inspected during Astra preflight. Astra uses the corrected BORIS
commit and recorded checksum. v8's November 10 date alone likewise does not prove
which annotation bytes were used.

## H5: the latest tables do not provide a complete two-by-two ablation

At the explicitly named `@FA0.5` columns, v8 attack detections are B 1/60,
B+seq 3/60, T7+seq 26/60, T8+seq 3/60, and G8+seq 31/60. Their actual pooled
test false rates are 0.630, 0.611, 0.460, 0.618 and 0.668 per pair-minute.
The unsuffixed default columns are different operating points and are not used
for this comparison. T7 and T8 are different discrete feature/backoff hierarchies;
G8 is a continuous arm. There is no static-third-only row in these v8 results.
Consequently the necessity claim "only both additions work" is not identified
by the supplied set of arms, and the T7/T8 difference shows representation matters.

The newly inspected v8 parameters also qualify a caution in the independent
report: G8 attack starts with M-M distance, height, headings and male speeds, then
adds sequence variables and female-relative distances/speed. Thus an F-M-versus-
M-M focal mismatch is NOT established for the G8 attack comparison. Astra's
registered M-M/F-third factorial is a relevant ablation, though it does not
implement the separate user-specified rival-male/F-M factorial. T7 uses both
female-relative male descriptions plus M-M variables, changing more than a single
third-fish block. `FINDINGS.md` remains unchanged as the pre-comparison record;
this clarification supersedes any inference that all v8 attack arms are F-M focal.

Astra keeps the learner fixed and finds 0/1/1/2 detections among 39 common-support
bouts for pair/third/history/both. v8's continuous parameters differ materially:
300 iterations, 31 leaves, minimum 200 samples and balanced attack weights,
versus Astra's 100 iterations, 15 leaves, minimum 50 and unweighted fit. v8 uses
five-frame attack score smoothing and has 60 retained bouts; Astra has 73 original
test bouts, 39 usable in this factorial, and 27 retaining at least half their
source frames. The full v8 temporal formulas and threshold-fitting procedure
are not certified by parameter names alone; no prohibited code was read to fill
that gap. Record-level class-weight selection is visible in its LOEO table,
whereas Astra uses whole-trio calibration.

Astra's registered 17-frame smoothing sensitivity detects 15/27 usable bouts
(11/21 requiring half-original coverage), with a changed training threshold and
smaller support. Its future-context combined diagnostic detects 12/39 (9/27 with
the coverage condition). Neither is a full corresponding two-by-two factorial.
These contrasts demonstrate sensitivity to context, coverage and calibration;
they do not reproduce the causal necessity of both feature additions. A future
matched-support factorial with fixed learner, temporal convention and smoothing
would directly test that claim. No post-comparison refit was performed here.

## H6: even the supplied latest results have unseen-trio detections

For attack, v8 G8+seq at FA0.5 detects 28/45 known-trio bouts and 3/15 E bouts.
The E detections are one in E_1_2 and two in E_1_3; AP is 0.2465/0.2347 and
actual false rates are 0.6945/0.7636. QC G8+rot detects four of 20 E bouts,
all in E_1_3. The performance often falls, but "every method detects essentially
nothing in unseen fish" omits both method and recording heterogeneity.

Astra's primary combined attack model detects zero of 11 E bouts, while its
registered smoothing sensitivity detects four of nine usable E bouts. All four
retain every original source frame; the actual E_1_1/2/3 false rates are
0.417/0.270/0.384. This sensitivity changes threshold/support and is not a new
test-selected primary detector. The two sources also disagree on retained-bout
denominators, so four-of-nine versus three-of-fifteen is not a performance contest.

Only one trio is unseen in the common primary split. K/E and P use different
annotation vocabularies, prevalence differs greatly, and male names across days
are not physically established by ID-pass. Astra's whole-trial holdouts,
training-budget controls, marginal-support checks and prevalence-standardized
AP diagnostics supply evidence about these alternatives but do not fully separate
them. The highest-value new observation is blinded reannotation using a common
protocol on matched encounters from existing trios, followed by a completely
untouched, target-annotated trio. G_1 currently supplies Ready/Jerk only.

## Counting and reporting corrections

The older v3b report contains both 54 source M-M test bouts and a 108-bout summary;
the relationship is not fully reconciled in that report. Do not transfer that
possible ordering problem to v6/v8: v6 parameters explicitly evaluate only M1M2,
its selected bout table has no duplicate video/pair/start/end key, and v8 also
sets a single attack evaluation copy. The comparison receipt records the v6 row
count. Astra evaluates each original M-M bout once after combining directional
scores and retains all dropped source bouts with reasons.

The progress-report proposals saved before comparison remain in
`tables/progress_report_revisions.csv`; the actual progress report was not edited.
Use the qualified H1-H6 statements above, name the state design and operating
point, report actual false rates and original/usable bout denominators, and
avoid converting community counts into a validated behavioral repertoire.
For H5 specifically, correct any claim that the supplied v8 tables alone prove
a joint-only effect: the static-third-only arm is absent. For H6, include its
nonzero E detections. These are reporting corrections, not changes to frozen
Astra numerical results.
"""
    destination = OUT / "results/comparison_with_jingyi.csv"
    with provenance("astra_post_freeze_comparison", folder) as record:
        for source in (
            OUT / "results/independent_checkpoint.json",
            folder / "selected_summary_manifest.json",
            folder / "parameter_manifest.json",
            TABLES / "primary_recording_metrics.csv",
        ):
            record.input(source.name, source, sha256=sha(source))
        pd.DataFrame(rows).to_csv(destination, index=False)
        pd.DataFrame(side).to_csv(folder / "recording_comparison.csv", index=False)
        (HERE / "COMPARISON.md").write_text(report, encoding="utf-8")
        for source in (destination, folder / "recording_comparison.csv", HERE / "COMPARISON.md"):
            record.output(source.name, source, sha256=sha(source))
    json_write(
        folder / "comparison_completion.json",
        {
            "completed_at_utc": now(),
            "hypotheses": len(rows),
            "side_by_side_rows": len(side),
            "v6_MM_bout_rows": len(bouts6),
            "v6_MM_unique_bout_keys": len(
                bouts6.drop_duplicates(["video", "pair", "start_frame", "end_frame"])
            ),
            "independent_results_recomputed_after_comparison": False,
            "comparability": "No matched-support or matched-learner claim",
        },
    )
    print("Saved six hypothesis comparisons and", len(side), "recording rows", flush=True)


if __name__ == "__main__":
    main()
