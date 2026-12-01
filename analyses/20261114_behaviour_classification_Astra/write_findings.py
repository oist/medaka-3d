"""Write the independent interpretation before opening numerical comparator outputs."""

import argparse

from check_execution import expected_graphs
from runtime import HERE, OUT, TABLES, now, np, pd, provenance, sha, table


def markdown(frame):
    def cell(value):
        if pd.isna(value):
            return "NA"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value).replace("|", "/").replace("\n", " ")

    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    lines += [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    if (OUT / "comparison/comparison_opening.json").exists():
        raise RuntimeError("Do not rewrite the independent assessment after comparator access")
    complete = all(
        (OUT / "models/graphs" / (key + ext)).exists()
        for key in expected_graphs()
        for ext in (".json", ".npz")
    )
    metrics = pd.read_csv(TABLES / "recording_metrics.csv", dtype={"start": str})
    if not args.draft and (not complete or len(metrics) != 699):
        raise RuntimeError(
            "Complete registered calculations before the final independent assessment"
        )
    assessment = pd.DataFrame(
        [
            (
                "H1",
                "Q2",
                "Reproduced globally; not at the closest range",
                "Global PC1 tracks signed height and PC2 horizontal distance. "
                "At <=20 mm this ordering loses its geometric interpretation.",
                "Final filling is not sufficient to explain the global ordering. "
                "Upstream reconstruction effects remain unresolved.",
            ),
            (
                "H2",
                "Q1/Q3",
                "Reproduced with a null-model qualification",
                "The paper baseline has 365 F-M and 268 M-M clusters. Transition information "
                "exceeds state-order shuffles, but not separate variable shifts; "
                "cluster-retention excess remains modestly above the latter.",
                "Temporal persistence, state occupancy and discretization contribute; "
                "no biological maneuver count is established.",
            ),
            (
                "H3",
                "Q4",
                "Supported for the paper-state baseline; not a universal literal claim",
                "Paper-state target frames span many clusters. A six-variable F-M cluster "
                "is perfectly pure only on ten training frames from one bout, "
                "and fails to retain that purity in test.",
                "Purity depends on representation and support. "
                "Enrichment is not an exclusive validated behavior class.",
            ),
            (
                "H4",
                "Q4",
                "Partially reproduced",
                "Six-variable states usually improve broad-label QC ranking over distance. "
                "Infomap effects vary with base representation and recording; "
                "the narrow-label contrast is weak and limited to P_1_3.",
                "Frame ranking does not imply useful calibrated bout detection. "
                "A universal no-benefit claim about clustering is unsupported.",
            ),
            (
                "H5",
                "Q5",
                "No robust joint-only gain in the registered representation",
                "Primary attack detections are 0, 1, 1 and 2 of 39 usable bouts for pair, "
                "third, history and both. AP gains vary across recordings; "
                "future context is a separate offline diagnostic.",
                "The registered focal pair is M-M and the third fish is F. This does not "
                "directly test an F-M focal representation with the rival male as third fish.",
            ),
            (
                "H6",
                "Q6",
                "Not supported as a universal unseen-fish failure",
                "Some E_1 AP values are low and primary categorical bout detection is poor "
                "in known and unseen trios. Other methods and whole-trial holdouts retain "
                "ranking or detections, sometimes at excessive false rates. Registered "
                "score smoothing detects four E attack bouts with full source-frame coverage.",
                "Only three trios are available. Vocabulary, prevalence, training amount "
                "and fish effects are not fully separable.",
            ),
        ],
        columns=["hypothesis", "question", "independent_verdict", "evidence", "qualification"],
    )
    if not args.draft:
        table("independent_hypothesis_assessment", assessment)
    primary = pd.read_csv(TABLES / "primary_recording_metrics.csv")
    graphs = pd.read_csv(TABLES / "graph_fits.csv").set_index("key")
    pca = pd.read_csv(TABLES / "pca_summary.csv", dtype={"cutoff_mm": str})
    pca = pca[(pca.split == "training") & (pca.variant == "raw_available") & (pca.pc <= 2)]
    q3 = graphs.loc[
        [
            f"Q3_{pair}_{condition}"
            for pair in ("FM", "MM")
            for condition in ("grid5", "grid10", "grid20", "close20", "matched_close20")
        ],
        ["clusters", "occupied_states", "transitions", "largest_time_fraction"],
    ].reset_index()
    qc = primary[
        (primary.target == "quick_circle")
        & (primary.pair_type == "FM")
        & primary.method.isin(
            ["distance", "distance3d", "state3", "state6", "cluster3", "cluster6"]
        )
    ]
    qc = qc.pivot(index="recording", columns="method", values="average_precision").reset_index()
    attack = primary[
        (primary.target == "attack")
        & (primary.pair_type == "MM")
        & primary.method.isin(["pair", "third", "time", "both", "retrospective"])
    ]
    attack_ap = attack.pivot(
        index="recording", columns="method", values="average_precision"
    ).reset_index()
    attack_counts = attack.groupby(["test_relation", "method"], as_index=False)[
        ["detected_bouts", "evaluable_bouts", "false_intervals", "usable_pair_minutes"]
    ].sum()
    attack_counts["test_false_intervals_per_pair_minute"] = (
        attack_counts.false_intervals / attack_counts.usable_pair_minutes
    )
    status = (
        "DRAFT: some graph fits or evaluations are still pending"
        if args.draft
        else "Independent results completed before numerical comparator access"
    )
    pca_display = pca[
        [
            "pair_type",
            "cutoff_mm",
            "pc",
            "variance_fraction",
            "r2_signed_height",
            "r2_horizontal_distance",
        ]
    ]
    counts_display = attack_counts[
        [
            "test_relation",
            "method",
            "detected_bouts",
            "evaluable_bouts",
            "test_false_intervals_per_pair_minute",
        ]
    ]
    text = f"""# Independent findings: Astra

{status}. Written {now()}.
The three trios, not the nine recording days or millions of frames, are the
biological units. The primary split has two known trios on new days and one
unseen trio. This report does not establish population-wide behavior rules.

## Independent H1-H6 assessment

{markdown(assessment[["hypothesis", "independent_verdict", "qualification"]])}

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

{markdown(q3)}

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

{markdown(pca_display)}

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

{markdown(qc)}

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

{markdown(attack_ap)}

{markdown(counts_display)}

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
"""
    destination = (
        OUT / "results/drafts/independent_findings.md" if args.draft else HERE / "FINDINGS.md"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with provenance("astra_independent_findings", OUT / "results") as record:
        for name in (
            "primary_recording_metrics",
            "recording_metrics",
            "graph_fits",
            "pca_summary",
            "pca_fill_fixed_support",
            "body_bend_variation",
            "cluster_behavior_enrichment",
            "cluster_behavior_spread",
            "null_information_summary",
            "null_partition_summary",
            "partition_stability",
            "pca_male_ordering_diagnostic",
            "prevalence_standardized_ap",
            "q3_frozen_partition_transfer",
            "implementation_sensitivity_contrasts",
            "threshold_transfer_diagnostic",
            "model_bout_loss_audit",
            "bout_exclusion_audit",
            "regime_training",
            "annotation_missingness_by_trial",
            "trial_metrics",
        ):
            source = TABLES / (name + ".csv")
            record.input(name, source, sha256=sha(source))
        record.param("draft", args.draft)
        destination.write_text(text, encoding="utf-8")
        record.output("findings", destination, sha256=sha(destination))
    print("Saved", destination, flush=True)


if __name__ == "__main__":
    main()
