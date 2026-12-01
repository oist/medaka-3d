"""Propose evidence-qualified wording without editing the progress report."""

from runtime import OUT, table


def main():
    if not (OUT / "results/tables/independent_hypothesis_assessment.csv").exists():
        raise RuntimeError("Save the complete independent assessment first")
    rows = [
        (
            "H1",
            "PC1 is vertical separation and PC2 is horizontal distance",
            "Across all distances the leading covariance modes track vertical and "
            "horizontal separation. This geometric interpretation does not hold "
            "within 20 mm and depends partly on male-order symmetrization.",
            "pca_summary; pca_male_ordering_diagnostic; pca_fill_fixed_support",
            "Available pre-fill coordinates cannot exclude upstream body-model effects.",
        ),
        (
            "H2",
            "The transition graph has strong structure and many behavioral clusters",
            "The registered paper-state graph has 365 F-M and 268 M-M Infomap "
            "communities at 0.1 s. Counts depend on lag, sample amount, distance "
            "and grid. Information exceeds state-order shuffles but not independent "
            "variable shifts, although retention excess remains modestly above "
            "those shifts. Temporal persistence contributes to the structure.",
            "graph_fits; null_information_summary; null_partition_summary; partition_stability",
            "Infomap community count is not a validated number of biological behaviors.",
        ),
        (
            "H3",
            "There is no cluster containing only quick circle or attack",
            "Paper-state target frames are distributed across many communities. "
            "Purity is representation- and support-dependent: a perfectly pure "
            "six-variable QC cluster has only ten training frames from one bout "
            "and does not retain that purity in test.",
            "cluster_behavior_enrichment; cluster_behavior_spread",
            "A training-pure cluster is not a stable validated maneuver; "
            "report bout/trial support.",
        ),
        (
            "H4",
            "Six-variable states are clearly better than distance and clustering never helps",
            "Broad-label QC frame ranking usually improves with six-variable states. "
            "Infomap can help a three-variable representation and can help or hurt "
            "a six-variable one by recording. Narrow-label evidence is limited to "
            "P_1_3 and shows a much smaller state-versus-distance contrast.",
            "primary_recording_metrics; recording_metrics; model_bout_loss_audit",
            "Report AP with prevalence and fixed-threshold bout detection with actual false rates.",
        ),
        (
            "H5",
            "Combining third-fish and temporal information produces a large joint-only attack gain",
            "In the registered M-M focal representation, pair/third/history/both "
            "detect 0/1/1/2 of 39 usable primary attack bouts, and AP changes are "
            "heterogeneous. Future-context analysis is a separate offline diagnostic.",
            "primary_recording_metrics; factorial_ap_contrasts; model_bout_loss_audit",
            "Here the third fish is female; a rival-male/F-M focal interpretation "
            "is not directly tested.",
        ),
        (
            "H6",
            "All methods almost fail on fish absent from training",
            "Transfer depends on method, target prevalence, vocabulary, training "
            "amount and calibration. Some unseen-trio rankings or detections remain, "
            "while primary categorical bout detection also fails on known-trio new days. "
            "Registered score smoothing detects four fully retained E attack bouts. "
            "Whole-trial detections must be read with their actual false rates.",
            "recording_metrics; trial_metrics; prevalence_standardized_ap; primary_per_label_ap; "
            "feature_distribution_support",
            "Three trios and confounded annotation vocabularies do not identify "
            "a universal fish effect.",
        ),
        (
            "Coverage",
            "Evaluation counts without exclusions or retained-bout denominators",
            "Report each source bout, evaluated bout and ordered exclusion reason. "
            "Retain post-300-second expected exposure in the coverage denominator. "
            "Attack and wrap annotations have disproportionate ID-related losses; "
            "partially retained bouts require a source-coverage sensitivity.",
            "bout_exclusion_audit; model_bout_loss_audit; annotation_missingness_by_trial",
            "Unlabeled time is a provisional negative reference, "
            "and missing frames are not successes.",
        ),
    ]
    table(
        "progress_report_revisions",
        [
            dict(
                hypothesis=hypothesis,
                user_supplied_claim=claim,
                proposed_replacement=replacement,
                evidence_tables=evidence,
                remaining_limit=limit,
                scope="Proposed from the user's H1-H6 description; progress report not edited",
            )
            for hypothesis, claim, replacement, evidence, limit in rows
        ],
    )
    print("Saved seven proposed report revisions; no progress-report document changed", flush=True)


if __name__ == "__main__":
    main()
