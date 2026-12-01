"""Machine-readable numerical claims, sourced only from independent saved tables."""

from runtime import OUT, TABLES, np, pd, provenance, sha

rows = []


def add(question, claim, metric, value, unit, split, n_trials, n_recordings, note):
    rows.append(
        dict(
            question=question,
            claim=claim,
            metric=metric,
            value=value,
            unit=unit,
            split=split,
            n_trials=n_trials,
            n_recordings=n_recordings,
            note=note,
        )
    )


def main():
    graphs = pd.read_csv(TABLES / "graph_fits.csv")
    for result in graphs.itertuples():
        if result.key.startswith("detection_"):
            continue
        question = "Q3" if result.key.startswith("Q3_") else "Q1"
        for metric, unit in [
            ("clusters", "clusters"),
            ("largest_time_fraction", "fraction"),
            ("largest_state_fraction", "fraction"),
            ("retention_excess", "probability_difference"),
            ("occupied_states", "states"),
            ("transitions", "weighted_transitions"),
        ]:
            add(
                question,
                result.key,
                metric,
                getattr(result, metric),
                unit,
                "training",
                2,
                4,
                f"500 Infomap trials; seed={result.seed}; graph_fits.csv; "
                "time fraction uses all valid frame occupancy; "
                "state fraction uses retained microstates",
            )
    null = pd.read_csv(TABLES / "null_information_summary.csv")
    for result in null.itertuples():
        for field in (
            "observed",
            "null_mean",
            "null_min",
            "null_max",
            "one_sided_conditional_mc_p",
        ):
            add(
                "Q1",
                f"{result.pair_type}_{result.null_type}",
                result.metric + "_" + field,
                getattr(result, field),
                "conditional_p"
                if field.endswith("_p")
                else "bits"
                if result.metric.endswith("bits")
                else "probability",
                "training",
                2,
                4,
                "19 conditional trajectory randomizations; matched support; "
                "not biological-replicate inference",
            )
    pca = pd.read_csv(TABLES / "pca_summary.csv", dtype={"cutoff_mm": str})
    for result in pd.read_csv(TABLES / "null_partition_summary.csv").itertuples():
        for field in ("observed", "null_mean", "null_min", "null_max"):
            add(
                "Q1",
                f"{result.pair_type}_{result.null_type}_partition",
                result.metric + "_" + field,
                getattr(result, field),
                "clusters"
                if result.metric == "clusters"
                else "bits"
                if result.metric == "code_length"
                else "fraction",
                "training",
                2,
                4,
                f"{result.n_null} null fits; matched observed control {result.observed_key}; "
                "raw retention depends on cluster size; null_partition_summary.csv",
            )
    paired = pd.read_csv(TABLES / "pca_fill_fixed_support.csv", dtype={"cutoff_mm": str})
    for result in paired[(paired.split == "training") & (paired.pc <= 2)].itertuples():
        for field in ("variance_fraction", "bend_first_sd_rad", "bend_second_sd_rad"):
            add(
                "Q2",
                f"{result.pair_type}_{result.variant}_fixed_support_{result.cutoff_mm}_PC{result.pc}",
                field,
                getattr(result, field),
                "rad" if field.endswith("rad") else "fraction",
                "training",
                result.n_trials,
                result.n_recordings,
                "A9 corrected exact frame matching; raw-distance cutoff; "
                "pca_fill_fixed_support.csv",
            )
    pca = pca[
        (pca.variant == "raw_available") & (pca.axis_source == "training_fit") & (pca.pc <= 2)
    ]
    for result in pca.itertuples():
        for field in ("variance_fraction", "r2_signed_height", "r2_horizontal_distance"):
            add(
                "Q2",
                f"{result.pair_type}_distance_{result.cutoff_mm}_PC{result.pc}",
                field,
                getattr(result, field),
                "fraction",
                result.split,
                result.n_trials,
                result.n_recordings,
                "14D unstandardized corotating PCA; pre-final-fill processed coordinates; "
                "training-fit axes",
            )
    for result in pd.read_csv(TABLES / "primary_recording_metrics.csv").itertuples():
        main_pair = result.pair_type == ("FM" if result.target == "quick_circle" else "MM")
        if not main_pair or result.target not in ("quick_circle", "attack"):
            continue
        question = "Q5" if result.family == "factorial" and result.target == "attack" else "Q4"
        for field, unit in [
            ("average_precision", "fraction"),
            ("chance_prevalence", "fraction"),
            ("detected_bouts", "bouts"),
            ("evaluable_bouts", "bouts"),
            ("false_intervals_per_pair_minute", "intervals_per_pair_minute"),
        ]:
            add(
                question,
                result.target + "_" + result.method,
                field,
                getattr(result, field),
                unit,
                "primary/" + result.recording,
                1,
                1,
                f"{result.test_relation}; fixed training threshold; "
                f"{result.ap_status}; pair={result.pair_type}",
            )
    trials = pd.read_csv(TABLES / "trial_metrics.csv", dtype={"start": str})
    selected = trials[
        (trials.vocabulary == "broad")
        & (trials.start == "300")
        & (trials.training_fraction == 1)
        & ~trials.smoothed
        & ((trials.split == "primary") | trials.split.str.startswith("LOTO_"))
    ]
    for result in selected.itertuples():
        if result.pair_type != ("FM" if result.target == "quick_circle" else "MM"):
            continue
        for field, unit in [
            ("mean_recording_ap", "fraction"),
            ("mean_recording_chance_on_ap_defined_days", "fraction"),
            ("bout_detection_fraction", "fraction"),
            ("false_intervals_per_pair_minute", "intervals_per_pair_minute"),
            ("mean_unseen_category_fraction", "fraction"),
        ]:
            add(
                "Q6",
                result.target + "_" + result.method,
                field,
                getattr(result, field),
                unit,
                result.split + "/" + result.trial,
                1,
                result.n_recordings,
                f"{result.n_ap_defined_recordings} AP-defined recordings; "
                "trial is the biological unit",
            )
    spread = pd.read_csv(TABLES / "cluster_behavior_spread.csv")
    for result in spread[spread.group == "training"].itertuples():
        for metric in ("target_occupied_clusters", "clusters_covering_95pct_target"):
            add(
                "Q4",
                result.target + "_" + result.partition,
                metric,
                getattr(result, metric),
                "clusters",
                "training",
                2,
                4,
                "Fixed training partition; all eligible positive frames "
                "are in the coverage denominator",
            )
    result = pd.DataFrame(
        rows,
        columns=[
            "question",
            "claim",
            "metric",
            "value",
            "unit",
            "split",
            "n_trials",
            "n_recordings",
            "note",
        ],
    )
    result["value"] = pd.to_numeric(result.value, errors="raise").replace([np.inf, -np.inf], np.nan)
    destination = OUT / "results/claims.csv"
    with provenance("astra_independent_claims", destination.parent) as record:
        for source in (
            "graph_fits",
            "null_information_summary",
            "null_partition_summary",
            "pca_summary",
            "pca_fill_fixed_support",
            "primary_recording_metrics",
            "trial_metrics",
            "cluster_behavior_spread",
        ):
            path = TABLES / f"{source}.csv"
            record.input(source, path, sha256=sha(path))
        result.to_csv(destination, index=False)
        record.output("claims", destination, sha256=sha(destination))
    print("Saved", len(result), "source-backed numerical claim rows", flush=True)


if __name__ == "__main__":
    main()
