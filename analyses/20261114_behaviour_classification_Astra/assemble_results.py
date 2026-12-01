"""Collect immutable per-fit evaluations into readable recording/trial tables.

Older raw evaluations remain available. Narrow-vocabulary bout totals are
recomputed from in-definition event rows, without refitting scores or thresholds.
"""

import json

from model_data import record
from runtime import CFG, OUT, TABLES, np, pd, table

IDENTIFIERS = [
    "split",
    "target",
    "pair_type",
    "method",
    "family",
    "vocabulary",
    "training_fraction",
    "start",
    "smoothed",
]


def source_ok(name):
    return not name.startswith(("implementation_smoke", "primary_same_trio_available"))


def read_kind(kind):
    frames = []
    for path in sorted((OUT / "results/evaluations").glob(f"*_{kind}.csv")):
        if not source_ok(path.name):
            continue
        try:
            data = pd.read_csv(path, dtype={"start": str})
        except pd.errors.EmptyDataError:
            continue
        if not len(data):
            continue
        # A3 explicitly supersedes ambiguous-wrap handling; old raw files remain.
        data = data.loc[~((data.target == "wrap") & (data.split == "primary"))].copy()
        data["source_file"] = path.name
        data["analysis_status"] = np.where(
            data.split.str.startswith("exploratory_"), "post_test_exploratory", "registered"
        )
        data["test_relation"] = np.where(
            data.split.str.contains("LOTO"),
            "held_out_trial",
            np.where(data.trial.isin(["K_1", "P_1"]), "same_trio_new_day", "unseen_trio"),
        )
        frames.append(data)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def collect():
    metrics = read_kind("metrics")
    bouts = read_kind("bouts")
    definition_ok = (bouts.vocabulary != "narrow") | (bouts.target == "wrap")
    for target in ("quick_circle", "attack"):
        definition_ok |= (bouts.target == target) & bouts.label.isin(
            CFG["evaluation"]["narrow_" + target]
        )
    removed = bouts.loc[~definition_ok].copy()
    removed["reason"] = "outside_narrow_target_definition; source model scores unchanged"
    table("narrow_definition_excluded_bouts", removed)
    bouts = bouts.loc[definition_ok].copy()
    keys = [*IDENTIFIERS, "recording"]
    totals = (
        bouts.groupby(keys, dropna=False)
        .agg(
            annotated_bouts=("bout_id", "size"),
            evaluable_bouts=("evaluable", "sum"),
            detected_bouts=("detected", "sum"),
            evaluable_half_original_bouts=("evaluable_half_original", "sum"),
            detected_half_original_bouts=("detected_half_original", "sum"),
        )
        .reset_index()
    )
    metrics = metrics.drop(columns=["annotated_bouts", "evaluable_bouts", "detected_bouts"])
    metrics = metrics.merge(totals, on=keys, how="left", validate="one_to_one")
    count_cols = [
        "annotated_bouts",
        "evaluable_bouts",
        "detected_bouts",
        "evaluable_half_original_bouts",
        "detected_half_original_bouts",
    ]
    metrics[count_cols] = metrics[count_cols].fillna(0).astype(int)
    metrics = metrics.rename(columns={"coverage_fraction": "coverage_relative_to_post300_policy"})
    expected = {}
    for short in metrics.recording.unique():
        data = record(short)
        weights = data["weights"]
        expected[(short, "reviewer")] = (
            weights[np.arange(len(weights)) >= int(data["review_start"])].sum() / 60
        )
        expected[(short, "300")] = weights[data["times"] >= 300].sum() / 60
    metrics["declared_window_pair_minutes"] = [
        expected[(r.recording, "reviewer" if r.start == "reviewer" else "300")]
        * (2 if r.pair_type == "FM" else 1)
        for r in metrics.itertuples()
    ]
    metrics["coverage_fraction"] = (
        metrics.usable_pair_minutes / metrics.declared_window_pair_minutes
    )
    metrics["bout_detection_fraction"] = metrics.detected_bouts / metrics.evaluable_bouts.replace(
        0, np.nan
    )
    metrics["ap_status"] = np.where(
        metrics.positive_frames > 0, "defined", "undefined_no_positive_evaluable_frames"
    )
    table("recording_metrics", metrics)
    table("evaluated_bouts", bouts)
    trial_rows = []
    for key, frame in metrics.groupby(
        [*IDENTIFIERS, "trial", "test_relation", "analysis_status"], dropna=False
    ):
        defined = frame.average_precision.notna()
        n = frame.evaluable_bouts.sum()
        minutes = frame.usable_pair_minutes.sum()
        trial_rows.append(
            {
                **dict(
                    zip(
                        [*IDENTIFIERS, "trial", "test_relation", "analysis_status"],
                        key,
                        strict=True,
                    )
                ),
                "n_recordings": len(frame),
                "n_ap_defined_recordings": int(defined.sum()),
                "mean_recording_ap": frame.average_precision.mean(),
                "mean_recording_chance_on_ap_defined_days": frame.loc[
                    defined, "chance_prevalence"
                ].mean(),
                "mean_recording_ap_over_chance": frame.ap_over_chance.mean(),
                "mean_unseen_category_fraction": frame.unseen_category_fraction.mean(),
                "usable_pair_minutes": minutes,
                "false_intervals": frame.false_intervals.sum(),
                "false_intervals_per_pair_minute": frame.false_intervals.sum() / minutes
                if minutes
                else np.nan,
                **{col: int(frame[col].sum()) for col in count_cols},
                "bout_detection_fraction": frame.detected_bouts.sum() / n if n else np.nan,
            }
        )
    trials = table("trial_metrics", trial_rows)
    primary = metrics.loc[
        (metrics.split == "primary")
        & (metrics.vocabulary == "broad")
        & (metrics.training_fraction == 1)
        & (metrics.start == "300")
        & ~metrics.smoothed
    ].copy()
    table("primary_recording_metrics", primary)
    primary_trials = trials.loc[
        (trials.split == "primary")
        & (trials.vocabulary == "broad")
        & (trials.training_fraction == 1)
        & (trials.start == "300")
        & ~trials.smoothed
    ].copy()
    table("primary_trial_metrics", primary_trials)
    factorial = primary.loc[
        (primary.target == "attack")
        & (primary.pair_type == "MM")
        & primary.method.isin(["pair", "third", "time", "both"])
    ].pivot(index="recording", columns="method", values="average_precision")
    if all(c in factorial for c in ("pair", "third", "time", "both")):
        factorial["third_gain_over_pair"] = factorial.third - factorial.pair
        factorial["time_gain_over_pair"] = factorial.time - factorial.pair
        factorial["both_gain_over_pair"] = factorial.both - factorial.pair
        factorial["both_minus_better_single"] = factorial.both - factorial[["third", "time"]].max(
            axis=1
        )
        factorial["ap_interaction_contrast"] = (
            factorial.both - factorial.third - factorial.time + factorial.pair
        )
        table("factorial_ap_contrasts", factorial.reset_index())
    graph_rows = []
    for path in sorted((OUT / "models/graphs").glob("*.json")):
        data = json.loads(path.read_text())
        data["pair_type"] = data["key"].split("_")[1]
        graph_rows.append(data)
    table("graph_fits", graph_rows)
    graph_frame = pd.DataFrame(graph_rows).set_index("key")
    partition_nulls = []
    for pair in ("FM", "MM"):
        for kind in ("shuffle", "shift"):
            control = f"Q1_{pair}_" + ("tau0.10" if kind == "shuffle" else "shift_matched_control")
            if control not in graph_frame.index:
                continue
            selected = graph_frame[graph_frame.index.str.match(f"Q1_{pair}_{kind}[0-9]+$")]
            for metric in (
                "clusters",
                "largest_time_fraction",
                "largest_state_fraction",
                "within_retention",
                "independent_retention",
                "retention_excess",
                "code_length",
            ):
                observed = graph_frame.loc[control, metric]
                values = selected[metric]
                complete = len(values) == CFG["paper"]["null_replicates"]
                partition_nulls.append(
                    {
                        "pair_type": pair,
                        "null_type": kind,
                        "metric": metric,
                        "observed_key": control,
                        "observed": observed,
                        "null_mean": values.mean(),
                        "null_min": values.min(),
                        "null_max": values.max(),
                        "n_null": len(values),
                        "complete": complete,
                        "conditional_mc_p_upper": (1 + (values >= observed).sum())
                        / (1 + len(values))
                        if complete
                        else np.nan,
                        "conditional_mc_p_lower": (1 + (values <= observed).sum())
                        / (1 + len(values))
                        if complete
                        else np.nan,
                        "note": "Matched eligible support; 500 trials per partition; "
                        "conditional trajectory randomization only. "
                        "Raw retention is confounded by cluster size.",
                    }
                )
    table("null_partition_summary", partition_nulls)
    # The literal condition name "null" is data, not pandas' missing-value token.
    null = pd.read_csv(TABLES / "null_transition_information.csv", keep_default_na=False)
    null_rows = []
    for (pair, kind), frame in null.groupby(["pair_type", "null_type"]):
        observed = frame.loc[frame.condition == "observed_matched_support"].iloc[0]
        shuffled = frame.loc[frame.condition == "null"]
        assert len(shuffled) == CFG["paper"]["null_replicates"]
        for metric in ("mutual_information_bits", "self_transition_probability"):
            null_rows.append(
                {
                    "pair_type": pair,
                    "null_type": kind,
                    "metric": metric,
                    "observed": observed[metric],
                    "null_mean": shuffled[metric].mean(),
                    "null_min": shuffled[metric].min(),
                    "null_max": shuffled[metric].max(),
                    "n_null": len(shuffled),
                    "one_sided_conditional_mc_p": (1 + (shuffled[metric] >= observed[metric]).sum())
                    / (1 + len(shuffled)),
                    "note": "Conditional trajectory-randomization contrast; "
                    "not biological-replicate inference",
                }
            )
    table("null_information_summary", null_rows)
    print(
        "Collected",
        len(metrics),
        "recording evaluations and",
        len(bouts),
        "unique-model bout rows",
        flush=True,
    )


if __name__ == "__main__":
    collect()
