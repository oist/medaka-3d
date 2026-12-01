"""Validate scientific result invariants and completeness before comparison."""

import argparse
import json
import re

from check_execution import expected_graphs
from runtime import ALL, CFG, HERE, OUT, TABLES, json_write, now, np, pd, sha


def validate(complete=False):
    checks = []

    def check(name, condition, details):
        checks.append({"check": name, "passed": bool(condition), "details": details})

    registration = json.loads((OUT / "registration/v1/registration.json").read_text())
    check(
        "frozen_scientific_config",
        sha(HERE / "config.toml") == registration["hashes"]["config.toml"],
        "Historical operational flags are preserved",
    )
    missing = []
    for key in expected_graphs():
        meta = OUT / "models/graphs" / f"{key}.json"
        array = meta.with_suffix(".npz")
        if not meta.exists() or not array.exists():
            missing.append(key)
            continue
        info = json.loads(meta.read_text())
        expected_seed = CFG["paper"]["infomap_seeds"][0]
        null_match = re.search(r"_(?:shuffle|shift)(\d{2})$", key)
        if null_match:
            expected_seed = 20261214 + int(null_match.group(1))
        elif "_seed" in key:
            expected_seed = int(key.rsplit("_seed", 1)[1])
        elif key.startswith("Q3_") and "_amount" in key:
            expected_seed = int(key.rsplit("_", 1)[1])
        with np.load(array) as data:
            mapping, occupancy = data["mapping"], data["occupancy"]
        known = mapping >= 0
        state_sizes = np.bincount(mapping[known])
        time_sizes = np.bincount(mapping[known], weights=occupancy[known])
        check(
            "graph_" + key,
            info["infomap_trials"] == 500
            and info["seed"] == expected_seed
            and len(np.unique(mapping[mapping >= 0])) == info["clusters"]
            and np.isclose(occupancy.sum(), info["observations_weighted"])
            and np.isclose(state_sizes.max() / known.sum(), info["largest_state_fraction"])
            and np.isclose(time_sizes.max() / occupancy.sum(), info["largest_time_fraction"]),
            "Seed, trial count, partition, occupancy and largest-cluster denominators reconcile",
        )
    check(
        "required_graph_completeness",
        not missing if complete else True,
        {"missing": missing, "complete_required": complete},
    )
    metrics = pd.read_csv(TABLES / "recording_metrics.csv", dtype={"start": str})
    defined = metrics.positive_frames > 0
    check(
        "undefined_ap_without_positives",
        metrics.loc[~defined, "average_precision"].isna().all(),
        "A recording with no usable target frames is not assigned zero AP",
    )
    check(
        "ap_range",
        metrics.loc[defined, "average_precision"].between(0, 1).all(),
        "AP must be a probability",
    )
    check(
        "chance_denominator",
        np.allclose(
            metrics.chance_prevalence,
            metrics.positive_frames / metrics.usable_frames,
            equal_nan=True,
        ),
        "Chance is measured on identical usable frames",
    )
    check(
        "bout_totals",
        (
            (metrics.detected_bouts <= metrics.evaluable_bouts)
            & (metrics.evaluable_bouts <= metrics.annotated_bouts)
        ).all(),
        "Detected <= evaluable <= annotated",
    )
    check(
        "coverage_denominator",
        metrics.coverage_fraction.between(0, 1 + 1e-10).all(),
        "Declared-window coverage never exceeds one",
    )
    group_columns = [
        "split",
        "target",
        "pair_type",
        "method",
        "vocabulary",
        "training_fraction",
        "start",
        "smoothed",
    ]
    threshold_counts = metrics.groupby(group_columns, dropna=False).threshold.nunique(dropna=False)
    check(
        "fixed_test_threshold", (threshold_counts == 1).all(), "No per-test-recording recalibration"
    )
    bouts = pd.read_csv(TABLES / "evaluated_bouts.csv", dtype={"start": str})
    check(
        "unique_bout_per_model",
        not bouts.duplicated([*group_columns, "bout_id"]).any(),
        "Male-male orderings cannot double-count an original bout",
    )
    check(
        "bout_half_usable_rule",
        np.array_equal(
            bouts.detected.to_numpy(),
            (
                (bouts.usable_frames > 0)
                & (2 * bouts.above_threshold_frames >= bouts.usable_frames)
            ).to_numpy(),
        ),
        "The denominator is usable bout frames, with no minimum duration smoothing",
    )
    audit = pd.read_csv(TABLES / "bout_exclusion_audit.csv").fillna(0)
    losses = [
        "outside_recording",
        "before_300_seconds",
        "outside_media_bounds",
        "unresolved_or_unusable_identity",
        "human_bad_pose",
        "missing_required_nodes",
        "missing_speed_context",
        "outside_paper_state_range",
        "excluded_other_annotation",
        "unresolved_annotation_partner",
    ]
    check(
        "original_bout_frame_waterfall",
        np.array_equal(
            audit.original_frames.to_numpy(),
            (audit[losses].sum(axis=1) + audit.categorical_usable_frames).to_numpy(),
        ),
        "Every original annotated frame is reconciled",
    )
    nulls = pd.read_csv(TABLES / "null_transition_information.csv", keep_default_na=False)
    sizes = nulls[nulls.condition == "null"].groupby(["pair_type", "null_type"]).size()
    check(
        "null_statistic_replicates",
        len(sizes) == 4 and (sizes == CFG["paper"]["null_replicates"]).all(),
        "The literal CSV value null is retained as data, not parsed as missing",
    )
    if complete:
        check(
            "recording_evaluation_completeness",
            len(metrics) == 699,
            "488 frozen-suite rows + 5 full-budget QC combined reference + 40 budget "
            "+ 50 paper-processing + 116 A4 exploratory rows; no smoke or superseded wrap rows",
        )
        early_counts = {}
        for short in ALL:
            with np.load(OUT / "derived" / f"{short}_features.npz") as source:
                early = source["paper_times"] < 300
                early_counts[short] = sum(
                    int(np.isfinite(source[field][early]).sum())
                    for field in ("paper_values", "raw100_values")
                )
        check(
            "paper_first_300_seconds_excluded",
            not any(early_counts.values()),
            {"finite_feature_values_before_300_seconds": early_counts},
        )
        model_audit = pd.read_csv(TABLES / "model_bout_loss_audit.csv", dtype={"start": str})
        keys = [*group_columns, "bout_id"]
        audit_keys = set(model_audit[keys].itertuples(index=False, name=None))
        bout_keys = set(bouts[keys].itertuples(index=False, name=None))
        check(
            "every_model_bout_audited",
            len(model_audit) == len(bouts) and audit_keys == bout_keys,
            "Model-specific exclusion audit covers exactly the final evaluated bouts",
        )
        loss_columns = [c for c in model_audit if c.startswith("loss_")]
        check(
            "model_bout_frame_waterfall",
            (model_audit[loss_columns] >= 0).all().all()
            and np.array_equal(
                model_audit.original_frames,
                model_audit[loss_columns].sum(axis=1) + model_audit.usable_frames,
            ),
            "Every model-specific source frame is assigned to one loss or usable support",
        )
        standardized = pd.read_csv(TABLES / "prevalence_standardized_ap.csv")
        check(
            "standardized_ap_identity",
            np.allclose(
                standardized.primary_ap, standardized.ap_at_actual_prevalence_check, equal_nan=True
            ),
            "Standardizing to the actual prior reproduces ordinary AP",
        )
        paired = pd.read_csv(TABLES / "pca_fill_fixed_support.csv")
        paired_counts = paired.groupby(
            ["split", "pair_type", "cutoff_mm", "pc"]
        ).n_frames_ordered.nunique()
        check(
            "pca_exact_paired_support",
            (paired_counts == 1).all(),
            "A9 pre/post-fill PCA uses identical original frames within every distance cutoff",
        )
        stability = pd.read_csv(TABLES / "partition_stability.csv")
        check(
            "partition_stability_complete",
            len(stability) == 20,
            "Two seed comparisons and eight nonbaseline lags for each pair type",
        )
        partition_nulls = pd.read_csv(TABLES / "null_partition_summary.csv")
        check(
            "partition_null_replicates",
            len(partition_nulls) == 28 and partition_nulls.complete.all(),
            "Seven partition metrics for each of four 19-replicate null comparisons",
        )
        transfer = pd.read_csv(TABLES / "q3_frozen_partition_transfer.csv")
        check(
            "q3_test_partition_summary_complete",
            len(transfer) == 570
            and not transfer.duplicated(["graph_key", "recording", "test_distance_scope_mm"]).any(),
            "38 fixed Q3 maps x five primary test recordings x three declared distance scopes",
        )
        check(
            "q3_test_partition_exposure",
            transfer.mapped_frame_fraction.between(0, 1 + 1e-10).all()
            and (transfer.test_occupied_clusters <= transfer.training_clusters).all(),
            "No test refitting; mapped occupancy and cluster counts remain bounded",
        )
    result = {
        "checked_at_utc": now(),
        "require_complete": complete,
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
        "jingyi_numbers_opened": (OUT / "comparison/comparison_opening.json").exists(),
    }
    json_write(
        OUT
        / "checks"
        / ("result_validation_final.json" if complete else "result_validation_interim.json"),
        result,
    )
    for item in checks:
        if not item["passed"]:
            print("FAILED", item["check"], item["details"], flush=True)
    print(
        "Result checks:",
        sum(c["passed"] for c in checks),
        "/",
        len(checks),
        "passed; pending graphs",
        len(missing),
        flush=True,
    )
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    validate(parser.parse_args().require_complete)
