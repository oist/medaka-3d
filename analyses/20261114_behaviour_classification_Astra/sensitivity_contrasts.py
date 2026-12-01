"""Expose paired summaries of completed, already specified sensitivity evaluations."""

from runtime import TABLES, np, pd, table


def main():
    metrics = pd.read_csv(TABLES / "recording_metrics.csv", dtype={"start": str})
    if len(metrics) != 699:
        raise RuntimeError("Collect all evaluations before the final sensitivity contrasts")
    eligible = metrics[
        metrics.apply(
            lambda row: row.pair_type == ("FM" if row.target == "quick_circle" else "MM"),
            axis=1,
        )
        & metrics.target.isin(["quick_circle", "attack"])
    ]
    reference = eligible[
        (eligible.split == "primary")
        & (eligible.start == "300")
        & (eligible.vocabulary == "broad")
        & (eligible.training_fraction == 1)
        & ~eligible.smoothed
    ]
    keys = ["recording", "target", "pair_type", "method"]
    reference = reference.set_index(keys)
    if not reference.index.is_unique:
        raise RuntimeError("The primary reference is not unique per recording and model")
    variants = eligible[
        eligible.split.isin(["primary", "exploratory_overlap_primary"])
        & eligible.method.isin(reference.index.get_level_values("method"))
        & (eligible.start != "paper_common")
    ]
    fields = [
        "average_precision",
        "chance_prevalence",
        "detected_bouts",
        "evaluable_bouts",
        "false_intervals_per_pair_minute",
        "usable_pair_minutes",
        "threshold",
    ]
    rows = []
    for variant in variants.to_dict("records"):
        if (
            variant["split"] == "primary"
            and variant["start"] == "300"
            and variant["vocabulary"] == "broad"
            and variant["training_fraction"] == 1
            and not variant["smoothed"]
        ):
            continue
        key = tuple(variant[k] for k in keys)
        if key not in reference.index:
            continue
        baseline = reference.loc[key]
        labels = []
        if variant["start"] != "300":
            labels.append(variant["start"])
        if variant["vocabulary"] != "broad":
            labels.append("narrow_vocabulary")
        if variant["training_fraction"] != 1:
            labels.append("training_fraction_" + str(variant["training_fraction"]))
        if variant["smoothed"]:
            labels.append("17_frame_score_smoothing")
        for metric in fields:
            finite = np.isfinite(variant[metric]) and np.isfinite(baseline[metric])
            rows.append(
                {
                    **{k: variant[k] for k in keys},
                    "contrast": "+".join(labels),
                    "metric": metric,
                    "primary_value": baseline[metric],
                    "variant_value": variant[metric],
                    "variant_minus_primary": variant[metric] - baseline[metric]
                    if finite
                    else np.nan,
                    "difference_status": "defined_finite_values"
                    if finite
                    else "undefined_nonfinite_reference_or_variant",
                    "status": "post-test exploratory"
                    if variant["split"].startswith("exploratory_")
                    else "registered sensitivity",
                    "scope": "Within Astra; includes the declared support/training/threshold "
                    "changes and does not identify a between-implementation cause",
                }
            )
    result = table("implementation_sensitivity_contrasts", rows)
    if result.duplicated([*keys, "contrast", "metric"]).any():
        raise RuntimeError("A sensitivity contrast was counted twice")
    print(
        "Saved", len(result), "paired sensitivity summaries without fitting new models", flush=True
    )


if __name__ == "__main__":
    main()
