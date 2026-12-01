"""A2 exploratory calibration-transfer diagnostic; never replaces frozen results."""

from detectors import fit
from evaluation import calibrate, predictions
from metrics import average_precision, combine_calibration, interval_stats
from model_data import record
from runtime import HERE, OUT, TEST, TRAIN, json_write, now, np, sha, table


def main():
    registration = OUT / "registration/v1/amendment_A2.json"
    if not registration.exists():
        json_write(
            registration,
            {
                "registered_at_utc": now(),
                "status": "post_test_exploratory",
                "amendment_sha256": sha(HERE / "AMENDMENTS.md"),
                "primary_results_changed": False,
                "jingyi_numbers_opened": False,
            },
        )
    rows = []
    for target, pair, method in (
        ("quick_circle", "FM", "state6"),
        ("attack", "MM", "state6"),
        ("attack", "MM", "both"),
    ):
        model = fit(TRAIN, target, pair, method)
        frozen, _ = calibrate(TRAIN, target, pair, method)
        training = [item for short in TRAIN for item in predictions(model, short, pair, target)]
        alternative, stats = combine_calibration(
            [
                tuple(item[k] for k in ("score", "y", "valid", "segment", "weights"))
                for item in training
            ]
        )
        for short in TEST:
            data = record(short)
            items = predictions(model, short, pair, target)
            for label, threshold in (
                ("frozen_out_of_trial", frozen),
                ("exploratory_refit_training", alternative),
            ):
                false = alarms = usable = detected = n_bouts = 0
                minutes = 0.0
                for item in items:
                    keep = item["valid"]
                    fp, _, alarm = interval_stats(
                        item["score"], item["y"], keep, item["segment"], threshold
                    )
                    false += fp
                    alarms += alarm
                    usable += int(keep.sum())
                    minutes += float(item["weights"][keep].sum() / 60)
                for event in data["bouts"].loc[data["bouts"].family == target].itertuples():
                    if ("FM" if 0 in (event.actor, event.target) else "MM") != pair:
                        continue
                    p = (0 if 1 in (event.actor, event.target) else 1) if pair == "FM" else 2
                    item = next(it for it in items if it["pair"] == p)
                    lo, hi = max(0, event.start), min(len(item["valid"]), event.stop)
                    keep = item["valid"][lo:hi]
                    if keep.any():
                        n_bouts += 1
                        detected += np.mean(item["score"][lo:hi][keep] > threshold) >= 0.5
                truth = np.concatenate([it["y"][it["valid"]] for it in items])
                score = np.concatenate([it["score"][it["valid"]] for it in items])
                rows.append(
                    {
                        "recording": short,
                        "target": target,
                        "pair_type": pair,
                        "method": method,
                        "calibration": label,
                        "threshold": threshold,
                        "average_precision": average_precision(truth, score),
                        "evaluable_bouts": n_bouts,
                        "detected_bouts": int(detected),
                        "false_intervals_per_pair_minute": false / minutes if minutes else np.nan,
                        "alarm_frame_fraction": alarms / usable if usable else np.nan,
                        "alternative_training_fp_rate": stats["rate"],
                        "status": "post_test_exploratory",
                    }
                )
        table("threshold_transfer_diagnostic", rows)


if __name__ == "__main__":
    main()
