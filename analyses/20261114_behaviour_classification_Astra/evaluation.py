"""Trial-separated calibration, recording AP and auditable unique-bout counts."""

import json

from detectors import fit, model_key, predict
from inputs import PAIRS
from metrics import average_precision, combine_calibration, interval_stats, moving_score
from model_data import record, support
from runtime import CFG, OUT, json_write, np, pd


def predictions(model, short, pair_type, target, vocabulary="broad", start="300", smoothing=False):
    data = record(short)
    labels, valid = support(short, target, vocabulary, model["family"], start)
    cache = OUT / "models" / f"{model['key']}__{short}_scores.npz"
    if cache.exists():
        with np.load(cache) as source:
            score, seen = source["score"], source["seen"]
    else:
        score = np.full(valid.shape, np.nan, np.float32)
        seen = np.zeros(valid.shape, bool)
        for p in range(2) if pair_type == "FM" else range(2, 4):
            score[:, p], seen[:, p] = predict(model, short, p)
        np.savez_compressed(cache, score=score, seen=seen)
    result = []
    for p in range(2) if pair_type == "FM" else (2,):
        scores = np.maximum(score[:, 2], score[:, 3]) if p == 2 else score[:, p]
        available = valid[:, p] & (valid[:, 3] if p == 2 else True)
        known = (seen[:, 2] | seen[:, 3]) if p == 2 else seen[:, p]
        if smoothing:
            scores = moving_score(scores, available, data["segment"][:, p])
            available &= np.isfinite(scores)
        result.append(
            {
                "pair": p,
                "score": scores.astype(np.float64),
                "seen": known,
                "y": labels[:, p],
                "valid": available,
                "segment": data["segment"][:, p],
                "weights": data["weights"],
            }
        )
    return result


def calibrate(
    train, target, pair_type, method, vocabulary="broad", fraction=1.0, start="300", smoothing=False
):
    key = model_key(train, target, pair_type, method, vocabulary, fraction, start)
    suffix = "_smooth" if smoothing else ""
    path = OUT / "models" / f"{key}{suffix}_calibration.json"
    if path.exists():
        result = json.loads(path.read_text())
        return result["threshold"], result
    trials = sorted({s.rsplit("_", 1)[0] for s in train})
    sequences, calibration_records = [], []
    for trial in trials:
        fitting = [s for s in train if s.rsplit("_", 1)[0] != trial]
        testing = [s for s in train if s.rsplit("_", 1)[0] == trial]
        if not fitting:
            raise ValueError("Threshold calibration requires at least two training trials")
        model = fit(fitting, target, pair_type, method, vocabulary, fraction, start)
        for short in testing:
            for item in predictions(model, short, pair_type, target, vocabulary, start, smoothing):
                sequences.append(
                    tuple(item[k] for k in ("score", "y", "valid", "segment", "weights"))
                )
                calibration_records.append(
                    {
                        "recording": short,
                        "training": fitting,
                        "pair": item["pair"],
                        "ap": average_precision(
                            item["y"][item["valid"]], item["score"][item["valid"]]
                        ),
                    }
                )
    threshold, details = combine_calibration(sequences)
    details.update(
        threshold=threshold,
        training=list(train),
        method=method,
        target=target,
        pair_type=pair_type,
        vocabulary=vocabulary,
        records=calibration_records,
        smoothing=smoothing,
        start=start,
        fraction=fraction,
    )
    json_write(path, details)
    print("Calibrated", key, "threshold", threshold, "FP/min", details["rate"], flush=True)
    return threshold, details


def evaluate(
    train,
    test,
    split,
    target,
    pair_type,
    method,
    vocabulary="broad",
    fraction=1.0,
    start="300",
    smoothing=False,
):
    key = model_key(train, target, pair_type, method, vocabulary, fraction, start)
    destination = OUT / "results" / "evaluations"
    destination.mkdir(parents=True, exist_ok=True)
    tag = f"{split}_{key}" + ("_smooth" if smoothing else "")
    if (destination / f"{tag}_metrics.csv").exists():
        return
    threshold, calibration = calibrate(
        train, target, pair_type, method, vocabulary, fraction, start, smoothing
    )
    model = fit(train, target, pair_type, method, vocabulary, fraction, start)
    metrics, audits, vocabulary_rows = [], [], []
    for short in test:
        data = record(short)
        pred = predictions(model, short, pair_type, target, vocabulary, start, smoothing)
        common = {
            "split": split,
            "recording": short,
            "trial": short.rsplit("_", 1)[0],
            "target": target,
            "pair_type": pair_type,
            "method": method,
            "family": model["family"],
            "vocabulary": vocabulary,
            "training_fraction": fraction,
            "start": start,
            "smoothed": smoothing,
            "threshold": threshold,
            "training_fp_per_pair_minute": calibration["rate"],
            "training_n_trials": len({s.rsplit("_", 1)[0] for s in train}),
            "training_n_recordings": len(train),
        }
        scores, truths = [], []
        false = total = alarm = usable = positive = unknown = 0
        minutes = expected = 0.0
        for item in pred:
            keep = item["valid"]
            scores.append(item["score"][keep])
            truths.append(item["y"][keep])
            fp, count, alarm_frames = interval_stats(
                item["score"], item["y"], keep, item["segment"], threshold
            )
            false += fp
            total += count
            alarm += alarm_frames
            usable += int(keep.sum())
            positive += int(item["y"][keep].sum())
            unknown += int((~item["seen"][keep]).sum())
            minutes += float(item["weights"][keep].sum() / 60)
            expected += float(item["weights"][data["times"] >= 300].sum() / 60)
        ap = average_precision(np.concatenate(truths), np.concatenate(scores))
        prevalence = positive / usable if usable else np.nan
        by_pair = {item["pair"]: item for item in pred}
        for event in data["bouts"][data["bouts"].family == target].itertuples():
            if (
                vocabulary == "narrow"
                and target != "wrap"
                and event.label not in CFG["evaluation"]["narrow_" + target]
            ):
                continue
            if event.actor < 0:
                continue
            event_type = "FM" if 0 in (event.actor, event.target) else "MM"
            if event_type != pair_type:
                continue
            p = (0 if 1 in (event.actor, event.target) else 1) if pair_type == "FM" else 2
            item = by_pair[p]
            lo, hi = max(0, event.start), min(len(item["valid"]), event.stop)
            available = item["valid"][lo:hi]
            n = int(available.sum())
            predicted = int(((item["score"][lo:hi] > threshold) & available).sum())
            original = event.stop - event.start
            detected = n > 0 and predicted / n >= 0.5
            a, b = PAIRS[p]
            after_start = data["times"][lo:hi] >= (
                300 if start != "reviewer" else data["times"][int(data["review_start"])]
            )
            id_ok = data["identity_ok"][lo:hi][:, [a, b]].all(axis=1)
            pose_ok = data["pose_ok"][lo:hi][:, [a, b]].all(axis=1)
            valid_geometry = data["valid"][lo:hi, p] & (data["state6"][lo:hi, p] >= 0)
            range_ok = data["state3"][lo:hi, p] >= 0
            reasons = {
                "frames_before_start": int((~after_start).sum()),
                "frames_unresolved_or_unusable": int((after_start & ~id_ok).sum()),
                "frames_bad_pose": int((after_start & id_ok & ~pose_ok).sum()),
                "frames_missing_geometry": int(
                    (after_start & id_ok & pose_ok & ~valid_geometry).sum()
                ),
                "frames_outside_paper_range": int(
                    (after_start & id_ok & pose_ok & valid_geometry & ~range_ok).sum()
                ),
            }
            if n:
                reason = "evaluable" if n == original else "partially_usable"
            elif hi <= lo:
                reason = "outside_recording"
            else:
                reason = next(
                    (key for key, value in reasons.items() if value == hi - lo),
                    "mixed_exclusions_or_annotation_context",
                )
            row = {
                **common,
                "bout_id": event.bout_id,
                "label": event.label,
                "subject": event.subject,
                "start_frame": event.start,
                "stop_frame_exclusive": event.stop,
                "original_frames": original,
                "usable_frames": n,
                "above_threshold_frames": predicted,
                "usable_fraction": n / original,
                "evaluable": n > 0,
                "detected": detected,
                "evaluable_half_original": n / original >= 0.5,
                "detected_half_original": detected and n / original >= 0.5,
                "primary_reason": reason,
                **reasons,
            }
            audits.append(row)
        selected_audits = [row for row in audits if row["recording"] == short]
        metrics.append(
            {
                **common,
                "average_precision": ap,
                "chance_prevalence": prevalence,
                "ap_over_chance": ap / prevalence if prevalence > 0 else np.nan,
                "usable_frames": usable,
                "positive_frames": positive,
                "usable_pair_minutes": minutes,
                "expected_post300_pair_minutes": expected,
                "coverage_fraction": minutes / expected if expected else np.nan,
                "false_intervals": false,
                "predicted_intervals": total,
                "false_intervals_per_pair_minute": false / minutes if minutes else np.nan,
                "alarm_frame_fraction": alarm / usable if usable else np.nan,
                "unseen_category_fraction": unknown / usable if usable else np.nan,
                "annotated_bouts": len(selected_audits),
                "evaluable_bouts": sum(row["evaluable"] for row in selected_audits),
                "detected_bouts": sum(row["detected"] for row in selected_audits),
            }
        )
        for label in data["bouts"].loc[data["bouts"].family == target, "label"].unique():
            selected = [row for row in selected_audits if row["label"] == label]
            vocabulary_rows.append(
                {
                    **common,
                    "label": label,
                    "annotated_bouts": len(selected),
                    "evaluable_bouts": sum(row["evaluable"] for row in selected),
                    "detected_bouts": sum(row["detected"] for row in selected),
                }
            )
    pd.DataFrame(metrics).to_csv(destination / f"{tag}_metrics.csv", index=False)
    pd.DataFrame(audits).to_csv(destination / f"{tag}_bouts.csv", index=False)
    pd.DataFrame(vocabulary_rows).to_csv(destination / f"{tag}_vocabulary.csv", index=False)
    print(tag, "evaluated", flush=True)
