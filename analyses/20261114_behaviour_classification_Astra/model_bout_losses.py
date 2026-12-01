"""Reconcile every evaluated model-bout denominator, including short-window losses."""

from functools import lru_cache

from inputs import PAIRS
from model_data import label_masks, record, support
from runtime import TABLES, np, pd, table


@lru_cache(maxsize=24)
def masks(short, target, vocabulary, start, family):
    y, excluded = label_masks(short, target, vocabulary)
    if start == "target_priority":
        excluded &= ~y
    _, categorical = support(short, target, vocabulary, "categorical", start)
    _, available = support(short, target, vocabulary, family, start)
    return excluded, categorical, available


def main():
    source = pd.read_csv(TABLES / "evaluated_bouts.csv", dtype={"start": str})
    rows = []
    for short, frame in source.groupby("recording", sort=True):
        data = record(short)
        nframes = len(data["times"])
        for item in frame.itertuples():
            p = 2 if item.pair_type == "MM" else (0 if item.subject.startswith("m1") else 1)
            a, b = PAIRS[p]
            lo, hi = max(0, item.start_frame), min(nframes, item.stop_frame_exclusive)
            index = np.arange(lo, max(lo, hi))
            alive = np.ones(len(index), bool)
            losses = {"loss_outside_recording": item.original_frames - len(index)}

            def reject(name, accepted, losses=losses):
                nonlocal alive
                losses[name] = int((alive & ~accepted).sum())
                alive &= accepted

            start_ok = (
                index >= int(data["review_start"])
                if item.start == "reviewer"
                else data["times"][index] >= 300
            )
            reject("loss_before_start", start_ok)
            reject("loss_identity", data["identity_ok"][index][:, [a, b]].all(axis=1))
            reject("loss_pose", data["pose_ok"][index][:, [a, b]].all(axis=1))
            reject(
                "loss_required_geometry_or_speed",
                data["valid"][index, p] & (data["state6"][index, p] >= 0),
            )
            reject("loss_paper_distance_range", data["state3"][index, p] >= 0)
            reject("loss_media_bounds", index < int(data["annotation_end_frame"]))
            excluded, categorical, available = masks(
                short, item.target, item.vocabulary, item.start, item.family
            )
            reject("loss_annotation_exclusion", ~excluded[index, p])
            cat = categorical[index, p] & (categorical[index, 3] if p == 2 else True)
            reject("loss_variant_support", cat)
            keep = available[index, p] & (available[index, 3] if p == 2 else True)
            reject("loss_three_fish_history_context", keep)
            losses["loss_score_smoothing_or_nonfinite_prediction"] = (
                int(alive.sum()) - item.usable_frames
            )
            if (
                losses["loss_score_smoothing_or_nonfinite_prediction"] < 0
                or sum(losses.values()) + item.usable_frames != item.original_frames
            ):
                raise AssertionError(
                    f"Model-bout frame reconciliation failed: {short} {item.bout_id} {item.method}"
                )
            if not item.smoothed and losses["loss_score_smoothing_or_nonfinite_prediction"]:
                raise AssertionError("Unexpected nonfinite unsmoothed prediction")
            retained = {
                name: getattr(item, name)
                for name in (
                    "split",
                    "recording",
                    "trial",
                    "target",
                    "pair_type",
                    "method",
                    "family",
                    "vocabulary",
                    "training_fraction",
                    "start",
                    "smoothed",
                    "bout_id",
                    "label",
                    "subject",
                    "original_frames",
                    "usable_frames",
                    "detected",
                )
            }
            rows.append({**retained, **losses})
        masks.cache_clear()
        print(short, "model-bout losses reconciled", flush=True)
    table("model_bout_loss_audit", rows)


if __name__ == "__main__":
    main()
