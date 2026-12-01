"""Compare identity/geometry support within and outside each annotated target."""

from inputs import PAIRS
from model_data import label_masks, record
from runtime import ALL, TABLES, np, pd, table


def main():
    rows = []
    for short in ALL:
        data = record(short)
        time = data["times"]
        post = (time >= 300) & (np.arange(len(time)) < int(data["annotation_end_frame"]))
        for target in ("quick_circle", "attack", "wrap"):
            labels, _ = label_masks(short, target)
            for p in range(3):
                a, b = PAIRS[p]
                identity = data["identity_ok"][:, [a, b]].all(axis=1)
                pose = data["pose_ok"][:, [a, b]].all(axis=1)
                geometry = (
                    data["valid"][:, p] & (data["state6"][:, p] >= 0) & (data["state3"][:, p] >= 0)
                )
                for annotated in (False, True):
                    mask = post & (labels[:, p] == annotated)
                    n = int(mask.sum())
                    rows.append(
                        {
                            "recording": short,
                            "trial": short.rsplit("_", 1)[0],
                            "target": target,
                            "pair_type": "FM" if p < 2 else "MM",
                            "pair": p,
                            "annotation_stratum": "target_annotated"
                            if annotated
                            else "not_target_annotated",
                            "declared_frames": n,
                            "identity_rejected_frames": int((mask & ~identity).sum()),
                            "pose_rejected_frames": int((mask & identity & ~pose).sum()),
                            "geometry_unsupported_frames": int(
                                (mask & identity & pose & ~geometry).sum()
                            ),
                            "geometry_supported_frames": int(
                                (mask & identity & pose & geometry).sum()
                            ),
                            "identity_rejection_fraction": float((mask & ~identity).sum() / n)
                            if n
                            else np.nan,
                            "geometry_support_fraction": float(
                                (mask & geometry & identity & pose).sum() / n
                            )
                            if n
                            else np.nan,
                        }
                    )
    detail = table("annotation_conditioned_missingness", rows)
    columns = [
        "declared_frames",
        "identity_rejected_frames",
        "pose_rejected_frames",
        "geometry_unsupported_frames",
        "geometry_supported_frames",
    ]
    pooled = detail.groupby(["target", "pair_type", "trial", "annotation_stratum"], as_index=False)[
        columns
    ].sum()
    pooled["identity_rejection_fraction"] = (
        pooled.identity_rejected_frames / pooled.declared_frames.replace(0, np.nan)
    )
    pooled["geometry_support_fraction"] = (
        pooled.geometry_supported_frames / pooled.declared_frames.replace(0, np.nan)
    )
    pooled["note"] = (
        "Post-300-second annotation-media window; one exposure per physical pair; "
        "descriptive within-trial pooling"
    )
    table("annotation_missingness_by_trial", pooled)
    bouts = pd.read_csv(TABLES / "bout_exclusion_audit.csv")
    duration = []
    for key, frame in bouts.groupby(["recording", "family", "label", "pair_type"], dropna=False):
        seconds = frame.original_frames / 166
        duration.append(
            {
                **dict(zip(["recording", "family", "label", "pair_type"], key, strict=True)),
                "annotated_bouts": len(frame),
                "below_0p1_seconds": int((seconds < 0.1).sum()),
                "median_annotated_frame_exposure_s": seconds.median(),
                "min_annotated_frame_exposure_s": seconds.min(),
                "max_annotated_frame_exposure_s": seconds.max(),
                "evaluable_categorical": int(frame.evaluable_categorical.sum()),
                "duration_clock": "BORIS frame mapping at 166 frames per annotation second; "
                "frame exposure includes endpoints and is not acquisition-clock duration",
            }
        )
    table("bout_duration_and_smoothing", duration)


if __name__ == "__main__":
    main()
