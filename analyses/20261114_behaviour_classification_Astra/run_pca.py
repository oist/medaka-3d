"""Weighted configuration PCA and observed-versus-filled mechanism contrasts."""

import argparse
import json

from geometry import bend_angles, corotating, pair_values
from inputs import PAIRS, load
from runtime import ALL, OUT, TRAIN, json_write, np, table

VARIABLES = ["signed_height", "horizontal_distance", "bend_first", "bend_second"]
COORDINATES = ["first_pectoral_x", "first_pectoral_z"] + [
    f"{fish}_{node}_{axis}"
    for fish in ("first", "second")
    for node in ("mouth", "tail")
    for axis in ("x", "y", "z")
]


def moments(x):
    return {"n": len(x), "mean": x.mean(axis=0).tolist(), "second": (x.T @ x / len(x)).tolist()}


def build(short):
    path = OUT / "derived" / f"{short}_pca_moments.json"
    if path.exists():
        return
    data = load(short)
    with np.load(OUT / "derived" / f"{short}_features.npz") as features:
        paper = features["paper_nodes"]
        paper_times = features["paper_times"]
    result, fill_audit = {}, []
    for pair, (a, b) in enumerate(PAIRS):
        good_id = (data["identity_ok"][:, [a, b]] & data["pose_ok"][:, [a, b]]).all(axis=1)
        good_id &= data["times"] >= 300
        raw_valid = good_id & np.isfinite(data["raw"][:, [a, b]]).all(axis=(1, 2, 3))
        fill_valid = good_id & np.isfinite(data["filled"][:, [a, b]]).all(axis=(1, 2, 3))
        common = raw_valid & fill_valid
        change = data["filled"][common][:, [a, b]] - data["raw"][common][:, [a, b]]
        fill_audit.append(
            {
                "recording": short,
                "pair": pair,
                "raw_complete_frames": int(raw_valid.sum()),
                "filled_complete_frames": int(fill_valid.sum()),
                "common_frames": int(common.sum()),
                "changed_complete_frames": int((np.abs(change) > 1e-6).any(axis=(1, 2, 3)).sum()),
                "rms_coordinate_change_mm": float(np.sqrt(np.mean(change**2)))
                if change.size
                else np.nan,
            }
        )
        variants = {
            "raw_matched": (data["raw"], common, False),
            "filled_matched": (data["filled"], common, False),
            "raw_available": (data["raw"], raw_valid, False),
            "filled_expanded": (data["filled"], fill_valid, False),
            "raw_18D": (data["raw"], raw_valid, True),
            "paper_filtered": (
                paper,
                (paper_times >= 300) & np.isfinite(paper[:, [a, b]]).all(axis=(1, 2, 3)),
                False,
            ),
        }
        for variant, (nodes, valid, redundant) in variants.items():
            geometry = pair_values(nodes, a, b)
            coordinates = corotating(nodes, a, b, redundant=redundant)
            joint = np.column_stack(
                [coordinates, geometry[:, 2], geometry[:, 1], bend_angles(nodes, a, b)]
            )
            valid = valid & np.isfinite(joint).all(axis=1)
            for cutoff in (0, 20, 40):
                keep = valid & ((geometry[:, 0] <= cutoff) if cutoff else True)
                if keep.sum() < 3:
                    continue
                result[f"{pair}|{variant}|{cutoff}"] = moments(joint[keep])
    json_write(path, {"moments": result, "fill_audit": fill_audit})
    print(short, "PCA moments saved", flush=True)


def aggregate(records, pair_type, variant, cutoff):
    moment = []
    for short in records:
        source = json.loads((OUT / "derived" / f"{short}_pca_moments.json").read_text())["moments"]
        for p in range(2) if pair_type == "FM" else range(2, 4):
            key = f"{p}|{variant}|{cutoff}"
            if key in source:
                moment.append(source[key])
    if not moment:
        return None
    mean = np.mean([m["mean"] for m in moment], axis=0)
    covariance = np.mean([m["second"] for m in moment], axis=0) - np.outer(mean, mean)
    return covariance, sum(m["n"] for m in moment), len(moment)


def summarize(records):
    rows, loadings, audits, bend_summary = [], [], [], []
    splits = {"training": list(TRAIN)}
    for trial in sorted({s.rsplit("_", 1)[0] for s in records}):
        splits[f"trial_{trial}"] = [s for s in records if s.startswith(trial + "_")]
    if len(records) > 4:
        splits["same_trio_test"] = ["K_1_3", "P_1_3"]
        splits["unseen_trio_test"] = ["E_1_1", "E_1_2", "E_1_3"]
    for short in records:
        audits += json.loads((OUT / "derived" / f"{short}_pca_moments.json").read_text())[
            "fill_audit"
        ]
    for pair_type in ("FM", "MM"):
        for variant in (
            "raw_matched",
            "filled_matched",
            "raw_available",
            "filled_expanded",
            "raw_18D",
            "paper_filtered",
        ):
            dims = 18 if variant == "raw_18D" else 14
            for cutoff in (0, 20, 40):
                training = aggregate(TRAIN, pair_type, variant, cutoff)
                if training is None:
                    continue
                train_cov = training[0][:dims, :dims]
                eig, axes = np.linalg.eigh(train_cov)
                eig, axes = eig[::-1], axes[:, ::-1]
                for split, selected in splits.items():
                    result = aggregate(selected, pair_type, variant, cutoff)
                    if result is None:
                        continue
                    covariance, count, streams = result
                    bend_summary.append(
                        {
                            "split": split,
                            "pair_type": pair_type,
                            "variant": variant,
                            "cutoff_mm": cutoff or "all",
                            "n_frames_ordered": count,
                            "bend_first_sd_rad": float(
                                np.sqrt(max(0, covariance[dims + 2, dims + 2]))
                            ),
                            "bend_second_sd_rad": float(
                                np.sqrt(max(0, covariance[dims + 3, dims + 3]))
                            ),
                        }
                    )
                    for axis_source in (
                        ["training_fit"] if split == "training" else ["training_fit", "local_refit"]
                    ):
                        if axis_source == "local_refit":
                            ev, vectors = np.linalg.eigh(covariance[:dims, :dims])
                            ev, vectors = ev[::-1], vectors[:, ::-1]
                        else:
                            ev, vectors = eig, axes
                        projection_variance = np.diag(
                            vectors.T @ covariance[:dims, :dims] @ vectors
                        )
                        cross = vectors.T @ covariance[:dims, dims:]
                        denom = (
                            projection_variance[:, None] * np.diag(covariance[dims:, dims:])[None]
                        )
                        r2 = np.divide(
                            cross**2, denom, out=np.full_like(cross, np.nan), where=denom > 1e-14
                        )
                        for pc in range(dims):
                            base = {
                                "split": split,
                                "pair_type": pair_type,
                                "variant": variant,
                                "cutoff_mm": cutoff or "all",
                                "axis_source": axis_source,
                                "pc": pc + 1,
                                "n_frames_ordered": count,
                                "n_streams": streams,
                                "n_trials": len({s.rsplit("_", 1)[0] for s in selected}),
                                "n_recordings": len(selected),
                                "eigenvalue_mm2": float(ev[pc]),
                                "variance_fraction": float(
                                    projection_variance[pc] / np.trace(covariance[:dims, :dims])
                                ),
                            }
                            rows.append(
                                {
                                    **base,
                                    **{
                                        f"r2_{name}": float(r2[pc, j])
                                        for j, name in enumerate(VARIABLES)
                                    },
                                }
                            )
                            if split == "training" and dims == 14:
                                for j, name in enumerate(COORDINATES):
                                    loadings.append(
                                        {**base, "coordinate": name, "loading": vectors[j, pc]}
                                    )
    table("pca_summary", rows)
    table("pca_loadings", loadings)
    table("fill_coordinate_audit", audits)
    table("body_bend_variation", bend_summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["train", "all"], default="train")
    args = parser.parse_args()
    recordings = TRAIN if args.phase == "train" else ALL
    for short in recordings:
        build(short)
    summarize(recordings)
