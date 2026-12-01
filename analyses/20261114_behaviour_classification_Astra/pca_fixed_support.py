"""A9 exact paired-support PCA contrast of pre-fill and filled coordinates."""

import json

from geometry import bend_angles, corotating, pair_values
from inputs import PAIRS, load
from run_pca import VARIABLES, moments
from runtime import ALL, HERE, OUT, TRAIN, json_write, now, np, sha, table


def build(short):
    path = OUT / "derived" / f"{short}_pca_fixed_support.json"
    if path.exists():
        return json.loads(path.read_text())
    data = load(short)
    result = {}
    for pair, (a, b) in enumerate(PAIRS):
        common = (data["identity_ok"][:, [a, b]] & data["pose_ok"][:, [a, b]]).all(axis=1)
        common &= data["times"] >= 300
        joint = {}
        for name in ("raw", "filled"):
            nodes = data[name]
            values = pair_values(nodes, a, b)
            if name == "raw":
                raw_distance = values[:, 0]
            joint[name] = np.column_stack(
                [corotating(nodes, a, b), values[:, 2], values[:, 1], bend_angles(nodes, a, b)]
            )
            common &= np.isfinite(joint[name]).all(axis=1)
        for cutoff in (0, 20, 40):
            keep = common & ((raw_distance <= cutoff) if cutoff else True)
            if keep.sum() < 3:
                continue
            for name in joint:
                result[f"{pair}|{name}|{cutoff}"] = moments(joint[name][keep])
    json_write(path, result)
    print(short, "paired PCA support saved", flush=True)
    return result


def main():
    registration = OUT / "registration/v1/amendment_A9.json"
    if not registration.exists():
        json_write(
            registration,
            {
                "recorded_at_utc": now(),
                "status": "matched_support_implementation_correction",
                "amendment_sha256": sha(HERE / "AMENDMENTS.md"),
                "jingyi_numbers_opened": False,
            },
        )
    source = {short: build(short) for short in ALL}
    splits = {
        "training": TRAIN,
        **{t: [s for s in ALL if s.startswith(t + "_")] for t in ("K_1", "P_1", "E_1")},
    }
    rows = []
    for split, names in splits.items():
        for pair_type, pairs in (("FM", (0, 1)), ("MM", (2, 3))):
            for cutoff in (0, 20, 40):
                counts = []
                for name in ("raw", "filled"):
                    entries = [source[s][f"{p}|{name}|{cutoff}"] for s in names for p in pairs]
                    mean = np.mean([m["mean"] for m in entries], axis=0)
                    covariance = np.mean([m["second"] for m in entries], axis=0) - np.outer(
                        mean, mean
                    )
                    eig, vectors = np.linalg.eigh(covariance[:14, :14])
                    eig, vectors = eig[::-1], vectors[:, ::-1]
                    cross = vectors.T @ covariance[:14, 14:]
                    denom = eig[:, None] * np.diag(covariance[14:, 14:])[None]
                    r2 = np.divide(
                        cross**2, denom, out=np.full_like(cross, np.nan), where=denom > 1e-14
                    )
                    count = sum(m["n"] for m in entries)
                    counts.append(count)
                    for pc in range(14):
                        rows.append(
                            {
                                "split": split,
                                "pair_type": pair_type,
                                "cutoff_mm": cutoff or "all",
                                "variant": name,
                                "pc": pc + 1,
                                "n_frames_ordered": count,
                                "n_recordings": len(names),
                                "n_trials": len({s.rsplit("_", 1)[0] for s in names}),
                                "variance_fraction": eig[pc] / eig.sum(),
                                **{
                                    f"r2_{variable}": r2[pc, j]
                                    for j, variable in enumerate(VARIABLES)
                                },
                                "bend_first_sd_rad": np.sqrt(max(0, covariance[16, 16])),
                                "bend_second_sd_rad": np.sqrt(max(0, covariance[17, 17])),
                                "support": "Identical frames selected by raw 3D pectoral distance",
                            }
                        )
                assert counts[0] == counts[1]
    table("pca_fill_fixed_support", rows)


if __name__ == "__main__":
    main()
