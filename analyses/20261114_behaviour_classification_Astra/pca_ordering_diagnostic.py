"""A6 exploratory check of male-ordering symmetrization in covariance PCA."""

import json

from runtime import ALL, HERE, OUT, TRAIN, json_write, now, np, sha, table


def main():
    registration = OUT / "registration/v1/amendment_A6.json"
    if not registration.exists():
        json_write(
            registration,
            {
                "recorded_at_utc": now(),
                "status": "post_test_exploratory",
                "amendment_sha256": sha(HERE / "AMENDMENTS.md"),
                "jingyi_numbers_opened": False,
            },
        )
    source = {
        short: json.loads((OUT / "derived" / f"{short}_pca_moments.json").read_text())["moments"]
        for short in ALL
    }
    splits = {
        "training": TRAIN,
        **{t: [s for s in ALL if s.startswith(t + "_")] for t in ("K_1", "P_1", "E_1")},
    }
    rows = []
    for split, names in splits.items():
        for cutoff in (0, 20, 40):
            for orderings in ((2,), (3,), (2, 3)):
                moments = [
                    source[short][f"{p}|raw_available|{cutoff}"]
                    for short in names
                    for p in orderings
                ]
                mean = np.mean([item["mean"] for item in moments], axis=0)
                covariance = np.mean([item["second"] for item in moments], axis=0) - np.outer(
                    mean, mean
                )
                eig, vectors = np.linalg.eigh(covariance[:14, :14])
                eig, vectors = eig[::-1], vectors[:, ::-1]
                cross = vectors.T @ covariance[:14, 14:]
                denom = eig[:, None] * np.diag(covariance[14:, 14:])[None]
                r2 = np.divide(
                    cross**2, denom, out=np.full_like(cross, np.nan), where=denom > 1e-14
                )
                for pc in range(2):
                    rows.append(
                        {
                            "split": split,
                            "cutoff_mm": cutoff or "all",
                            "orderings": str(orderings),
                            "pc": pc + 1,
                            "variance_fraction": eig[pc] / eig.sum(),
                            "r2_signed_height": r2[pc, 0],
                            "r2_horizontal_distance": r2[pc, 1],
                            "status": "post_test_exploratory",
                            "n_recordings": len(names),
                            "note": "Input slot naming only; "
                            "no cross-day M1/M2 correspondence assumed",
                        }
                    )
    table("pca_male_ordering_diagnostic", rows)


if __name__ == "__main__":
    main()
