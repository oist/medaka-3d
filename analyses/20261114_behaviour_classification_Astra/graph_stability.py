"""Describe optimizer and lag sensitivity of saved partitions, without refitting."""
# isort: skip_file

from runtime import CFG, OUT, np, table
from sklearn.metrics import adjusted_rand_score


def weighted_nmi(first, second, weight):
    nsecond = int(second.max()) + 1
    joint = np.bincount(
        first * nsecond + second, weights=weight, minlength=(int(first.max()) + 1) * nsecond
    ).reshape(-1, nsecond)
    joint = joint / joint.sum()
    left, right = joint.sum(axis=1), joint.sum(axis=0)
    a, b = np.nonzero(joint)
    mi = np.sum(joint[a, b] * np.log(joint[a, b] / (left[a] * right[b])))
    entropy = -np.sum(left[left > 0] * np.log(left[left > 0])) - np.sum(
        right[right > 0] * np.log(right[right > 0])
    )
    return float(2 * mi / entropy) if entropy else 1.0


def main():
    rows = []
    for pair in ("FM", "MM"):
        baseline = OUT / "models/graphs" / f"Q1_{pair}_tau0.10.npz"
        with np.load(baseline) as source:
            primary, occupancy = source["mapping"], source["occupancy"]
        others = [
            (f"Q1_{pair}_seed{seed}", "optimizer_seed")
            for seed in CFG["paper"]["infomap_seeds"][1:]
        ]
        others += [
            (f"Q1_{pair}_tau{tau:.2f}", "lag") for tau in CFG["paper"]["lag_sweep_s"] if tau != 0.1
        ]
        for key, condition in others:
            path = baseline.with_name(key + ".npz")
            if not path.exists() or not path.with_suffix(".json").exists():
                continue
            with np.load(path) as source:
                other = source["mapping"]
            common = (primary >= 0) & (other >= 0)
            rows.append(
                {
                    "pair_type": pair,
                    "condition": condition,
                    "comparison_key": key,
                    "common_states": int(common.sum()),
                    "retained_occupancy_fraction": float(occupancy[common].sum() / occupancy.sum()),
                    "state_weighted_adjusted_rand": float(
                        adjusted_rand_score(primary[common], other[common])
                    ),
                    "occupancy_weighted_normalized_mi": weighted_nmi(
                        primary[common], other[common], occupancy[common]
                    ),
                    "note": "Partitions compared only on common retained microstates; "
                    "no behavior-label selection",
                }
            )
    table("partition_stability", rows)


if __name__ == "__main__":
    main()
