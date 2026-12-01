"""Describe transfer of every fixed Q3 partition, without fitting on test data."""

import json

from geometry import paper_state
from graphs import count_transitions
from run_graphs import sequences
from runtime import HERE, OUT, TEST, json_write, now, np, sha, table


def main():
    receipt = OUT / "registration/v1/amendment_A10.json"
    if not receipt.exists():
        json_write(
            receipt,
            {
                "recorded_at_utc": now(),
                "status": "post_test_descriptive_export",
                "amendment_sha256": sha(HERE / "AMENDMENTS.md"),
                "jingyi_numbers_opened": False,
                "refitted_partitions": False,
            },
        )
    rows = []
    for short in TEST:
        for pair in ("FM", "MM"):
            original = sequences([short], pair)
            cached = {}
            for bins in (5, 10, 20):
                for cutoff in (0, 20, 40):
                    selected = []
                    for stream in original:
                        state = paper_state(stream["values"], bins)
                        if cutoff:
                            state[stream["values"][:, 0] > cutoff] = -1
                        selected.append({**stream, "state": state})
                    counts, occupancy = count_transitions(selected, bins**3, 10)
                    cached[bins, cutoff] = counts.tocoo(), occupancy
            for path in sorted((OUT / "models/graphs").glob(f"Q3_{pair}_*.json")):
                metadata = json.loads(path.read_text())
                key = metadata["key"]
                bins = int(key.split("_grid")[1]) if "_grid" in key else 20
                with np.load(path.with_suffix(".npz")) as source:
                    mapping = source["mapping"]
                for cutoff in (0, 20, 40):
                    counts, occupancy = cached[bins, cutoff]
                    known = mapping >= 0
                    mass = np.bincount(
                        mapping[known], weights=occupancy[known], minlength=metadata["clusters"]
                    )
                    keep = known[counts.row] & known[counts.col]
                    left, right = mapping[counts.row[keep]], mapping[counts.col[keep]]
                    probability = counts.data[keep] / counts.data[keep].sum()
                    marginal = np.dot(
                        np.bincount(left, weights=probability, minlength=len(mass)),
                        np.bincount(right, weights=probability, minlength=len(mass)),
                    )
                    retention = probability[left == right].sum()
                    rows.append(
                        {
                            "graph_key": key,
                            "recording": short,
                            "trial": short.rsplit("_", 1)[0],
                            "test_relation": "unseen_trio"
                            if short.startswith("E_")
                            else "same_trio_new_day",
                            "pair_type": pair,
                            "test_distance_scope_mm": cutoff or "all",
                            "training_clusters": metadata["clusters"],
                            "test_occupied_clusters": int((mass > 0).sum()),
                            "eligible_frames_weighted": occupancy.sum(),
                            "mapped_frames_weighted": mass.sum(),
                            "mapped_frame_fraction": mass.sum() / occupancy.sum(),
                            "largest_cluster_occupancy_fraction": mass.max() / occupancy.sum(),
                            "eligible_transitions_weighted": counts.data.sum(),
                            "mapped_transition_fraction": counts.data[keep].sum()
                            / counts.data.sum(),
                            "within_retention": retention,
                            "independent_retention": marginal,
                            "retention_excess": retention - marginal,
                            "status": "A10 descriptive; no test refitting or selection",
                        }
                    )
        print(short, "fixed Q3 partition transfer summarized", flush=True)
    table("q3_frozen_partition_transfer", rows)
    json_write(
        OUT / "results/q3_transfer_complete.json",
        {"complete": True, "rows": len(rows), "refitted_on_test": False},
    )


if __name__ == "__main__":
    main()
