"""Precompute label-free training partitions for the frozen primary/LOTO splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

from detectors import partition
from runtime import ALL, OUT, TRAIN, json_write


def one(job):
    train, pair, method = job
    mapping = partition(train, pair, method)
    return {
        "training": train,
        "pair_type": pair,
        "method": method,
        "supported_states": int((mapping >= 0).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-training-recordings", type=int, default=0)
    args = parser.parse_args()
    sets = {tuple(sorted(TRAIN))}
    sets.update(tuple(s for s in TRAIN if s.startswith(t + "_")) for t in ("K_1", "P_1"))
    for trial in ("K_1", "P_1", "E_1"):
        sets.add(tuple(sorted(s for s in ALL if s.startswith(trial + "_"))))
        sets.add(tuple(sorted(s for s in ALL if not s.startswith(trial + "_"))))
    # Favor primary split maps before the longer LOTO sets.
    ordered = sorted(
        [s for s in sets if len(s) >= args.min_training_recordings],
        key=lambda s: (len(s), any(x.startswith("E") for x in s), s),
    )
    jobs = [
        (s, pair, method)
        for s in ordered
        for pair in ("FM", "MM")
        for method in ("cluster6", "cluster3")
    ]
    results = []
    suffix = f"_min{args.min_training_recordings}" if args.min_training_recordings else ""
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(one, job) for job in jobs]):
            results.append(future.result())
            json_write(OUT / "results" / f"detection_graphs_progress{suffix}.json", results)
            print("Detection partitions", len(results), "/", len(jobs), flush=True)
