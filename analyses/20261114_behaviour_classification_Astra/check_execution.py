"""Audit expected registered graph jobs; never substitute a partial result for completion."""

import hashlib

from runtime import ALL, CFG, OUT, TRAIN, json_write, now, table


def expected_graphs():
    keys = []
    for pair in ("FM", "MM"):
        keys += [f"Q1_{pair}_tau{tau:.2f}" for tau in CFG["paper"]["lag_sweep_s"]]
        keys += [f"Q1_{pair}_seed{seed}" for seed in CFG["paper"]["infomap_seeds"][1:]]
        keys += [
            f"Q1_{pair}_no_filter",
            f"Q1_{pair}_native_clock_filtered",
            f"Q1_{pair}_shift_matched_control",
        ]
        keys += [f"Q1_{pair}_{kind}{rep:02}" for kind in ("shuffle", "shift") for rep in range(19)]
        keys += [
            f"Q3_{pair}_amount{fraction}_{seed}"
            for fraction in CFG["fragmentation"]["sample_fractions"]
            for seed in CFG["fragmentation"]["sampling_seeds"]
        ]
        keys += [
            f"Q3_{pair}_{kind}{cutoff}"
            for kind in ("close", "matched_close")
            for cutoff in (20, 40)
        ]
        keys += [f"Q3_{pair}_grid{bins}" for bins in (5, 10, 20)]
    sets = {tuple(sorted(TRAIN))}
    sets.update(tuple(sorted(s for s in TRAIN if s.startswith(t + "_"))) for t in ("K_1", "P_1"))
    for trial in ("K_1", "P_1", "E_1"):
        sets.add(tuple(sorted(s for s in ALL if s.startswith(trial + "_"))))
        sets.add(tuple(sorted(s for s in ALL if not s.startswith(trial + "_"))))
    for selected in sets:
        signature = hashlib.sha256("|".join(selected).encode()).hexdigest()[:12]
        keys += [
            f"detection_{pair}_{method}_{signature}"
            for pair in ("FM", "MM")
            for method in ("cluster3", "cluster6")
        ]
    return keys


def main():
    folder = OUT / "models/graphs"
    rows = [
        {
            "graph_key": key,
            "complete": (folder / f"{key}.json").exists() and (folder / f"{key}.npz").exists(),
            "lock_present": (folder / f"{key}.lock").exists(),
        }
        for key in expected_graphs()
    ]
    frame = table("execution_graph_audit", rows)
    summary = {
        "checked_at_utc": now(),
        "expected_graphs": len(frame),
        "complete_graphs": int(frame.complete.sum()),
        "remaining_graphs": int((~frame.complete).sum()),
        "jingyi_numbers_opened": False,
    }
    json_write(OUT / "results/execution_progress.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
