"""Registered lag/null/amount/distance/grid comparisons on training recordings."""

import argparse

from geometry import paper_state
from graphs import fit_graph
from inputs import PAIRS
from runtime import CFG, OUT, TRAIN, json_write, np, runs, table


def sequences(recordings, pair_type, bins=20, raw=False):
    result = []
    for name in recordings:
        with np.load(OUT / "derived" / f"{name}_features.npz") as features:
            values = features["raw100_values" if raw else "paper_values"]
            segments = features["raw100_segment" if raw else "paper_segment"]
            times = features["paper_times"]
        for p in range(2) if pair_type == "FM" else range(2, 4):
            a, b = PAIRS[p]
            segment = np.cumsum(
                np.r_[True, (np.diff(segments[:, a]) != 0) | (np.diff(segments[:, b]) != 0)]
            )
            result.append(
                {
                    "state": paper_state(values[:, p], bins),
                    "segment": segment,
                    "values": values[:, p],
                    "times": times,
                    "recording": name,
                    "pair": p,
                    "weight": 1 if pair_type == "FM" else 0.5,
                }
            )
    return result


def altered(source, kind, seed, fraction=1.0, close=np.inf, bins=20):
    rng = np.random.default_rng(seed)
    result = []
    for seq in source:
        state, segment = seq["state"].copy(), seq["segment"].copy()
        values = seq["values"].copy()
        if kind == "shuffle":
            for lo, hi in runs(state >= 0, segment):
                state[lo:hi] = rng.permutation(state[lo:hi])
        elif kind == "shift_control":
            for lo, hi in runs(state >= 0, segment):
                if hi - lo < 1000:
                    state[lo:hi] = -1
        elif kind == "shift":
            for lo, hi in runs(state >= 0, segment):
                if hi - lo < 1000:
                    state[lo:hi] = -1
                    continue
                for column in (0, 3, 4):
                    shift = int(rng.integers(100, hi - lo - 99))
                    values[lo:hi, column] = np.roll(values[lo:hi, column], shift)
            changed = paper_state(values, bins)
            state[state >= 0] = changed[state >= 0]
        elif kind == "matched_close":
            near = state.copy()
            near[values[:, 0] > close] = -1
            budget = sum(max(0, hi - lo - 10) for lo, hi in runs(near >= 0, segment))
            block = (seq["times"] // 30).astype(int)
            blocked = np.cumsum(np.r_[True, (np.diff(segment) != 0) | (np.diff(block) != 0)])
            candidates = list(runs(state >= 0, blocked))
            rng.shuffle(candidates)
            selected = np.full_like(state, -1)
            for lo, hi in candidates:
                if budget <= 0:
                    break
                amount = min(budget, max(0, hi - lo - 10))
                if amount:
                    selected[lo : lo + amount + 10] = state[lo : lo + amount + 10]
                    budget -= amount
            state, segment = selected, blocked
        elif kind == "fraction":
            block = (seq["times"] // 30).astype(int)
            eligible = np.unique(block[state >= 0])
            take = max(1, round(len(eligible) * fraction))
            chosen = rng.choice(eligible, min(take, len(eligible)), replace=False)
            state[~np.isin(block, chosen)] = -1
            segment = np.cumsum(np.r_[True, (np.diff(segment) != 0) | (np.diff(block) != 0)])
        elif kind == "close":
            state[values[:, 0] > close] = -1
        elif kind == "grid":
            changed = paper_state(values, bins)
            state[state >= 0] = changed[state >= 0]
        result.append({**seq, "state": state, "segment": segment, "values": values})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["baseline", "nulls", "fragmentation", "all"], default="baseline"
    )
    args = parser.parse_args()
    rows = []
    for pair_type in ("FM", "MM"):
        seq = sequences(TRAIN, pair_type)
        if args.stage in ("baseline", "all"):
            for tau in CFG["paper"]["lag_sweep_s"]:
                _, stats = fit_graph(f"Q1_{pair_type}_tau{tau:.2f}", seq, lag=round(tau * 100))
                rows.append(
                    {
                        **stats,
                        "question": "Q1",
                        "pair_type": pair_type,
                        "tau_s": tau,
                        "condition": "paper",
                        "split": "training",
                    }
                )
                table("graphs_baseline", rows)
            for seed in CFG["paper"]["infomap_seeds"][1:]:
                _, stats = fit_graph(f"Q1_{pair_type}_seed{seed}", seq, seed=seed)
                rows.append(
                    {
                        **stats,
                        "question": "Q1",
                        "pair_type": pair_type,
                        "tau_s": 0.1,
                        "condition": "paper_seed_sensitivity",
                        "split": "training",
                    }
                )
            _, stats = fit_graph(f"Q1_{pair_type}_no_filter", sequences(TRAIN, pair_type, raw=True))
            rows.append(
                {
                    **stats,
                    "question": "Q1",
                    "pair_type": pair_type,
                    "tau_s": 0.1,
                    "condition": "no_extra_fill_no_filter",
                    "split": "training",
                }
            )
            table("graphs_baseline", rows)
        if args.stage in ("nulls", "all"):
            for kind in ("shuffle", "shift"):
                for rep in range(CFG["paper"]["null_replicates"]):
                    seed = 20261114 + 100 + rep
                    modified = altered(seq, kind, seed)
                    _, stats = fit_graph(f"Q1_{pair_type}_{kind}{rep:02}", modified, seed=seed)
                    rows.append(
                        {
                            **stats,
                            "question": "Q1",
                            "pair_type": pair_type,
                            "tau_s": 0.1,
                            "condition": kind,
                            "replicate": rep,
                            "split": "training",
                        }
                    )
                    table("graphs_nulls", rows)
        if args.stage in ("fragmentation", "all"):
            for seed in CFG["fragmentation"]["sampling_seeds"]:
                for fraction in CFG["fragmentation"]["sample_fractions"]:
                    modified = altered(seq, "fraction", seed, fraction=fraction)
                    _, stats = fit_graph(
                        f"Q3_{pair_type}_amount{fraction}_{seed}", modified, seed=seed
                    )
                    rows.append(
                        {
                            **stats,
                            "question": "Q3",
                            "pair_type": pair_type,
                            "condition": "amount",
                            "fraction": fraction,
                            "split": "training",
                        }
                    )
                    table("graphs_fragmentation", rows)
            for close in CFG["fragmentation"]["close_3d_distance_mm"]:
                for kind in ("close", "matched_close"):
                    modified = altered(seq, kind, 20261114, close=close)
                    _, stats = fit_graph(f"Q3_{pair_type}_{kind}{close}", modified)
                    rows.append(
                        {
                            **stats,
                            "question": "Q3",
                            "pair_type": pair_type,
                            "condition": kind,
                            "distance_mm": close,
                            "split": "training",
                        }
                    )
            for bins in CFG["fragmentation"]["grid_bins"]:
                modified = altered(seq, "grid", 20261114, bins=bins)
                _, stats = fit_graph(f"Q3_{pair_type}_grid{bins}", modified, n_states=bins**3)
                rows.append(
                    {
                        **stats,
                        "question": "Q3",
                        "pair_type": pair_type,
                        "condition": "grid",
                        "bins": bins,
                        "split": "training",
                    }
                )
            table("graphs_fragmentation", rows)
    json_write(OUT / "results" / f"graphs_{args.stage}_complete.json", {"complete": True})


if __name__ == "__main__":
    main()
