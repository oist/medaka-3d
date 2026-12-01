"""Partition-independent transition information for all registered null replicates.

The shift control uses exactly the same long continuous runs as the shifted data.
This statistic can be completed independently of the longer Infomap fits.
"""

from graphs import count_transitions
from run_graphs import altered, sequences
from runtime import CFG, OUT, TRAIN, json_write, np, runs, table


def information(sequence):
    counts, occupancy = count_transitions(sequence, 8000, 10)
    coo = counts.tocoo()
    total = float(coo.data.sum())
    p = coo.data / total
    outgoing = np.asarray(counts.sum(axis=1)).ravel() / total
    incoming = np.asarray(counts.sum(axis=0)).ravel() / total
    return {
        "transitions": total,
        "occupied_states": int((occupancy > 0).sum()),
        "mutual_information_bits": float(
            np.sum(p * np.log2(p / (outgoing[coo.row] * incoming[coo.col])))
        ),
        "self_transition_probability": float(p[coo.row == coo.col].sum()),
        "outgoing_entropy_bits": float(
            -np.sum(outgoing[outgoing > 0] * np.log2(outgoing[outgoing > 0]))
        ),
    }


def long_run_control(sequence):
    result = []
    for item in sequence:
        state = item["state"].copy()
        for lo, hi in runs(state >= 0, item["segment"]):
            if hi - lo < 1000:
                state[lo:hi] = -1
        result.append({**item, "state": state})
    return result


if __name__ == "__main__":
    rows = []
    for pair in ("FM", "MM"):
        original = sequences(TRAIN, pair)
        for kind in ("shuffle", "shift"):
            control = original if kind == "shuffle" else long_run_control(original)
            rows.append(
                {
                    "pair_type": pair,
                    "null_type": kind,
                    "condition": "observed_matched_support",
                    "replicate": -1,
                    **information(control),
                }
            )
            for rep in range(CFG["paper"]["null_replicates"]):
                rows.append(
                    {
                        "pair_type": pair,
                        "null_type": kind,
                        "condition": "null",
                        "replicate": rep,
                        "seed": 20261214 + rep,
                        **information(altered(original, kind, 20261214 + rep)),
                    }
                )
            print(pair, kind, "transition statistics complete", flush=True)
            table("null_transition_information", rows)
    json_write(OUT / "results/null_information_complete.json", {"complete": True})
