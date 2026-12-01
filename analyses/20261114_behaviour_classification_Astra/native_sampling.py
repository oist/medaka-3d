"""Registered native-clock sensitivity, holding the paper-filtered coordinates fixed."""

from graphs import fit_graph
from model_data import record
from runtime import OUT, TRAIN, json_write, np, table


def nearest_future(times, lag):
    desired = times + lag
    right = np.minimum(np.searchsorted(times, desired), len(times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(times[left] - desired) < np.abs(times[right] - desired), left, right)


if __name__ == "__main__":
    rows = []
    for pair in ("FM", "MM"):
        sequences, delays = [], []
        for short in TRAIN:
            data = record(short)
            targets = nearest_future(data["times"], 0.1)
            for p in range(2) if pair == "FM" else range(2, 4):
                state = data["paper_state3"][:, p].copy()
                state[data["times"] < 300] = -1
                sequences.append(
                    {
                        "state": state,
                        "segment": data["segment"][:, p],
                        "target_index": targets,
                        "weight": 1 if pair == "FM" else 0.5,
                    }
                )
            delays.extend((data["times"][targets[:-20]] - data["times"][:-20]).tolist())
        _, stats = fit_graph("Q1_" + pair + "_native_clock_filtered", sequences, lag=0)
        rows.append(
            {
                **stats,
                "pair_type": pair,
                "requested_lag_s": 0.1,
                "median_candidate_lag_s": float(np.median(delays)),
                "min_candidate_lag_s": float(np.min(delays)),
                "max_candidate_lag_s": float(np.max(delays)),
                "sampling": "native acquisition clock; nearest future endpoint; "
                "continuous support required",
                "coordinates": "paper-filtered 100 Hz coordinates resampled within valid runs",
            }
        )
        table("native_sampling_graphs", rows)
    json_write(OUT / "results/native_sampling_complete.json", {"complete": True})
