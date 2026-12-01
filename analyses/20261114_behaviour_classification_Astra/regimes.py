"""Secondary, training-fit Jensen-Shannon regimes; never a behavior evaluation gate."""

from runtime import ALL, OUT, TRAIN, json_write, np, runs, table
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, pdist


def symmetric_state(values):
    valid = np.isfinite(values[:, [0, 3, 4]]).all(axis=1) & (values[:, 0] <= 200)
    state = np.full(len(values), -1, np.int32)
    x = values[valid]
    d = np.minimum((x[:, 0] / 10).astype(int), 19)
    angle_sum = np.minimum(((x[:, 3] + x[:, 4] + 2 * np.pi) / (4 * np.pi) * 20).astype(int), 19)
    difference = np.minimum((np.abs(x[:, 3] - x[:, 4]) / (2 * np.pi) * 20).astype(int), 19)
    state[valid] = (d * 20 + angle_sum) * 20 + difference
    return state


def histogram(state, start, width=6000):
    window = state[start : start + width]
    if len(window) != width or np.count_nonzero(window >= 0) / width < 0.8:
        return None
    count = np.bincount(window[window >= 0], minlength=8000).astype(float)
    return count / count.sum()


def smooth_regime(mask):
    # Unknown (-1) spans remain barriers to the 150-second merge rule.
    out = mask.copy()
    for lo, hi in runs(out >= 0):
        local = out[lo:hi]
        for x, y in runs(local == 0):
            if x > 0 and y < len(local) and y - x < 15000:
                local[x:y] = 1
        for x, y in runs(local == 1):
            if y - x < 15000:
                local[x:y] = 0
    return out


def main():
    windows, intervals, training_metadata = [], [], []
    for pair_type in ("FM", "MM"):
        sequences = {}
        train_hist, train_distance = [], []
        pairs = (0, 1) if pair_type == "FM" else (2,)
        for short in ALL:
            with np.load(OUT / "derived" / f"{short}_features.npz") as data:
                values = data["paper_values"]
                times = data["paper_times"]
            for p in pairs:
                states = symmetric_state(values[:, p])
                sequence = {"state": states, "times": times, "windows": []}
                for start in range(30000, len(states) - 6000 + 1, 3000):
                    hist = histogram(states, start)
                    if hist is None:
                        continue
                    sequence["windows"].append((start, hist))
                    if short in TRAIN:
                        train_hist.append(hist)
                        train_distance.append(float(np.nanmean(values[start : start + 6000, p, 0])))
                sequences[(short, p)] = sequence
        histograms = np.asarray(train_hist)
        if len(histograms) < 2:
            raise RuntimeError("Insufficient eligible training windows for regime fitting")
        distances = pdist(histograms, metric="jensenshannon")
        tree = linkage(distances, method="average")
        branch = fcluster(tree, 2, criterion="maxclust")
        means = {
            label: np.mean(np.asarray(train_distance)[branch == label])
            for label in np.unique(branch)
        }
        interaction = min(means, key=means.get)
        labels = (branch == interaction).astype(int)
        np.savez_compressed(
            OUT / "models" / f"{pair_type}_regimes.npz",
            histograms=histograms,
            linkage=tree,
            branch=branch,
            interaction_label=interaction,
        )
        training_metadata.append(
            {
                "pair_type": pair_type,
                "training_windows": len(histograms),
                "branches": len(means),
                "branch_mean_distance_mm": str(means),
                "selected_lower_distance_branch": interaction,
                "distance": "sqrt(Jensen-Shannon divergence), natural logarithm",
                "interpretation": "Two-branch cut is imposed, not proof of discrete fighting",
            }
        )
        for (short, p), sequence in sequences.items():
            state = sequence["state"]
            mask = np.full(len(state), -1, np.int8)
            starts = [item[0] for item in sequence["windows"]]
            hists = [item[1] for item in sequence["windows"]]
            if hists:
                match = cdist(np.asarray(hists), histograms, metric="jensenshannon")
                nearest = match.argmin(axis=1)
                for row, start in enumerate(starts):
                    label = int(labels[nearest[row]])
                    mask[start + 1500 : start + 4500] = label
                    windows.append(
                        {
                            "recording": short,
                            "pair_type": pair_type,
                            "pair": p,
                            "window_start_s": start / 100,
                            "window_stop_s": (start + 6000) / 100,
                            "interaction_like": label,
                            "nearest_training_window": int(nearest[row]),
                            "nearest_js_distance": float(match[row, nearest[row]]),
                        }
                    )
            mask = smooth_regime(mask)
            changes = (
                np.flatnonzero((mask[1:] != mask[:-1]) & (mask[1:] >= 0) & (mask[:-1] >= 0)) + 1
            )
            for boundary in changes:
                candidates, candidate_hist = [], []
                for center in range(
                    max(33000, boundary - 3000), min(len(state) - 3000, boundary + 3001), 200
                ):
                    hist = histogram(state, center - 3000)
                    if hist is not None:
                        candidates.append(center)
                        candidate_hist.append(hist)
                if candidate_hist:
                    nearest = cdist(
                        np.asarray(candidate_hist), histograms, metric="jensenshannon"
                    ).argmin(axis=1)
                    for center, label in zip(candidates, labels[nearest], strict=True):
                        mask[center - 100 : center + 100] = label
            # Preserve the refinement result; do not silently reapply duration pruning.
            np.savez_compressed(OUT / "derived" / f"{short}_pair{p}_regime.npz", mask=mask)
            for label in (0, 1):
                for lo, hi in runs(mask == label):
                    intervals.append(
                        {
                            "recording": short,
                            "pair_type": pair_type,
                            "pair": p,
                            "start_s": lo / 100,
                            "stop_s": hi / 100,
                            "interaction_like": label,
                            "duration_s": (hi - lo) / 100,
                        }
                    )
            print(short, p, "regime windows", len(starts), flush=True)
    table("regime_windows", windows)
    table("regime_intervals", intervals)
    table("regime_training", training_metadata)
    json_write(
        OUT / "results/regimes_complete.json", {"complete": True, "used_for_behavior_gating": False}
    )


if __name__ == "__main__":
    main()
