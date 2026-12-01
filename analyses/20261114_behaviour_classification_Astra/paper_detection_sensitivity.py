"""Registered paper-coordinate filtering contrast on identical native-frame support."""

from evaluation import evaluate
from geometry import native_features, paper_state, six_state
from inputs import load
from runtime import ALL, OUT, TEST, TRAIN, json_write, np, provenance, runs, sha


def build(short):
    destination = OUT / "derived" / f"{short}_paper_native.npz"
    if destination.exists():
        return
    original = load(short)
    with np.load(OUT / "derived" / f"{short}_features.npz") as data:
        times = data["paper_times"]
        nodes = data["paper_nodes"]
        segment = data["paper_segment"]
    native = original["times"]
    converted = np.full_like(original["raw"], np.nan)
    for fish in range(3):
        valid = np.isfinite(nodes[:, fish]).all(axis=(1, 2))
        for lo, hi in runs(valid, segment[:, fish]):
            if hi - lo < 2:
                continue
            first, last = np.searchsorted(native, [times[lo], times[hi - 1]])
            for node in range(3):
                for axis in range(3):
                    converted[first:last, fish, node, axis] = np.interp(
                        native[first:last], times[lo:hi], nodes[lo:hi, fish, node, axis]
                    )
    features = native_features({**original, "raw": converted})
    state6 = np.stack([six_state(features["six"][:, p]) for p in range(4)], axis=1)
    state3 = np.stack([paper_state(features["values"][:, p]) for p in range(4)], axis=1)
    state6[~features["valid"]] = -1
    state3[~features["valid"]] = -1
    with provenance("astra_paper_native_" + short, OUT / "derived") as record:
        record.input("paper_features", OUT / "derived" / f"{short}_features.npz")
        np.savez_compressed(
            destination,
            paper_state6=state6,
            paper_state3=state3,
            paper_values_native=features["values"],
        )
        record.output("native_grid_paper_features", destination, sha256=sha(destination))
    print(short, "paper-coordinate sensitivity cached", flush=True)


if __name__ == "__main__":
    for short in ALL:
        build(short)
    for target, pair in (("quick_circle", "FM"), ("attack", "MM")):
        for method in ("distance", "distance3d", "distance_paper", "state6", "state6_paper"):
            evaluate(TRAIN, TEST, "primary", target, pair, method, start="paper_common")
    json_write(OUT / "results/paper_detection_sensitivity_complete.json", {"complete": True})
