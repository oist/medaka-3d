"""Cache independent geometry once per recording without behavioral model fitting."""

import argparse

from geometry import native_features, pair_values, paper_nodes, paper_state, six_state
from inputs import PAIRS, load
from runtime import ALL, OUT, TRAIN, json_write, np, provenance, sha


def build(short):
    destination = OUT / "derived" / f"{short}_features.npz"
    if destination.exists():
        return
    data = load(short)
    native = native_features(data)
    states3 = np.stack([paper_state(native["values"][:, p]) for p in range(4)], axis=1)
    states6 = np.stack([six_state(native["six"][:, p]) for p in range(4)], axis=1)
    states3[~native["valid"]] = -1
    states6[~native["valid"]] = -1
    arrays = {**native, "state3": states3, "state6": states6, "times": data["times"]}
    paper = paper_nodes(data)
    values = np.stack([pair_values(paper["nodes"], a, b) for a, b in PAIRS], axis=1)
    arrays.update(
        paper_values=values.astype(np.float32),
        paper_nodes=paper["nodes"],
        paper_times=paper["times"],
        paper_segment=paper["segment"],
        paper_extra_filled=paper["extra_filled"],
    )
    raw = paper_nodes(data, filtered=False)
    arrays.update(
        raw100_values=np.stack([pair_values(raw["nodes"], a, b) for a, b in PAIRS], axis=1).astype(
            np.float32
        ),
        raw100_segment=raw["segment"],
    )
    with provenance(f"astra_features_{short}", OUT / "derived") as record:
        record.input("named_nodes", OUT / "derived" / f"{short}_nodes.npz")
        for source in ("features.py", "geometry.py"):
            record.input(
                source,
                __import__("pathlib").Path(__file__).with_name(source),
                sha256=sha(__import__("pathlib").Path(__file__).with_name(source)),
            )
        np.savez_compressed(destination, **arrays)
        record.output("features", destination, sha256=sha(destination))
    json_write(
        OUT / "derived" / f"{short}_feature_summary.json",
        {
            "native_state3_valid": (states3 >= 0).sum(axis=0).tolist(),
            "native_state6_valid": (states6 >= 0).sum(axis=0).tolist(),
            "paper_complete_pair_frames": np.isfinite(values).all(axis=2).sum(axis=0).tolist(),
            "paper_extra_filled_node_samples": int(paper["extra_filled"].sum()),
        },
    )
    print(short, "features cached", flush=True)


def read(short):
    with np.load(OUT / "derived" / f"{short}_features.npz") as source:
        return dict(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["train", "all"], default="train")
    args = parser.parse_args()
    for name in TRAIN if args.phase == "train" else ALL:
        build(name)
