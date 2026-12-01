"""Reuse existing review/chain loaders, then align nodes to supported named fish."""

import argparse
import importlib.util
import json
from pathlib import Path

from runtime import (
    ALL,
    CFG,
    HERE,
    OUT,
    TEST,
    TRAIN,
    inventory,
    json_write,
    np,
    pd,
    provenance,
    require_registered,
    sha,
    table,
)

CACHE = OUT / "inputs"
LABELS = ["F", "M1", "M2"]
PAIRS = ((1, 0), (2, 0), (1, 2), (2, 1))
PAIR_NAMES = ("M1-F", "M2-F", "M1-M2", "M2-M1")
SUBJECT_PAIRS = {"m1tf": (1, 0), "m2tf": (2, 0), "m1tm2": (1, 2), "m2tm1": (2, 1), "m1m2": (1, 2)}


def adapter():
    path = HERE.parent / "20261108_six_recording_identity/build_references.py"
    spec = importlib.util.spec_from_file_location("existing_review_adapter", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def annotation(short):
    row = inventory().loc[short]
    source = CACHE / "boris" / Path(row.boris_git_path).name
    assert sha(source) == row.boris_sha256
    data = pd.read_csv(source).fillna("")
    data["label"] = data.Behavior.map(lambda s: " ".join(str(s).casefold().split()))
    data["subject"] = data.Subject.map(lambda s: str(s).strip().casefold())
    data["source_frame"] = np.floor(data.Time.astype(float) * 166 + 0.5).astype(int)
    open_bouts = {}
    bouts, issues = [], []
    for index, event in data.iterrows():
        key = (event.subject, event.label)
        kind = event["Behavior type"]
        if kind == "START":
            if key in open_bouts:
                raise ValueError(f"Unclosed START: {short}: {key}")
            open_bouts[key] = (index, int(event.source_frame))
        elif kind in ("STOP", "POINT"):
            if kind == "STOP":
                if key not in open_bouts:
                    raise ValueError(f"STOP without START: {short}: {key}")
                first_row, first = open_bouts.pop(key)
            else:
                first_row, first = index, int(event.source_frame)
            last = int(event.source_frame)
            if last < first:
                raise ValueError("Negative annotation duration")
            pair = SUBJECT_PAIRS.get(event.subject, (-1, -1))
            family = next(
                (
                    target
                    for target in ("quick_circle", "attack", "wrap")
                    if event.label in CFG["evaluation"][target]
                ),
                "excluded",
            )
            bouts.append(
                {
                    "recording": short,
                    "bout_id": f"{short}:{first_row}",
                    "subject": event.subject,
                    "label": event.label,
                    "family": family,
                    "start": first,
                    "stop": last + 1,
                    "actor": pair[0],
                    "target": pair[1],
                    "point": kind == "POINT",
                    "start_row": first_row,
                    "stop_row": index,
                }
            )
        image = pd.to_numeric(event["Image index"], errors="coerce")
        if np.isfinite(image) and abs(image - event.source_frame) > 1:
            issues.append(
                {
                    "recording": short,
                    "row": index,
                    "label": event.label,
                    "time_s": event.Time,
                    "time_mapped_frame": event.source_frame,
                    "image_index": image,
                    "difference_frames": image - event.source_frame,
                }
            )
    if open_bouts:
        raise ValueError(f"Open bouts at file end: {short}: {open_bouts}")
    # Keep actor-only annotations unresolved; downstream audits must retain these bouts.
    media = float(str(data["Media duration (s)"].iloc[0]).split("|")[0])
    return pd.DataFrame(bouts), issues, media


def build(short):
    require_registered(test=short in TEST)
    destination = OUT / "derived" / f"{short}_nodes.npz"
    if destination.exists():
        return
    info = inventory().loc[short]
    base = CACHE / info.recording
    load = adapter()
    chain = CACHE / "chain" / Path(info.chain_source).name
    assert sha(chain) == info.chain_sha256
    with np.load(chain) as source:
        anchors, track = source["xyz"], source["slot_track"]
    n = len(anchors)
    valid_chain = np.isfinite(anchors).all(axis=2) & (track >= 0)
    csv = base / f"{info.package}_3d.csv"
    manifest = json.loads((base / "review_manifest.json").read_text())
    assert sha(csv) == manifest["sources"]["csv_3d"]["sha256"]
    positions, interpolated = load.load_package_positions(csv, n)
    slots, facts = load.package_to_slots(positions, anchors, valid_chain, 1.0)
    facts["original_global_gate_passed"] = facts["matched_fraction"] >= 0.995
    if not facts["original_global_gate_passed"]:
        # Amendment A1: missing chain positions are excluded, never assigned identities.
        finite_package = np.isfinite(positions).all(axis=2)
        unmatched = finite_package & (slots < 0)
        same_index_distance = np.linalg.norm(positions - anchors, axis=2)
        assert facts["same_index_fraction"] == 1.0
        assert not np.any(unmatched & valid_chain)
        assert np.all(same_index_distance[finite_package & valid_chain] <= 1e-3)
        facts["global_gate_exception"] = "A1: every unmatched package position has invalid C34"
        facts["excluded_chain_missing_positions"] = int(unmatched.sum())
    names, covered, danger, pose_bad, review = load.id_pass_codes(base / "id_pass", n, LABELS)
    named_slot = load.to_slots(names, slots, np.int8(-1))
    assert named_slot.shape == anchors.shape[:2]
    review_segments = pd.read_csv(base / "id_pass/id_segments.csv")
    segment = np.full(n, -1, np.int32)
    for index, item in review_segments.iterrows():
        segment[int(item.start) : int(item.end) + 1] = index
    times = np.load(base / "top_cam/frametimes.npy")
    assert times.shape == (2, n) and np.array_equal(times[0], np.arange(1, n + 1))
    times = times[1]
    assert np.all(np.diff(times) > 0) and times[0] == 0
    for view in ("side1_cam", "side2_cam"):
        other = np.load(base / view / "frametimes.npy")
        assert other.shape == (2, n) and np.max(np.abs(other[1] - times)) < 0.01
    with np.load(base / "review_data.npz") as source:
        assert source["fish_ids"].tolist() == ["ID_1", "ID_2", "ID_3"]
        assert source["node_names"].tolist() == ["mouth", "pectoral", "tail"]
        assert np.array_equal(source["frames"], np.arange(n))
        assert np.allclose(source["xyz"], positions, equal_nan=True, atol=1e-3)
        raw, filled = source["nodes3d"], source["nodes3d_filled"]
        node_source = source["node_source"]
    arrays = {
        "raw": np.full_like(raw, np.nan),
        "filled": np.full_like(filled, np.nan),
        "node_source": np.full_like(node_source, -1),
        "identity_ok": np.zeros((n, 3), bool),
        "pose_ok": np.zeros((n, 3), bool),
        "interpolated": np.zeros((n, 3), bool),
        "segment": np.full((n, 3), -1, np.int32),
        "times": times,
        "review_covered": covered,
        "danger": danger,
        "review_start": np.array(review["analysis_start_frame"]),
    }
    for fish in range(3):
        pid_array = np.full(n, -1, int)
        track_array = np.full(n, -1, np.int64)
        slot_array = np.full(n, -1, int)
        for pid in range(3):
            choose = names[:, pid] == fish
            rows = np.flatnonzero(choose)
            pid_array[choose] = pid
            arrays["raw"][choose, fish] = raw[choose, pid]
            arrays["filled"][choose, fish] = filled[choose, pid]
            arrays["node_source"][choose, fish] = node_source[choose, pid]
            arrays["pose_ok"][choose, fish] = ~pose_bad[choose, pid]
            arrays["interpolated"][choose, fish] = interpolated[choose, pid]
            matched = slots[choose, pid] >= 0
            rows = rows[matched]
            slot_array[rows] = slots[rows, pid]
            track_array[rows] = track[rows, slots[rows, pid]]
            arrays["identity_ok"][rows, fish] = covered[rows] & ~danger[rows]
        boundary = np.r_[
            True,
            (np.diff(segment) != 0)
            | (np.diff(pid_array) != 0)
            | (np.diff(track_array) != 0)
            | (np.diff(slot_array) != 0),
        ]
        arrays["segment"][:, fish] = np.cumsum(boundary)
    bouts, discrepancies, media = annotation(short)
    arrays["annotation_end_frame"] = np.array(round(media * 166))
    with provenance(f"astra_named_nodes_{short}", OUT / "derived") as record:
        for source in (chain, csv, base / "review_data.npz", base / "id_pass/human_events.csv"):
            record.input(source.name, source, sha256=sha(source))
        record.input(
            "existing_loader", HERE.parent / "20261108_six_recording_identity/build_references.py"
        )
        record.input("source", Path(__file__), sha256=sha(__file__))
        record.param("identity_scoring", "None: reviews are analysis inputs only")
        np.savez_compressed(destination, **arrays)
        record.output("named_nodes", destination, sha256=sha(destination))
    bouts.to_csv(OUT / "derived" / f"{short}_bouts.csv", index=False)
    json_write(
        OUT / "derived" / f"{short}_contracts.json",
        {
            "matching": facts,
            "review": review,
            "annotation_image_discrepancies": discrepancies,
            "frames": n,
            "after_300_seconds": float(times[-1] - 300),
        },
    )
    print(short, "named nodes saved; matching", round(facts["matched_fraction"], 5), flush=True)


def load(short):
    require_registered(test=short in TEST)
    with np.load(OUT / "derived" / f"{short}_nodes.npz") as source:
        return dict(source)


def bouts(short):
    return pd.read_csv(OUT / "derived" / f"{short}_bouts.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["train", "all"], default="train")
    args = parser.parse_args()
    selected = TRAIN if args.phase == "train" else ALL
    for name in selected:
        build(name)
    table(f"annotation_bouts_{args.phase}", pd.concat([bouts(s) for s in selected]))
