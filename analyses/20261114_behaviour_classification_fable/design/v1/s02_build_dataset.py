"""Named three-node poses, usability masks and the bout table of each recording.

Per recording:

1. chain slots (pectoral anchor) and the three-node pose from
   ``medaka3d.aquarium.reconstruct_pose`` (observed detections only);
2. the ID-pass review read onto the slots with the existing adapter
   (``build_references``): each slot takes the name F/M1/M2 of the review
   segment containing the frame; frames outside every segment are unknown;
3. two pose versions per named fish:
   ``raw``  - as triangulated, NaN where a node is missing or fails the
              body-length check;
   ``sg``   - the paper's preprocessing scaled to this frame rate: gaps of at
              most ``gap_fill_frames`` filled linearly, then a Savitzky-Golay
              filter (order 2) inside every contiguous run; runs shorter than
              the window are dropped. Filled samples are masked in ``filled``;
4. the bout table from the pinned BORIS export, with the number of frames of
   each bout that are usable and the reason for every unusable frame.

Nothing is scored here. Outputs are local derived arrays (regenerable) plus
small tables; provenance is written beside them.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import bc_common as bc
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from medaka3d.aquarium import reconstruct_pose
from medaka3d.provenance import provenance

# Body-length limits in mm (mouth-pectoral, pectoral-tail). Medians on
# 20251225_K_1_1_FCMC are 7.0 and 17.7 mm; the paper drops skeletons about 1.4x
# longer than typical. Lower bounds remove collapsed skeletons.
LEN_MP = (3.5, 10.0)
LEN_PT = (9.0, 25.0)
# The paper fills gaps <= 5 frames and smooths over 9 frames at 100 fps
# (0.05 s and 0.09 s); at 166 fps these are 8 and 15 frames.
GAP_FILL_FRAMES = 8
SG_WINDOW = 15
SG_ORDER = 2


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[lo, hi) of every contiguous True run."""
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def smooth_fish(points: np.ndarray, ok: np.ndarray, dt: float):
    """Paper-style preprocessing of one fish: (n, 3 nodes, 3) -> smoothed, filled, velocity.

    ``ok`` (n,) marks frames whose three nodes are all usable. Gaps of at most
    GAP_FILL_FRAMES between two usable frames are filled linearly (all nodes),
    then each contiguous run of at least SG_WINDOW frames is filtered.
    """
    n = len(points)
    filled = np.zeros(n, bool)
    work = points.astype(np.float64).copy()
    work[~ok] = np.nan
    have = ok.copy()
    for lo, hi in runs(~ok):
        if lo == 0 or hi == n or hi - lo > GAP_FILL_FRAMES:
            continue
        a, b = work[lo - 1], work[hi]
        w = (np.arange(lo, hi) - (lo - 1)) / (hi - lo + 1)
        work[lo:hi] = a + (b - a) * w[:, None, None]
        filled[lo:hi] = True
        have[lo:hi] = True
    out = np.full_like(work, np.nan)
    vel = np.full((n, 3), np.nan)
    for lo, hi in runs(have):
        if hi - lo < SG_WINDOW:
            continue
        seg = work[lo:hi]
        out[lo:hi] = savgol_filter(seg, SG_WINDOW, SG_ORDER, axis=0, mode="interp")
        vel[lo:hi] = savgol_filter(
            seg[:, 1], SG_WINDOW, SG_ORDER, deriv=1, delta=dt, axis=0, mode="interp"
        )
    return out, filled & np.isfinite(out).all((1, 2)), vel


def build_recording(cfg, stage, name, rec, out_dir: Path):
    rc = cfg["recordings"][name]
    labels = list(cfg["labels"])
    br = bc.six_adapter()
    with np.load(stage.record(rec, f"{name}:chain_label")) as z:
        xyz, source, slot_track = z["xyz"], z["source"], z["slot_track"]
    n = xyz.shape[0]
    chain_valid = np.isfinite(xyz).all(axis=2) & (slot_track >= 0)
    times = np.load(stage.record(rec, f"{name}:frametimes"))[1].astype(np.float64)
    if times.size != n:
        raise ValueError(f"{name}: {n} chain frames, {times.size} acquisition times")
    dt = float(np.median(np.diff(times)))

    det_dir = None
    for view in ("top_cam", "side1_cam", "side2_cam"):
        det_dir = stage.record(rec, f"{name}:cache_{view}").parent
    cal_dir = stage.root / cfg["calibration"]["dir"]
    for key in stage.manifest:
        if key.startswith("calibration:"):
            stage.record(rec, key)
    pose, _residual, chest, _ = reconstruct_pose(
        source, xyz, np.arange(n), det_dir, name, cal_dir
    )
    retri = np.linalg.norm(chest - xyz, axis=-1)

    # ID-pass onto slots, with the existing adapter.
    csv = stage.record(rec, f"{name}:package_csv")
    man = json.loads(stage.record(rec, f"{name}:review_manifest").read_text())
    if man["sources"]["csv_3d"]["sha256"] != stage.manifest[f"{name}:package_csv"]["sha256"]:
        raise ValueError(f"{name}: package CSV differs from the one the GUI displayed")
    pos, interpolated_id = br.load_package_positions(csv, n)
    slot_of_id, match_facts = br.package_to_slots(
        pos, xyz, chain_valid, cfg["package"]["same_slot_max_mm"]
    )
    # The package CSV interpolates chain gaps of up to 100 frames; those positions
    # have no chain slot by construction. Every measured (non-interpolated)
    # package position must coincide with the chain slot of the same index.
    measured = np.isfinite(pos).all(axis=2) & ~interpolated_id
    match_facts["measured_positions"] = int(measured.sum())
    match_facts["measured_matched_fraction"] = float(
        ((slot_of_id >= 0) & measured).sum() / max(measured.sum(), 1)
    )
    match_facts["interpolated_positions"] = int(
        (np.isfinite(pos).all(axis=2) & interpolated_id).sum()
    )
    if (
        match_facts["measured_matched_fraction"] < 0.999
        or match_facts["same_index_fraction"] < 0.9999
    ):
        raise ValueError(f"{name}: package positions do not coincide with the chain")
    for f in ("id_segments.csv", "human_events.csv", "id_pass_summary.json"):
        idp = stage.record(rec, f"{name}:id_pass:{f}").parent
    id_code, covered, danger, pose_bad_id, facts = br.id_pass_codes(idp, n, labels)
    name_code = br.to_slots(id_code, slot_of_id, np.int8(-1))
    pose_bad_slot = br.to_slots(pose_bad_id, slot_of_id, False)

    # Per named fish.
    slot_of_fish = np.full((n, 3), -1, np.int8)
    for s in range(3):
        sel = name_code[:, s] >= 0
        slot_of_fish[np.flatnonzero(sel), name_code[sel, s]] = s
    known = slot_of_fish >= 0
    rows = np.arange(n)[:, None]
    safe = np.where(known, slot_of_fish, 0)
    raw = pose[rows, safe].astype(np.float32)  # (n, fish, node, 3)
    raw[~known] = np.nan
    pos_ok = known & chain_valid[rows, safe]
    pose_bad = known & pose_bad_slot[rows, safe]
    l_mp = np.linalg.norm(raw[:, :, 0] - raw[:, :, 1], axis=-1)
    l_pt = np.linalg.norm(raw[:, :, 2] - raw[:, :, 1], axis=-1)
    nodes_ok = np.isfinite(raw).all((2, 3))
    length_ok = (
        (l_mp >= LEN_MP[0]) & (l_mp <= LEN_MP[1]) & (l_pt >= LEN_PT[0]) & (l_pt <= LEN_PT[1])
    )
    raw_ok = pos_ok & nodes_ok & length_ok & ~pose_bad
    sg = np.full(raw.shape, np.nan, np.float32)
    filled = np.zeros((n, 3), bool)
    vel = np.full((n, 3, 3), np.nan, np.float32)
    for k in range(3):
        # Fill only inside identity-known time, so no value crosses an unknown interval.
        s_k, f_k, v_k = smooth_fish(raw[:, k], raw_ok[:, k], dt)
        f_k &= known[:, k]
        s_k[~known[:, k]] = np.nan
        v_k[~known[:, k]] = np.nan
        sg[:, k], filled[:, k], vel[:, k] = s_k, f_k, v_k
    sg_ok = np.isfinite(sg).all((2, 3))

    post = times >= cfg_start_s(cfg)
    reviewer_start = int(facts["analysis_start_frame"])
    tmp_path = out_dir / f"{name}.tmp.npz"
    np.savez_compressed(
        tmp_path,
        pose_raw=raw,
        pose_sg=sg,
        velocity_sg=vel,
        raw_ok=raw_ok,
        sg_ok=sg_ok,
        filled=filled,
        known=known,
        pos_ok=pos_ok,
        pose_bad=pose_bad,
        nodes_ok=nodes_ok,
        length_ok=length_ok,
        slot_of_fish=slot_of_fish,
        review_covered=covered,
        danger=danger,
        times=times,
        post_start=post,
        reviewer_start_frame=np.int64(reviewer_start),
        dt=np.float64(dt),
        labels=np.array(labels),
    )
    os.replace(tmp_path, out_dir / f"{name}.npz")

    # Bout table with the usability of every frame.
    bouts = bc.load_boris_bouts(stage.record(rec, f"{name}:boris"), cfg["fps_nominal"])
    group_of = {b: g for g, members in bc.BEHAVIOUR_GROUPS.items() for b in members}
    recs = []
    for b in bouts.itertuples():
        pair = bc.subject_pair(b.subject)
        row = {
            "recording": name,
            "trial": "_".join(map(str, bc.trial_of(name))),
            "vocabulary": rc["vocabulary"],
            "subject": b.subject,
            "behaviour": b.behaviour,
            "group": group_of.get(b.behaviour, "other"),
            "actor": pair[0] if pair else "",
            "target": pair[1] if pair else "",
            "start_frame": b.start_frame,
            "stop_frame": b.stop_frame,
            "start_s": b.start_s,
            "duration_s": b.duration_s,
        }
        if pair and b.stop_frame < n:
            i, j = labels.index(pair[0]), labels.index(pair[1])
            fr = np.arange(b.start_frame, b.stop_frame + 1)
            reason = np.full(fr.size, "usable", dtype=object)
            # Priority order: later assignments override earlier ones.
            pose_missing = ~(sg_ok[fr, i] & sg_ok[fr, j])
            reason[pose_missing] = "pose_incomplete"
            reason[(pose_bad[fr, i] | pose_bad[fr, j])] = "pose_marked_bad"
            reason[~(pos_ok[fr, i] & pos_ok[fr, j]) & known[fr, i] & known[fr, j]] = (
                "position_missing"
            )
            reason[~(known[fr, i] & known[fr, j])] = "identity_unusable"
            reason[fr < reviewer_start] = "before_reviewer_start"
            reason_300 = reason.copy()
            reason_300[~post[fr]] = "before_300s"
            row["n_frames"] = int(fr.size)
            for tag, r in (("", reason_300), ("_revstart", reason)):
                counts = pd.Series(r).value_counts()
                row[f"n_usable{tag}"] = int(counts.get("usable", 0))
                row[f"main_loss_reason{tag}"] = (
                    counts.drop("usable", errors="ignore").idxmax()
                    if counts.get("usable", 0) < fr.size
                    else ""
                )
            for key in (
                "before_300s",
                "before_reviewer_start",
                "identity_unusable",
                "position_missing",
                "pose_marked_bad",
                "pose_incomplete",
            ):
                row[f"n_{key}"] = int((reason_300 == key).sum())
            row["n_filled"] = int((filled[fr, i] | filled[fr, j]).sum())
        recs.append(row)
    bout_columns = [
        "recording", "trial", "vocabulary", "subject", "behaviour", "group", "actor", "target",
        "start_frame", "stop_frame", "start_s", "duration_s", "n_frames", "n_usable",
        "main_loss_reason", "n_usable_revstart", "main_loss_reason_revstart", "n_before_300s",
        "n_before_reviewer_start", "n_identity_unusable", "n_position_missing",
        "n_pose_marked_bad", "n_pose_incomplete", "n_filled",
    ]
    bout_table = pd.DataFrame(recs, columns=bout_columns)
    bout_table.to_csv(out_dir / f"{name}_bouts.csv", index=False)

    def frac(mask):
        return float(mask[post].mean())

    summary = {
        "frames": int(n),
        "dt_s": dt,
        "first_frame_at_300s": int(np.argmax(post)),
        "reviewer_start_frame": reviewer_start,
        "reviewer_start_s": float(times[reviewer_start]),
        "seconds_after_300": float(times[-1] - times[np.argmax(post)]),
        "package_match": match_facts,
        "review": facts,
        "retriangulated_pectoral_p999_mm": float(np.nanpercentile(retri, 99.9)),
        "after_300s_fraction_of_fish_frames": {
            "identity_known": frac(known),
            "position_ok": frac(pos_ok),
            "three_nodes_triangulated": frac(pos_ok & nodes_ok),
            "raw_ok": frac(raw_ok),
            "sg_ok": frac(sg_ok),
            "sg_filled": frac(filled),
            "pose_marked_bad": frac(pose_bad),
        },
        "after_300s_fraction_of_frames_all_three_fish_sg_ok": float(sg_ok.all(1)[post].mean()),
        "body_length_median_mm": {
            lab: [float(np.nanmedian(l_mp[:, k])), float(np.nanmedian(l_pt[:, k]))]
            for k, lab in enumerate(labels)
        },
    }
    return summary, bout_table


def cfg_start_s(cfg) -> float:
    return float(cfg.get("design", {}).get("analysis_start_s", 300.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", nargs="*", default=None)
    parser.add_argument("--tag", default="all")
    args = parser.parse_args()
    cfg = bc.load_config()
    stage = bc.Stage(cfg)
    out_dir = Path(cfg["local_stage"]) / "derived" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = args.recordings or list(cfg["recordings"])
    report = {}
    with provenance("bc_build_dataset", out_dir, name=f"bc_build_dataset__{args.tag}") as rec:
        rec.param("recordings", names)
        rec.param("length_limits_mm", {"mouth_pectoral": LEN_MP, "pectoral_tail": LEN_PT})
        rec.param("gap_fill_frames", GAP_FILL_FRAMES)
        rec.param("savgol", {"window": SG_WINDOW, "order": SG_ORDER})
        rec.param("analysis_start_s", cfg_start_s(cfg))
        for name in names:
            print(name, flush=True)
            summary, _ = build_recording(cfg, stage, name, rec, out_dir)
            report[name] = summary
            bc.write_json(out_dir / f"{name}_summary.json", summary)
            rec.output(f"{name}:dataset", out_dir / f"{name}.npz")
            rec.output(f"{name}:bouts", out_dir / f"{name}_bouts.csv")
    for name, s in report.items():
        print(name, json.dumps(s["after_300s_fraction_of_fish_frames"], default=float))


if __name__ == "__main__":
    main()
