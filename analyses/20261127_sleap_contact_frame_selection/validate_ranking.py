"""Test whether a label-free scene ranking finds the scenes a reviewer marked.

For each reviewed trial, the score is fitted on the other reviewed trials and used to
rank the scenes of the held-out trial. Reported per ranker and number of scenes taken
per recording: the share of taken scenes that lie at a reviewer mark, and the share of
reviewer ranges reached. Simple single-signal rankers are scored alongside the fitted
one under identical conditions (same scenes, same spacing, same marks).

Exploratory: four reviewed trials (one trio each), one reviewer, and the marks record
whether identity could be assigned, not whether the pose was right.

    .venv\\Scripts\\python.exe analyses/20261127_sleap_contact_frame_selection/validate_ranking.py
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime

import fs_common as fs
import numpy as np

from medaka3d import load_paths
from medaka3d.provenance import provenance

TOP_K = (10, 25, 50, 100)


def main() -> None:
    cfg = fs.load_config()
    spacing = cfg["selection"]["spacing_scenes"]
    data = {}
    for experiment in cfg["input"]["recordings"]:
        rec = fs.load_recording(cfg, experiment)
        if not rec.reviewed:
            continue
        X, y, names, start, size = fs.scene_table(cfg, rec)
        ranges = []
        for kind in cfg["score"]["positive_kinds"]:
            for a, b in rec.marks.get(kind, []):
                first, last = (a - start) // size, (b - start) // size
                if last >= 0 and first <= len(y) - 1:
                    ranges.append((max(first, 0), min(last, len(y) - 1)))
        data[experiment] = {"trial": rec.trial, "X": X, "y": y, "ranges": ranges, "names": names}
        print(f"{experiment}: {len(y)} scenes, {int(y.sum())} at a mark, {len(ranges)} ranges")

    names = next(iter(data.values()))["names"]
    column = {name: i for i, name in enumerate(names)}
    trials = sorted({d["trial"] for d in data.values()})
    rows = []
    for held in trials:
        train = [d for d in data.values() if d["trial"] != held]
        scaler = fs.Scaler().fit(np.vstack([d["X"] for d in train]))
        model = fs.Logistic(cfg["score"]["l2"]).fit(
            scaler.transform(np.vstack([d["X"] for d in train])),
            np.concatenate([d["y"] for d in train]),
        )
        for experiment, d in data.items():
            if d["trial"] != held:
                continue
            X, y = d["X"], d["y"]
            rng = np.random.default_rng(1)
            rankers = {
                "random": rng.random(len(y)),
                "det<3 any view": X[:, column["det<3 any view"]],
                "det<3 two+ views": X[:, column["det<3 two+ views"]],
                "fish in <2 views": X[:, column["fish in <2 views"]],
                "qc jump + c30_refusal": X[:, column["qc jump"]] + X[:, column["qc c30_refusal"]],
                "closest pair (smaller first)": -X[:, column["closest pair (clipped)"]],
                "fitted on the other trials": model.decision_function(scaler.transform(X)),
            }
            for ranker, score in rankers.items():
                jitter = 1e-9 * rng.random(len(y))
                for k in TOP_K:
                    chosen = fs.pick_spaced(score + jitter, k, spacing)
                    shown = np.zeros(len(y), bool)  # a scene is viewed with one scene either side
                    for i in chosen:
                        shown[max(i - 1, 0) : i + 2] = True
                    rows.append(
                        {
                            "held_out_trial": held,
                            "experiment": experiment,
                            "ranker": ranker,
                            "scenes_taken": k,
                            "scenes_at_mark": int(
                                sum(bool(y[max(i - 1, 0) : i + 2].any()) for i in chosen)
                            ),
                            "ranges": len(d["ranges"]),
                            "ranges_reached": int(
                                sum(bool(shown[a : b + 1].any()) for a, b in d["ranges"])
                            ),
                            "scenes": len(y),
                            "scenes_at_any_mark": int(y.sum()),
                        }
                    )

    out_dir = (
        load_paths().work_dir
        / "analyses"
        / cfg["analysis"]["slug"]
        / f"validation_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    )
    with provenance("validate_ranking", out_dir) as record:
        record.param("config", cfg)
        record.param("reviewed_recordings", sorted(data))
        record.param("n_trials", len(trials))
        path = out_dir / "ranking_leave_one_trial_out.csv"
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        record.output("ranking", path)

    print(f"\nwrote {out_dir}\n")
    base = sum(d["y"].sum() for d in data.values()) / sum(len(d["y"]) for d in data.values())
    print(
        f"scenes at a reviewer mark: {100 * base:.2f}% of {sum(len(d['y']) for d in data.values())}"
    )
    print(f"{'ranker':30s}" + "".join(f"  top {k:<3d} at mark / ranges reached" for k in TOP_K))
    for ranker in dict.fromkeys(r["ranker"] for r in rows):
        line = f"{ranker:30s}"
        for k in TOP_K:
            sel = [r for r in rows if r["ranker"] == ranker and r["scenes_taken"] == k]
            at_mark = 100 * sum(r["scenes_at_mark"] for r in sel) / (k * len(sel))
            reached = 100 * sum(r["ranges_reached"] for r in sel) / sum(r["ranges"] for r in sel)
            line += f"  {at_mark:14.1f}% / {reached:5.1f}%        "
        print(line)
    print("\nby held-out trial, 25 scenes per recording (at mark % / ranges reached % / ranges):")
    for ranker in ("random", "closest pair (smaller first)", "fitted on the other trials"):
        line = f"{ranker:30s}"
        for held in trials:
            sel = [
                r
                for r in rows
                if r["ranker"] == ranker and r["scenes_taken"] == 25 and r["held_out_trial"] == held
            ]
            at_mark = 100 * sum(r["scenes_at_mark"] for r in sel) / (25 * len(sel))
            n_ranges = sum(r["ranges"] for r in sel)
            reached = 100 * sum(r["ranges_reached"] for r in sel) / max(n_ranges, 1)
            line += f"  {held}: {at_mark:4.0f} / {reached:4.0f} / {n_ranges:3d}"
        print(line)


if __name__ == "__main__":
    main()
