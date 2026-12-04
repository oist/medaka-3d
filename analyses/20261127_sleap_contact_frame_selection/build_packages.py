"""Build the labelling packages for one selection run.

Each package holds ``batch_size`` moments x 3 views with the frames embedded, in the
layout the three-pane annotator needs (see ``tools/s05_build_round2_seed.py``): one
video per (experiment, view) backed by the original mp4, a 3-node skeleton, and the
current model's detections as editable seed instances. The seeds are what the model
got wrong in these scenes, so every instance has to be checked, corrected, added or
deleted by the labeller; an untouched seed is not a label.

Written under ``<data parent>/annotations/sleap_contact_seed/<set>-<run stamp>/``, where
``<set>`` is ``[package] set_name`` of the configuration (``contact1``, ``contact2``):

    final/<set>_batchNN_nMMM.pkg.slp        packages to label
    final/<set>_seed_ledger.csv             every seed instance as written
    final/candidates.csv                    the selection table (copy, with its SHA-256)
    qc/*.png                                contact sheets of a sample, seeds drawn
    edits/                                  where the labelled packages come back

Run from the repository root with the project interpreter, contact sheets first::

    python analyses/20261127_sleap_contact_frame_selection/build_packages.py
        --selection <run id> --qc-only --qc-dir <local folder>
    python analyses/20261127_sleap_contact_frame_selection/build_packages.py
        --selection <run id>

Add ``--config config_contact2.toml`` for set contact2.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import fs_common as fs
import numpy as np
import sleap_io as sio

from medaka3d import load_paths
from medaka3d.provenance import provenance

sys.path.insert(0, str(fs.HERE.parents[1] / "tools"))
from s05_build_round2_seed import (
    EDGES,
    NODE_ORDER,
    SKELETON_NAME,
    build_instance,
    verify_annotator_save,
)

COLOURS = ("#ff5050", "#40d0ff", "#ffd040", "#70ff70", "#ff80ff", "#ffffff")


def read_candidates(cfg: dict, run_id: str) -> tuple[list[dict], Path, str]:
    run_dir = load_paths().work_dir / "analyses" / cfg["analysis"]["slug"] / run_id
    table = run_dir / "candidates.csv"
    records = sorted(run_dir.glob("select_*.provenance.json"))
    if len(records) != 1:
        raise SystemExit(f"{run_dir}: expected one selection record, found {records}")
    record = json.loads(records[0].read_text(encoding="utf-8"))
    selected_as = record["params"]["config"]["package"].get("set_name", "contact1")
    if selected_as != cfg["package"]["set_name"]:
        raise SystemExit(f"{run_id} is set {selected_as}, not {cfg['package']['set_name']}")
    if record["status"] != "ok":
        raise SystemExit(f"selection run {run_id} did not finish: {record['status']}")
    digest = fs.sha256(table)
    if digest != record["outputs"]["candidates"]["sha256"]:
        raise SystemExit(f"{table} does not match the SHA-256 in its provenance record")
    with open(table, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("batch", "order_in_batch", "frame"):
            row[key] = int(row[key])
    rows.sort(key=lambda r: (r["batch"], r["order_in_batch"]))
    return rows, table, digest


class Seeds:
    """Model detections of the selected frames, read from the review packages."""

    def __init__(self, cfg: dict):
        self.cfg, self.cache = cfg, {}

    def instances(self, experiment: str, frame: int) -> dict[str, list[dict]]:
        if experiment not in self.cache:
            with np.load(fs.package_dir(self.cfg, experiment) / "detections.npz") as d:
                self.cache = {
                    experiment: (d["det"], float(d["scale"]), int(d["none"]))
                }  # one recording at a time
        det, scale, none = self.cache[experiment]
        out = {}
        for v, view in enumerate(fs.VIEWS):
            rows = []
            for inst in det[frame, v]:
                valid = (inst != none).all(axis=1)
                if not valid.any():
                    continue
                rows.append(
                    {
                        name: (inst[k] / scale if valid[k] else None, bool(valid[k]))
                        for k, name in enumerate(NODE_ORDER)
                    }
                )
            out[view] = rows
        return out


def describe_set(rows: list[dict]) -> str:
    """The size of a set in one phrase, for the annotator's README."""
    batches = sorted({r["batch"] for r in rows})
    return (
        f"{len(rows)} moments from {len({r['experiment'] for r in rows})} recordings "
        f"({len({r['trial'] for r in rows})} trials) in {len(batches)} "
        f"batch{'es' if len(batches) > 1 else ''}"
    )


def contact_sheet(path: Path, moment: dict, images: dict, seeds: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
    for ax, view in zip(axes, fs.VIEWS, strict=True):
        ax.imshow(images[view], cmap="gray", vmin=0, vmax=255)
        for i, nodes in enumerate(seeds[view]):
            colour = COLOURS[i % len(COLOURS)]
            pts = [nodes[n][0] for n in NODE_ORDER]
            line = np.array([p for p in pts if p is not None])
            if len(line) > 1:
                ax.plot(line[:, 0], line[:, 1], "-", color=colour, lw=1.0)
            for name, marker in zip(NODE_ORDER, ("o", "s", "x"), strict=True):
                if nodes[name][0] is not None:
                    ax.plot(*nodes[name][0], marker, color=colour, ms=6, mfc="none", mew=1.4)
        ax.set_title(f"{view}: {len(seeds[view])} seed instances", fontsize=11)
        ax.set_axis_off()
    fig.suptitle(
        f"{moment['moment_id']}  {moment['experiment']}  frame {moment['frame']}  "
        f"score {moment['score']}  closest pair {moment['closest_pair_mm']} mm  "
        f"fish-view pairs seen {moment['fish_view_pairs_seen_of_9']}/9  "
        f"({moment['pick_kind']}, {moment['planned_use']})   o mouth, square pectoral, x tail",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--selection",
        required=True,
        help="Run id of select_moments.py, e.g. selection_20261127T093000Z.",
    )
    parser.add_argument(
        "--qc-only", action="store_true", help="Write only the contact sheets, to a local folder."
    )
    parser.add_argument("--qc-dir", type=Path, default=None, help="Folder for --qc-only output.")
    parser.add_argument(
        "--config",
        default="config.toml",
        help="Configuration file of this folder that selected the run (one per set).",
    )
    args = parser.parse_args()

    cfg = fs.load_config(args.config)
    set_name = cfg["package"]["set_name"]
    paths = load_paths()
    rows, table, digest = read_candidates(cfg, args.selection)
    seeds = Seeds(cfg)
    videos: dict[tuple[str, str], object] = {}

    def video(experiment: str, view: str):
        key = (experiment, view)
        if key not in videos:
            videos[key] = sio.load_video(str(paths.video(experiment, view)))
        return videos[key]

    rng = np.random.default_rng(cfg["package"]["qc_seed"])
    qc_ids = {
        rows[i]["moment_id"]
        for i in rng.choice(
            len(rows), size=min(cfg["package"]["qc_moments"], len(rows)), replace=False
        )
    }

    def sheet(moment: dict, directory: Path) -> None:
        images = {
            v: np.asarray(video(moment["experiment"], v)[moment["frame"]]).squeeze()
            for v in fs.VIEWS
        }
        images = {v: (im[..., 0] if im.ndim == 3 else im) for v, im in images.items()}
        directory.mkdir(parents=True, exist_ok=True)
        contact_sheet(
            directory / f"{moment['moment_id']}_{moment['experiment']}_{moment['frame']}.png",
            moment,
            images,
            seeds.instances(moment["experiment"], moment["frame"]),
        )

    if args.qc_only:
        if args.qc_dir is None:
            raise SystemExit("--qc-only needs --qc-dir")
        for moment in sorted(
            (r for r in rows if r["moment_id"] in qc_ids),
            key=lambda r: (r["experiment"], r["frame"]),
        ):
            sheet(moment, args.qc_dir)
            print(f"sheet {moment['moment_id']} {moment['experiment']} {moment['frame']}")
        return

    name = f"{set_name}-" + args.selection.rsplit("_", 1)[-1]
    out_dir = fs.data_parent() / cfg["package"]["annotations_dir"] / name
    final_dir = out_dir / "final"
    if final_dir.exists():
        raise SystemExit(f"{final_dir} exists; packages are not overwritten")
    final_dir.mkdir(parents=True)
    (out_dir / "edits").mkdir()

    with provenance("build_packages", out_dir) as record:
        record.params_from(args)
        record.param("config", cfg)
        record.input("candidates", table, sha256=digest)
        skeleton = sio.Skeleton(
            nodes=list(NODE_ORDER), edges=[list(e) for e in EDGES], name=SKELETON_NAME
        )
        ledger, written = [], []
        for batch in sorted({r["batch"] for r in rows}):
            moments = [r for r in rows if r["batch"] == batch]
            frames, used = [], {}
            for moment in sorted(moments, key=lambda r: (r["experiment"], r["frame"])):
                by_view = seeds.instances(moment["experiment"], moment["frame"])
                for view in fs.VIEWS:
                    vid = video(moment["experiment"], view)
                    used.setdefault(id(vid), vid)
                    frames.append(
                        sio.LabeledFrame(
                            video=vid,
                            frame_idx=moment["frame"],
                            instances=[build_instance(nodes, skeleton) for nodes in by_view[view]],
                        )
                    )
                    for index, nodes in enumerate(by_view[view]):
                        entry = {
                            "moment_id": moment["moment_id"],
                            "batch": batch,
                            "experiment": moment["experiment"],
                            "view": view,
                            "frame_idx": moment["frame"],
                            "instance": index,
                        }
                        for node in NODE_ORDER:
                            xy = nodes[node][0]
                            entry[f"{node}_x"] = "" if xy is None else round(float(xy[0]), 1)
                            entry[f"{node}_y"] = "" if xy is None else round(float(xy[1]), 1)
                        ledger.append(entry)
                    if not by_view[view]:
                        ledger.append(
                            {
                                "moment_id": moment["moment_id"],
                                "batch": batch,
                                "experiment": moment["experiment"],
                                "view": view,
                                "frame_idx": moment["frame"],
                                "instance": "",
                            }
                        )
                if moment["moment_id"] in qc_ids:
                    sheet(moment, out_dir / "qc")
            labels = sio.Labels(
                skeletons=[skeleton], videos=list(used.values()), labeled_frames=frames
            )
            package = final_dir / f"{set_name}_batch{batch:02d}_n{len(moments)}.pkg.slp"
            print(
                f"batch {batch}: {len(moments)} moments, {len(frames)} view-frames, "
                f"{len(used)} videos -> {package.name}"
            )
            sio.save_slp(labels, str(package), embed=True)
            check = verify_annotator_save(package)
            print(f"  annotator save check: {json.dumps(check)}")
            if not check.get("ok") or check["collapsed"] or check["frames"] != len(frames):
                raise SystemExit(
                    f"{package.name} does not survive the annotator's save path: {check}"
                )
            record.output(f"batch{batch:02d}", package, sha256=fs.sha256(package))
            written.append(
                {
                    "batch": batch,
                    "moments": len(moments),
                    "view_frames": len(frames),
                    "videos": len(used),
                    "size_mb": round(package.stat().st_size / 1e6, 1),
                    "annotator_save_check": check,
                }
            )

        ledger_path = final_dir / f"{set_name}_seed_ledger.csv"
        fields = ["moment_id", "batch", "experiment", "view", "frame_idx", "instance"] + [
            f"{n}_{a}" for n in NODE_ORDER for a in ("x", "y")
        ]
        with open(ledger_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, restval="")
            writer.writeheader()
            writer.writerows(ledger)
        record.output("seed_ledger", ledger_path, sha256=fs.sha256(ledger_path))
        shutil.copyfile(table, final_dir / "candidates.csv")
        record.output("candidates_copy", final_dir / "candidates.csv", sha256=digest)
        notes_path = final_dir / f"{set_name}_label_notes.csv"
        with open(notes_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "batch",
                    "order_in_batch",
                    "moment_id",
                    "experiment",
                    "frame",
                    "done",
                    "undecidable",
                    "note",
                    "reviewer",
                    "date",
                ]
            )
            for r in sorted(rows, key=lambda r: (r["batch"], r["experiment"], r["frame"])):
                writer.writerow(
                    [
                        r["batch"],
                        r["order_in_batch"],
                        r["moment_id"],
                        r["experiment"],
                        r["frame"],
                        "",
                        "",
                        "",
                        "",
                        "",
                    ]
                )
        record.output("label_notes_template", notes_path)
        readme = (fs.HERE / "package_files" / "ANNOTATOR_README.md").read_text(encoding="utf-8")
        readme = readme.replace("__SET__", set_name).replace("__SUMMARY__", describe_set(rows))
        (out_dir / "ANNOTATOR_README.md").write_text(readme, encoding="utf-8", newline="\n")
        record.output("ANNOTATOR_README.md", out_dir / "ANNOTATOR_README.md")
        # cmd.exe mis-parses labels and blocks in a batch file with LF endings or
        # non-ASCII text, so the launcher is written as ASCII with CRLF whatever Git did.
        launcher = (
            (fs.HERE / "package_files" / "run_contact_batch.bat")
            .read_bytes()
            .decode("ascii")
            .replace("__SET__", set_name)
        )
        (out_dir / "run_contact_batch.bat").write_bytes(
            "\r\n".join(launcher.splitlines()).encode("ascii") + b"\r\n"
        )
        record.output("run_contact_batch.bat", out_dir / "run_contact_batch.bat")
        record.param("batches", written)
        record.param("seed_instances", sum(1 for e in ledger if e["instance"] != ""))
        record.param("view_frames_without_seed", sum(1 for e in ledger if e["instance"] == ""))

    print(f"\nwrote {out_dir}")
    print(json.dumps(written, indent=1))


if __name__ == "__main__":
    main()
