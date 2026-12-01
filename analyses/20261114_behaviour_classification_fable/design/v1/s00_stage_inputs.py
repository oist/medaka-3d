"""Copy the fixed inputs to local disk once, verifying SHA-256 after the copy.

The share runs at about 10 MB/s, so every later step reads the staged copies.
Nothing under the data parent is written. The manifest records, for every
input, its source path, size, modification time and SHA-256 (of the staged
bytes, re-hashed after the copy); later steps refuse a staged file whose hash
differs from the manifest.

Usage (repository root, project virtualenv):

    .venv/Scripts/python.exe analyses/20261114_behaviour_classification_fable/s00_stage_inputs.py
    ... --what review_data    # also stage the large per-recording review_data.npz
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import bc_common as bc

from medaka3d.types import VIEWS


def planned(cfg, root: Path, what: set[str]) -> list[tuple[str, Path]]:
    """(key, source path) for every input of the selected kinds."""
    items: list[tuple[str, Path]] = []
    for name, rc in cfg["recordings"].items():
        pkg = rc["package"]
        if "chain" in what:
            items.append((f"{name}:chain_label", bc.chain_label_source(cfg, root, name)))
            items.append((f"{name}:frametimes", bc.frametimes_source(root, name)))
        if "detections" in what:
            for view in VIEWS:
                items.append(
                    (f"{name}:cache_{view}", root / rc["cache_dir"] / f"{name}__{view}.npz")
                )
        if "package" in what:
            items.append(
                (
                    f"{name}:package_csv",
                    root / cfg["package"]["csv_template"].format(rec=name, pkg=pkg),
                )
            )
            items.append(
                (
                    f"{name}:review_manifest",
                    root / cfg["package"]["manifest_template"].format(rec=name, pkg=pkg),
                )
            )
            idp = root / cfg["package"]["id_pass_template"].format(rec=name, pkg=pkg)
            for f in ("id_segments.csv", "human_events.csv", "id_pass_summary.json"):
                items.append((f"{name}:id_pass:{f}", idp / f))
        if "review_data" in what:
            items.append(
                (
                    f"{name}:review_data",
                    root / cfg["package"]["review_data_template"].format(rec=name, pkg=pkg),
                )
            )
    if "calibration" in what:
        cal = root / cfg["calibration"]["dir"]
        for path in sorted(cal.rglob("*")):
            if path.is_file():
                items.append((f"calibration:{path.relative_to(cal).as_posix()}", path))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--what",
        nargs="+",
        default=["chain", "detections", "package", "calibration"],
        choices=["chain", "detections", "package", "calibration", "review_data"],
    )
    parser.add_argument("--recordings", nargs="*", default=None)
    args = parser.parse_args()
    cfg = bc.load_config()
    if args.recordings:
        cfg["recordings"] = {k: v for k, v in cfg["recordings"].items() if k in args.recordings}
    root = bc.data_parent()
    stage = Path(cfg["local_stage"]) / "inputs"
    manifest_path = stage / "stage_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    for key, src in planned(cfg, root, set(args.what)):
        dst = stage / src.relative_to(root)
        entry = manifest.get(key)
        if entry and dst.is_file() and dst.stat().st_size == entry["size"]:
            continue
        if not src.is_file():
            raise FileNotFoundError(f"{key}: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        stat = src.stat()
        if dst.stat().st_size != stat.st_size:
            raise OSError(f"{key}: size differs after copy")
        manifest[key] = {
            "source": str(src),
            "relative": src.relative_to(root).as_posix(),
            "size": stat.st_size,
            "source_mtime": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
            "sha256": bc.sha256(dst),
            "staged_at": datetime.now(UTC).isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        print(f"staged {key} ({stat.st_size / 1e6:.1f} MB)", flush=True)
    # The BORIS files were extracted from the pinned commit with `git archive`.
    boris_dir = Path(cfg["local_stage"]) / cfg["boris"]["local_dir"]
    for name, rc in cfg["recordings"].items():
        path = boris_dir / rc["boris"]
        manifest[f"{name}:boris"] = {
            "source": f"{cfg['boris']['repository']}@{cfg['boris']['commit']}:"
            f"archive/boris/{rc['boris']}",
            "relative": f"archive/boris/{rc['boris']}",
            "size": path.stat().st_size,
            "sha256": bc.sha256(path),
        }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"{len(manifest)} inputs in {manifest_path}")


if __name__ == "__main__":
    main()
