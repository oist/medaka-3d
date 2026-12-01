"""Copy results from the local stage to this run's output directory on shared storage.

Writes only below ``<data parent>/<config output>`` (this run's own directory):

* ``--results DIR [--subdir NAME]``: ``claims.csv``, ``comparison_with_jingyi.csv``
  (when present), ``tables/``, ``figures/`` and the provenance sidecars of the
  reporting scripts, to the root or to ``NAME/`` (used for the results as
  registered, kept under ``pre_amendment_1/``);
* ``--run DIR --run-name NAME``: raw outputs of the computing scripts (Infomap
  job records and partitions, detection rows, PCA, cluster-behaviour and
  identity-free tables, logs) with their provenance sidecars, to ``NAME/``;
* ``--design``: the design folder (both versions and the amendment) as run,
  with DESIGN.md, README.md and config.toml;
* ``MANIFEST.json``: size and SHA-256 of every file copied by any call.

Existing files are overwritten only inside this run's own directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import bc_common as bc

from medaka3d.provenance import provenance


def copy_tree(src: Path, dst: Path, manifest: dict, root: Path, patterns=("*",)) -> int:
    n = 0
    for pattern in patterns:
        for path in sorted(src.rglob(pattern)):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = bc.sha256(path)
            key = target.relative_to(root).as_posix()
            if not (target.is_file() and target.stat().st_size == path.stat().st_size
                    and bc.sha256(target) == digest):
                shutil.copyfile(path, target)
            manifest[key] = {"size": path.stat().st_size, "sha256": digest}
            n += 1
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--subdir", default=None)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--run-name", default="run")
    parser.add_argument("--design", action="store_true")
    parser.add_argument("--log", type=Path, required=True,
                        help="local directory for this call's provenance sidecar")
    args = parser.parse_args()
    cfg = bc.load_config()
    root = bc.data_parent() / cfg["output"]
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    tag = "__".join(x for x in (args.subdir, args.run_name if args.run else None,
                                "design" if args.design else None) if x) or "root"
    with provenance("bc_publish", args.log, name=f"bc_publish__{tag}") as rec:
        rec.params_from(args)
        rec.param("destination", str(root))
        rec.input("script", Path(__file__), sha256=bc.sha256(Path(__file__)))
        counts = {}
        if args.results is not None:
            dst = root / args.subdir if args.subdir else root
            counts["results"] = copy_tree(args.results, dst, manifest, root,
                                          ("*.csv", "*.png", "*.provenance.json"))
        if args.run is not None:
            counts[args.run_name] = copy_tree(args.run, root / args.run_name, manifest, root,
                                              ("*.csv", "*.json", "*.npz", "*.log"))
        if args.design:
            counts["design"] = copy_tree(bc.HERE / "design", root / "design", manifest, root)
            for name in ("DESIGN.md", "README.md", "config.toml"):
                shutil.copyfile(bc.HERE / name, root / "design" / name)
                manifest[f"design/{name}"] = {
                    "size": (bc.HERE / name).stat().st_size,
                    "sha256": bc.sha256(bc.HERE / name),
                }
        rec.param("files", counts)
        bc.write_json(manifest_path, manifest)
        rec.output("manifest", manifest_path)
    shutil.copyfile(args.log / f"bc_publish__{tag}.provenance.json",
                    root / f"bc_publish__{tag}.provenance.json")
    print(root, counts, len(manifest))


if __name__ == "__main__":
    main()
