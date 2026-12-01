"""Inventory and byte-preserving input staging; never calculate test outcomes."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from medaka3d import load_paths
from medaka3d.cohort import ExperimentId
from medaka3d.provenance import provenance

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "_outputs" / "inputs"
BORIS_REV = "4f95aef4b8d4bbf4e54d9eaecebcc7e0a787b535"
BORIS_REPO = REPO.parent / "medaka-mating-pipeline"
TRAIN = {"K_1_1", "K_1_2", "P_1_1", "P_1_2"}
TEST = {"K_1_3", "P_1_3", "E_1_1", "E_1_2", "E_1_3"}
TARGETS = {"quick circle", "incomplete qc", "courtship", "attack", "attempted att", "dash", "wrap"}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(BORIS_REPO), *args])


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Do not silently export an empty inventory")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    paths = load_paths()
    bucket = paths.raw_data_dir.parent
    out = HERE / "_outputs" / "preflight"
    out.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    def stage(source: Path, relative: Path) -> Path:
        destination = CACHE / relative
        if not destination.resolve().is_relative_to(CACHE.resolve()):
            raise ValueError("Cache destination escapes Astra workspace")
        key = str(source)
        stat = source.stat()
        previous = manifest.get(key)
        if previous and destination.exists():
            if (
                previous["size_bytes"] != stat.st_size
                or previous["source_mtime_ns"] != stat.st_mtime_ns
            ):
                raise ValueError(f"Pinned source changed: {source}")
            if digest(destination) != previous["sha256"]:
                raise ValueError(f"Pinned local bytes changed: {destination}")
            return destination
        if destination.exists():
            raise FileExistsError(f"Unreceipted destination exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        hasher = hashlib.sha256()
        with source.open("rb") as src, destination.open("xb") as dst:
            while chunk := src.read(4 * 1024 * 1024):
                hasher.update(chunk)
                dst.write(chunk)
        after = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed during copy: {source}")
        checksum = hasher.hexdigest()
        if digest(destination) != checksum:
            raise ValueError(f"Copy verification failed: {destination}")
        manifest[key] = {
            "source": key,
            "local": str(destination.relative_to(HERE)),
            "size_bytes": stat.st_size,
            "sha256": checksum,
            "source_mtime_ns": stat.st_mtime_ns,
            "staged_at_utc": datetime.now(UTC).isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        return destination

    # Read committed annotation blobs only, never collaborator analysis code/output.
    boris_files = (
        git("ls-tree", "-r", "--name-only", BORIS_REV, "archive/boris").decode().splitlines()
    )
    boris_files = [f for f in boris_files if Path(f).stem.endswith("_FCMC") and f.endswith(".csv")]
    by_key = {}
    for filename in boris_files:
        exp = ExperimentId.parse(Path(filename).stem)
        key = (exp.group, exp.trial, exp.day)
        if key in by_key:
            raise ValueError(f"Duplicate BORIS recording key: {key}")
        by_key[key] = filename

    rows, comparisons = [], []
    with provenance("astra_input_inventory", out) as prov:
        prov.param(
            "scope", "Input existence, schema, checksum and staging only; no test performance"
        )
        prov.param("boris_revision", BORIS_REV)
        prov.input("preflight_source", Path(__file__), sha256=digest(Path(__file__)))
        for folder in sorted((paths.work_dir / "c34_microflip").glob("*__chain-c28-c33-c30v4-c34")):
            name = folder.name.split("__")[0]
            exp = ExperimentId.parse(name)
            short = f"{exp.group}_{exp.trial}_{exp.day}"
            chain = folder / f"C34-label__{name}__lam0.767.npz"
            row = {
                "recording": name,
                "short_id": short,
                "trio": exp.trio_key,
                "trial": f"{exp.group}_{exp.trial}",
                "day": exp.day,
                "chain_exists": chain.exists(),
                "chain_source": str(chain),
                "split": "train"
                if short in TRAIN
                else "test"
                if short in TEST
                else "inventory_only",
            }
            if chain.exists():
                stage(chain, Path("chain") / chain.name)
                row["chain_sha256"] = manifest[str(chain)]["sha256"]
                p = folder / "c34.provenance.json"
                if p.exists():
                    local = stage(p, Path(name) / "c34.provenance.json")
                    row["extraction_revision"] = json.loads(local.read_text())["environment"][
                        "git_rev"
                    ]
            pkg = (
                "s16_bottomup_3node_uncapped_m3dfull"
                if exp.trial_key == ("K", 1)
                else "s14_bottomup_3node_reviewed_m3dfull"
            )
            package = bucket / "review_packages" / name / pkg
            idp = package / "id_pass"
            row.update(
                package=pkg,
                id_pass_exists=(idp / "id_pass_summary.json").exists(),
                full_id_pass=False,
            )
            if row["id_pass_exists"]:
                for filename in (
                    "id_pass_summary.json",
                    "id_segments.csv",
                    "human_events.csv",
                    "coverage.csv",
                    "session_log.csv",
                ):
                    f = idp / filename
                    if f.exists():
                        stage(f, Path(name) / "id_pass" / filename)
                summary = json.loads(
                    (CACHE / name / "id_pass" / "id_pass_summary.json").read_text()
                )
                row.update(
                    full_id_pass=summary.get("watched_pct") == 100.0,
                    review_start_frame=summary.get("analysis_start"),
                    watched_pct=summary.get("watched_pct"),
                )
                for f in [
                    package / "review_manifest.json",
                    bucket
                    / "reconstruction_3d"
                    / name
                    / pkg
                    / f"{pkg}_reconstruction_provenance.json",
                ]:
                    if f.exists():
                        stage(f, Path(name) / f.name)
            filename = by_key.get((exp.group, exp.trial, exp.day))
            row.update(
                boris_exists=filename is not None,
                boris_git_path=filename or "",
                boris_commit=BORIS_REV,
            )
            if filename:
                content = git("show", f"{BORIS_REV}:{filename}")
                local = CACHE / "boris" / Path(filename).name
                local.parent.mkdir(parents=True, exist_ok=True)
                if local.exists() and local.read_bytes() != content:
                    raise ValueError(f"Pinned BORIS differs: {local}")
                if not local.exists():
                    local.write_bytes(content)
                checksum = hashlib.sha256(content).hexdigest()
                row["boris_sha256"] = checksum
                # Presence check only. Do not export test behavior counts or times.
                annotation = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
                row["boris_has_target_labels"] = any(
                    str(a.get("Behavior", "")).strip().casefold() in TARGETS for a in annotation
                )
                row["boris_has_event_rows"] = any(
                    a.get("Behavior type") in ("START", "STOP", "POINT") for a in annotation
                )
                row["boris_observation_ids"] = "|".join(
                    sorted({a.get("Observation id", "") for a in annotation})
                )
                # Preserve alternate original bytes and compare, without selecting by timestamp.
                alternate = paths.asset_root / "groundtruth" / "boris" / Path(filename).name
                if alternate.exists():
                    cached = stage(alternate, Path("boris_asset_alternative") / alternate.name)
                    comparisons.append(
                        {
                            "recording": name,
                            "selected_git_path": filename,
                            "selected_sha256": checksum,
                            "alternate_source": str(alternate),
                            "alternate_sha256": digest(cached),
                            "byte_identical": digest(cached) == checksum,
                        }
                    )
            row["three_inputs_present"] = bool(
                row["chain_exists"] and row["full_id_pass"] and row["boris_exists"]
            )
            row["target_evaluation_candidate"] = bool(
                row["three_inputs_present"] and row.get("boris_has_target_labels")
            )
            if short in TRAIN | TEST:
                for view in ("top_cam", "side1_cam", "side2_cam"):
                    f = paths.raw_data_dir / name / view / "frametimes.npy"
                    if f.exists():
                        stage(f, Path(name) / view / f.name)
                for f in [
                    package / "review_data.npz",
                    bucket / "reconstruction_3d" / name / pkg / f"{pkg}_3d.csv",
                ]:
                    if f.exists():
                        stage(f, Path(name) / f.name)
            rows.append(row)
            write_csv(out / "input_inventory.csv", rows)
            print(
                short, row["three_inputs_present"], row["target_evaluation_candidate"], flush=True
            )
        write_csv(out / "boris_version_comparison.csv", comparisons)
        for key, item in manifest.items():
            prov.input(key, item["source"], sha256=item["sha256"])
        for row in rows:
            if row.get("boris_sha256"):
                prov.input(
                    f"boris:{row['short_id']}",
                    CACHE / "boris" / Path(row["boris_git_path"]).name,
                    sha256=row["boris_sha256"],
                )
        for f in ("input_inventory.csv", "input_manifest.json", "boris_version_comparison.csv"):
            prov.output(f, out / f, sha256=digest(out / f))
        environment = {}
        for name in (
            "numpy",
            "scipy",
            "pandas",
            "igraph",
            "scikit-learn",
            "matplotlib",
            "nbconvert",
            "pytest",
            "ruff",
        ):
            try:
                environment[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                environment[name] = "MISSING"
        (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
        prov.param("packages", environment)


if __name__ == "__main__":
    main()
