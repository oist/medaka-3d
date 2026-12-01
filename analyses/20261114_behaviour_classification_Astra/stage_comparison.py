"""Cache explicitly selected numerical summaries after the independent freeze."""

import argparse
import json
import shutil
from pathlib import Path

from runtime import OUT, json_write, now, provenance, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", action="append", required=True)
    args = parser.parse_args()
    folder = OUT / "comparison"
    for required in (
        OUT / "results/independent_checkpoint.json",
        folder / "comparison_opening.json",
        folder / "source_inventory.json",
    ):
        if not required.exists():
            raise RuntimeError("Required comparison boundary missing: " + str(required))
    inventory = json.loads((folder / "source_inventory.json").read_text())
    listed = {str(Path(item["path"]).resolve()): item for item in inventory["files"]}
    manifest_path = folder / "selected_summary_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"created_at_utc": now(), "files": []}
    )
    existing = {item["source"]: item for item in manifest["files"]}
    with provenance("astra_stage_comparator_summaries", folder) as record:
        record.input("source_inventory", folder / "source_inventory.json")
        for requested in args.file:
            source = Path(requested).resolve()
            if str(source) not in listed:
                raise RuntimeError("Select an exact path from the saved inventory: " + str(source))
            if source.suffix.lower() not in (".csv", ".tsv", ".json", ".md", ".txt"):
                raise RuntimeError("Only explicitly selected numerical summary text is allowed")
            root = next(parent for parent in source.parents if parent.name == "data")
            relative = Path(root.parent.name) / source.relative_to(root)
            target = folder / "summaries" / relative
            checksum = sha(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if sha(target) != checksum:
                    raise RuntimeError("Preserving a conflicting cached source: " + str(relative))
            else:
                with source.open("rb") as reader, target.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
            if sha(target) != checksum or sha(source) != checksum:
                raise RuntimeError("Comparator source changed during staging: " + str(source))
            item = {
                "source": str(source),
                "cache": str(target),
                "sha256": checksum,
                "bytes": target.stat().st_size,
                "staged_at_utc": now(),
                "purpose": "Post-freeze numerical comparison only; no model input",
            }
            if str(source) not in existing:
                manifest["files"].append(item)
                existing[str(source)] = item
            elif existing[str(source)]["sha256"] != checksum:
                raise RuntimeError("Previously selected source changed")
            record.input(str(relative), source, sha256=checksum)
            record.output(str(relative), target, sha256=checksum)
            print("Staged", relative, checksum, flush=True)
    json_write(manifest_path, manifest)


if __name__ == "__main__":
    main()
