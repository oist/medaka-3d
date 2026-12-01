"""Back up an immutable Astra-only result snapshot in configured shared storage."""

import argparse
import shutil
from datetime import UTC, datetime

from runtime import HERE, OUT, json_write, provenance, sha

from medaka3d import load_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="interim")
    args = parser.parse_args()
    if not args.label.replace("_", "").isalnum():
        raise ValueError("Snapshot label must contain only letters, digits and underscores")
    root = load_paths().work_dir / "analyses/behaviour_classification/Astra"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    destination = root / "snapshots" / f"{args.label}_{stamp}"
    if destination.exists() or not destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("Snapshot must be a new directory inside the authorized Astra root")
    sources = [
        p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py", ".md", ".toml", ".json")
    ]
    for subdirectory in ("results/tables", "results/figures", "registration/v1"):
        sources += [p for p in (OUT / subdirectory).rglob("*") if p.is_file()]
    sources += [p for p in (OUT / "results").glob("*.csv")]
    receipt = {"destination": str(destination), "label": args.label, "files": []}
    with provenance("astra_result_snapshot", destination) as record:
        record.param("label", args.label)
        for source in sources:
            relative = source.relative_to(HERE)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            checksum = sha(source)
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
            if sha(target) != checksum:
                raise RuntimeError("Shared-copy checksum mismatch: " + str(relative))
            record.input(str(relative), source, sha256=checksum)
            record.output(str(relative), target, sha256=checksum)
            receipt["files"].append({"relative": str(relative), "sha256": checksum})
    json_write(OUT / "checks" / f"shared_snapshot_{stamp}.json", receipt)
    print("Saved", len(sources), "files to", destination, flush=True)


if __name__ == "__main__":
    main()
