"""Preserve the two comparator parameter files after the numerical freeze."""

import json
import shutil
from pathlib import Path

from runtime import OUT, json_write, now, provenance, sha


def main():
    folder = OUT / "comparison"
    if not (folder / "comparison_opening.json").exists():
        raise RuntimeError("The independent-result boundary must precede comparison")
    manifest = json.loads((folder / "selected_summary_manifest.json").read_text())
    roots = sorted({Path(item["source"]).parent.parent for item in manifest["files"]})
    receipt = {"staged_at_utc": now(), "files": []}
    with provenance("astra_comparison_metadata", folder) as record:
        for root in roots:
            source = root / "params.json"
            target = folder / "summaries" / root.name / "params.json"
            checksum = sha(source)
            if target.exists():
                if sha(target) != checksum:
                    raise RuntimeError("Preserve the previously cached parameter version")
            else:
                with source.open("rb") as reader, target.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
            if sha(target) != checksum or sha(source) != checksum:
                raise RuntimeError("Comparator parameters changed while staging")
            receipt["files"].append(
                {"source": str(source), "cache": str(target), "sha256": checksum}
            )
            record.input(root.name, source, sha256=checksum)
            record.output(root.name, target, sha256=checksum)
            print(root.name, target.read_text(encoding="utf-8"), flush=True)
    json_write(folder / "parameter_manifest.json", receipt)


if __name__ == "__main__":
    main()
