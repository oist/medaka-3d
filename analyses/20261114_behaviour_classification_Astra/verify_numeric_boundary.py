"""Verify that comparator access did not change frozen independent numeric exports."""

import json
from pathlib import Path

from runtime import HERE, OUT, json_write, now, provenance, sha


def main():
    checkpoint = OUT / "results/independent_checkpoint.json"
    opening = OUT / "comparison/comparison_opening.json"
    if not checkpoint.exists() or not opening.exists():
        raise RuntimeError("This audit belongs after the recorded numerical comparison opening")
    frozen = json.loads(checkpoint.read_text())
    selected = []
    for item in frozen["files"]:
        relative = Path(item["relative"])
        normalized = relative.as_posix()
        if normalized == "_outputs/results/claims.csv" or any(
            normalized.startswith(prefix)
            for prefix in (
                "_outputs/results/tables/",
                "_outputs/results/figures/",
                "_outputs/results/evaluations/",
                "_outputs/models/graphs/",
            )
        ):
            source = HERE / relative
            actual = sha(source) if source.exists() else None
            selected.append(
                {
                    "relative": normalized,
                    "frozen_sha256": item["sha256"],
                    "current_sha256": actual,
                    "unchanged": actual == item["sha256"],
                }
            )
    result = {
        "checked_at_utc": now(),
        "checkpoint_sha256": sha(checkpoint),
        "comparison_opening_sha256": sha(opening),
        "all_unchanged": bool(selected) and all(row["unchanged"] for row in selected),
        "files": selected,
        "scope": "Frozen independent numerical exports and their original provenance; "
        "new comparison documents and final notebook are separate artifacts",
    }
    destination = OUT / "checks/post_comparison_numeric_boundary.json"
    with provenance("astra_post_comparison_numeric_boundary", OUT / "checks") as record:
        record.input("independent_checkpoint", checkpoint, sha256=sha(checkpoint))
        record.input("comparison_opening", opening, sha256=sha(opening))
        json_write(destination, result)
        record.output("numeric_boundary", destination, sha256=sha(destination))
    print("Checked", len(selected), "frozen artifacts; unchanged =", result["all_unchanged"])
    if not result["all_unchanged"]:
        raise RuntimeError("A frozen independent artifact changed after comparator access")


if __name__ == "__main__":
    main()
