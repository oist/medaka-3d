"""Open only the requested comparator report after the immutable independent freeze."""

import json
import subprocess

from runtime import HERE, OUT, json_write, now, provenance, sha

from medaka3d import load_paths


def main():
    checkpoint = OUT / "results/independent_checkpoint.json"
    if not checkpoint.exists():
        raise RuntimeError("Save the complete independent result before comparator access")
    boundary = json.loads(checkpoint.read_text())
    if boundary["specified_jingyi_outputs_opened"]:
        raise RuntimeError("The source boundary does not establish an independent freeze")
    folder = OUT / "comparison"
    folder.mkdir(exist_ok=True)
    opening = folder / "comparison_opening.json"
    if not opening.exists():
        json_write(
            opening,
            {
                "opened_at_utc": now(),
                "independent_checkpoint_sha256": sha(checkpoint),
                "independent_frozen_at_utc": boundary["frozen_at_utc"],
                "scope": "Requested numerical report and result tables only; "
                "no feature intermediates or analysis code",
            },
        )
    repo = HERE.parents[1].parent / "medaka-mating-pipeline"
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "origin/batch-bottomup-pipeline"], text=True
    ).strip()
    report_path = "archive/notebooks/experiment_workflows/20261108_KP_pair_state_report_v3b.md"
    content = subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{report_path}"])
    destination = folder / "20261108_KP_pair_state_report_v3b.md"
    with provenance("astra_open_comparator_report", folder) as record:
        record.input("independent_checkpoint", checkpoint, sha256=sha(checkpoint))
        record.param("source_repository", str(repo))
        record.param("source_revision", revision)
        record.param("source_path", report_path)
        if destination.exists() and destination.read_bytes() != content:
            raise RuntimeError("Preserving the previously opened comparator version")
        destination.write_bytes(content)
        record.output("requested_report", destination, sha256=sha(destination))
    bucket = load_paths().work_dir.parent
    roots = [
        bucket / "runs/behavior_features/outputs" / name / "data"
        for name in ("20261109_pca_origin_qc_abc_v6", "20261110_trio_focalB_v8")
    ]
    listing = []
    for root in roots:
        for source in sorted(root.rglob("*")):
            if source.is_file():
                info = source.stat()
                listing.append(
                    {
                        "path": str(source),
                        "bytes": info.st_size,
                        "mtime_ns": info.st_mtime_ns,
                        "contents_read": False,
                    }
                )
    json_write(
        folder / "source_inventory.json",
        {
            "listed_at_utc": now(),
            "report_revision": revision,
            "report_path": report_path,
            "report_sha256": sha(destination),
            "files": listing,
        },
    )
    print("Pinned report revision:", revision, flush=True)
    print("Report:", destination, flush=True)
    print(
        "Listed",
        len(listing),
        "result files; select numerical summaries by path before reading",
        flush=True,
    )


if __name__ == "__main__":
    main()
