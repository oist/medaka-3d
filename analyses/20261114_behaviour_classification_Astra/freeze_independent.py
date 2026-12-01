"""Create the immutable independent-result boundary before reading comparator numbers."""

import json
import shutil

from runtime import HERE, OUT, json_write, now, provenance, sha
from validate_results import validate


def main():
    if (OUT / "comparison/comparison_opening.json").exists():
        raise RuntimeError(
            "Comparator numbers were already opened; cannot declare a new blind checkpoint"
        )
    destination = OUT / "snapshots/independent_v1"
    if destination.exists():
        raise RuntimeError("Independent checkpoint is immutable and already exists")
    validate(complete=True)
    flags = [
        f"evaluation_{suite}_test_complete.json"
        for suite in ("categorical", "clusters", "factorial", "sensitivity", "supplementary")
    ]
    flags += [
        f"overlap_{suite}_complete.json" for suite in ("categorical", "factorial", "clusters")
    ]
    flags += [
        "budget_controls_complete.json",
        "paper_detection_sensitivity_complete.json",
        "regimes_complete.json",
        "native_sampling_complete.json",
        "q3_transfer_complete.json",
    ]
    for name in flags:
        if not json.loads((OUT / "results" / name).read_text())["complete"]:
            raise RuntimeError("Required evaluation not complete: " + name)
    if not json.loads((OUT / "results/cluster_enrichment_status.json").read_text())["complete"]:
        raise RuntimeError("Cluster-enrichment summaries are incomplete")
    if not json.loads((OUT / "results/prevalence_diagnostic_status.json").read_text())["complete"]:
        raise RuntimeError("Prevalence diagnostics are incomplete")
    if not (OUT / "results/tables/independent_hypothesis_assessment.csv").exists():
        raise RuntimeError("Save the independent hypothesis assessment before comparison")
    sources = [
        p
        for p in HERE.iterdir()
        if p.is_file() and p.suffix in (".py", ".ps1", ".toml", ".md", ".json")
    ]
    for folder in (
        "registration/v1",
        "results/tables",
        "results/figures",
        "results/evaluations",
        "models/graphs",
    ):
        sources += [p for p in (OUT / folder).rglob("*") if p.is_file() and p.suffix != ".lock"]
    sources += [OUT / "results/claims.csv", OUT / "checks/result_validation_final.json"]
    receipt = {
        "frozen_at_utc": now(),
        "run_label": "Astra",
        "checkpoint": str(destination),
        "specified_jingyi_outputs_opened": False,
        "independence_limitation": "Prior broad commit diff exposed design/code; see README",
        "files": [],
    }
    with provenance("astra_independent_result_freeze", destination) as record:
        for source in sources:
            relative = source.relative_to(HERE)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            checksum = sha(source)
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
            if sha(target) != checksum:
                raise RuntimeError("Checkpoint source changed during copy: " + str(relative))
            receipt["files"].append({"relative": str(relative), "sha256": checksum})
            record.input(str(relative), source, sha256=checksum)
            record.output(str(relative), target, sha256=checksum)
    json_write(destination / "checkpoint_manifest.json", receipt)
    json_write(OUT / "results/independent_checkpoint.json", receipt)
    print("Frozen", len(sources), "independent artifacts before comparator access", flush=True)


if __name__ == "__main__":
    main()
