"""Publish verified final artifacts only inside the authorized Astra shared root."""

import json
import shutil
from pathlib import Path

from runtime import HERE, OUT, json_write, now, provenance, sha

from medaka3d import load_paths


def main():
    required = [
        OUT / "results/independent_checkpoint.json",
        OUT / "results/claims.csv",
        OUT / "results/comparison_with_jingyi.csv",
        OUT / "checks/result_validation_final.json",
        OUT / "checks/final_checks.json",
        OUT / "checks/post_comparison_numeric_boundary.json",
        HERE / "FINDINGS.md",
        HERE / "COMPARISON.md",
    ]
    for source in required:
        if not source.exists():
            raise RuntimeError("Final artifact missing: " + str(source))
    validation = json.loads((OUT / "checks/result_validation_final.json").read_text())
    if not validation["all_passed"] or not validation["require_complete"]:
        raise RuntimeError("Final publication requires complete scientific export validation")
    boundary = json.loads((OUT / "checks/post_comparison_numeric_boundary.json").read_text())
    if not boundary["all_unchanged"]:
        raise RuntimeError("Frozen independent numerical exports changed after comparison")
    notebook = json.loads((OUT / "checks/results_notebook_execution.json").read_text())
    if notebook["draft"] or notebook["status"] != "executed_top_to_bottom":
        raise RuntimeError("Final publication requires the freshly executed final notebook")
    root = load_paths().work_dir / "analyses/behaviour_classification/Astra"
    root = root.resolve()
    sources = {
        HERE / name: Path(name)
        for name in (
            "README.md",
            "FINDINGS.md",
            "COMPARISON.md",
            "RUNBOOK.md",
            "EXECUTION_NOTES.md",
            "AMENDMENTS.md",
            "config.toml",
            "analysis.ipynb",
            "STATUS.json",
        )
    }
    sources.update({p: Path("code") / p.name for p in HERE.glob("*.py")})
    sources.update({p: Path("code") / p.name for p in HERE.glob("*.ps1")})
    sources[OUT / "dependency_receipt.json"] = Path("evidence/dependency_receipt.json")
    for name in ("claims.csv", "comparison_with_jingyi.csv", "independent_checkpoint.json"):
        sources[OUT / "results" / name] = Path(name)
    for folder in ("tables", "figures"):
        for source in (OUT / "results" / folder).rglob("*"):
            if source.is_file():
                sources[source] = Path(folder) / source.relative_to(OUT / "results" / folder)
    for folder in (
        "registration/v1",
        "preflight",
        "checks",
        "comparison",
        "results/evaluations",
        "models/graphs",
    ):
        for source in (OUT / folder).rglob("*"):
            if source.is_file() and source.suffix in (
                ".json",
                ".csv",
                ".md",
                ".npz",
                ".txt",
                ".log",
                ".toml",
            ):
                sources[source] = Path("evidence") / source.relative_to(OUT)
    checkpoint = OUT / "snapshots/independent_v1"
    for source in checkpoint.rglob("*"):
        if source.is_file():
            sources[source] = Path("snapshots/independent_v1") / source.relative_to(checkpoint)
    receipt = {"published_at_utc": now(), "destination": str(root), "files": []}
    with provenance("astra_final_publication", root) as record:
        for source, relative in sources.items():
            target = (root / relative).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError("Publication destination escaped the authorized root")
            checksum = sha(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if sha(target) != checksum:
                    raise RuntimeError(
                        "Preserving a conflicting existing artifact: " + str(relative)
                    )
            else:
                with source.open("rb") as reader, target.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
            if sha(target) != checksum:
                raise RuntimeError("Published checksum mismatch: " + str(relative))
            receipt["files"].append({"path": str(relative), "sha256": checksum})
            record.input(str(relative), source, sha256=checksum)
            record.output(str(relative), target, sha256=checksum)
    json_write(OUT / "checks/final_publication_receipt.json", receipt)
    json_write(root / "publication_manifest.json", receipt)
    print("Published and verified", len(sources), "files at", root, flush=True)


if __name__ == "__main__":
    main()
