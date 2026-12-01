"""Save a new, immutable preflight proposal under the authorized Astra output."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime

from preflight import HERE, digest

from medaka3d import load_paths
from medaka3d.provenance import provenance


def main() -> None:
    status = json.loads((HERE / "STATUS.json").read_text())
    assert status["status"] == "awaiting_user_design_approval"
    assert not status["test_results_computed"]
    paths = load_paths()
    root = paths.work_dir / "analyses" / "behaviour_classification" / "Astra"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    destination = root / "preflight" / f"proposal_v1_{stamp}"
    assert destination.resolve().is_relative_to(root.resolve())
    assert not destination.exists()
    sources = [
        HERE / name
        for name in (
            "README.md",
            "config.toml",
            "analysis.ipynb",
            "STATUS.json",
            "preflight.py",
            "check_training_inputs.py",
            "prepare_handoff.py",
            "publish_preflight.py",
        )
    ]
    for directory in ("preflight", "training_input_checks", "checks"):
        sources.extend(p for p in (HERE / "_outputs" / directory).iterdir() if p.is_file())
    receipt = {"destination": str(destination), "files": []}
    with provenance("astra_preflight_shared_copy", destination) as prov:
        prov.param("design_status", "proposal_pending_user_approval")
        for source in sources:
            relative = source.relative_to(HERE)
            target = destination / relative
            assert target.resolve().is_relative_to(destination.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            checksum = digest(source)
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
            assert digest(target) == checksum
            prov.input(str(relative), source, sha256=checksum)
            prov.output(str(relative), target, sha256=checksum)
            receipt["files"].append({"relative": str(relative), "sha256": checksum})
    receipt_path = HERE / "_outputs" / "shared_preflight_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Saved", len(sources), "preflight files to", destination)


if __name__ == "__main__":
    main()
