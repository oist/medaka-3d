"""Record validation and implementation hashes before first behavioral test access."""

import json
import os
import subprocess
import sys
import uuid

from runtime import HERE, OUT, json_write, now, sha


def main():
    destination = OUT / "registration/v1/test_opening.json"
    if destination.exists():
        raise FileExistsError("Test opening is immutable")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    folder = OUT / "checks"
    checks = {}
    temporary = folder / ("pytest_frozen_" + uuid.uuid4().hex[:8])
    assert temporary.resolve().is_relative_to(HERE.resolve()) and not temporary.exists()
    commands = {
        "ruff_frozen": [sys.executable, "-B", "-m", "ruff", "check", "--no-cache", str(HERE)],
        "pytest_frozen": [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            str(HERE / "test_science.py"),
            "tests/test_cohort.py",
            "tests/test_review_identity.py",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(temporary),
            "-rs",
        ],
    }
    for name, command in commands.items():
        result = subprocess.run(command, text=True, capture_output=True, env=env, check=False)
        path = folder / f"{name}.txt"
        path.write_text(result.stdout + result.stderr, encoding="utf-8")
        assert result.returncode == 0, path
        checks[name] = {"exit_code": result.returncode, "sha256": sha(path)}
    manifest = json.loads((OUT / "preflight/input_manifest.json").read_text())
    for entry in manifest.values():
        assert sha(HERE / entry["local"]) == entry["sha256"]
    json_write(
        destination,
        {
            "opened_at_utc": now(),
            "checks": checks,
            "staged_inputs_rehashed": len(manifest),
            "source_sha256": {p.name: sha(p) for p in HERE.glob("*.py")},
            "config_sha256": sha(HERE / "config.toml"),
            "training_results_sha256": {
                str(p.relative_to(OUT)): sha(p) for p in (OUT / "results").rglob("*.csv")
            },
            "clarifications_before_test": [
                "Categorical comparisons share the intersection of native six-state support and "
                "the paper's 0-200 mm state range. This loses far-apart negative exposure; "
                "coverage "
                "is reported, and this support is held fixed for the four factorial arms too.",
                "The retrospective factorial diagnostic is additional to the four primary arms.",
                "Thirty-second block sampling uses exact transition budgets for matched-close "
                "controls, truncating the final block without bridging gaps.",
                "Full 500-trial graph sweeps remain running with the registered settings; "
                "their completion does not change this frozen test design.",
                "Initial code defects corrected before test: pathlib metadata suffix and "
                "float32 threshold comparison precision. Training outputs were not selected "
                "for agreement with any collaborator number.",
            ],
        },
    )
    print("Frozen test phase opened", flush=True)


if __name__ == "__main__":
    main()
