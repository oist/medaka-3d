"""Refresh all dependent exports after required graph and evaluation writers finish."""

import json
import subprocess
import sys
import time

from check_execution import expected_graphs
from runtime import HERE, OUT, json_write, now


def ready():
    for key in expected_graphs():
        for extension in (".json", ".npz"):
            if not (OUT / "models/graphs" / (key + extension)).exists():
                return False
    if list((OUT / "models/graphs").glob("*.lock")):
        return False
    flags = [
        f"evaluation_{s}_test_complete.json"
        for s in ("categorical", "clusters", "factorial", "sensitivity", "supplementary")
    ]
    flags += [f"overlap_{s}_complete.json" for s in ("categorical", "factorial", "clusters")]
    flags += [
        "budget_controls_complete.json",
        "paper_detection_sensitivity_complete.json",
        "regimes_complete.json",
        "native_sampling_complete.json",
    ]
    try:
        return all(json.loads((OUT / "results" / name).read_text())["complete"] for name in flags)
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def main():
    if (OUT / "comparison/comparison_opening.json").exists():
        raise RuntimeError("This collector belongs before the independent comparison boundary")
    receipt = {"started_at_utc": now(), "status": "waiting_for_complete_calculations", "stages": []}
    status = OUT / "results/final_collection_status.json"
    json_write(status, receipt)
    while not ready():
        time.sleep(15)
    # Allow already-returning graph pool summary writes to settle before collection.
    time.sleep(15)
    receipt["status"] = "collecting"
    json_write(status, receipt)
    jobs = [
        ("assemble_results.py", []),
        ("model_bout_losses.py", []),
        ("cluster_enrichment.py", []),
        ("label_performance.py", []),
        ("prevalence_sensitivity.py", []),
        ("graph_stability.py", []),
        ("interpretations.py", []),
        ("check_execution.py", []),
        ("write_claims.py", []),
        ("make_figures.py", []),
        ("validate_results.py", ["--require-complete"]),
    ]
    for script, arguments in jobs:
        log = OUT / "checks" / ("final_collection_" + script.removesuffix(".py") + ".txt")
        command = [sys.executable, "-B", str(HERE / script), *arguments]
        print("Collecting", script, flush=True)
        with log.open("w", encoding="utf-8") as output:
            completed = subprocess.run(
                command, cwd=HERE.parents[1], stdout=output, stderr=subprocess.STDOUT, check=False
            )
        receipt["stages"].append(
            {"script": script, "exit_code": completed.returncode, "log": str(log)}
        )
        if completed.returncode:
            receipt["status"] = "failed"
            json_write(status, receipt)
            print(log.read_text(encoding="utf-8"), flush=True)
            raise SystemExit(completed.returncode)
        json_write(status, receipt)
    receipt.update(status="complete", finished_at_utc=now())
    json_write(status, receipt)
    print(
        "Dependent independent exports complete; freeze and comparator access remain manual",
        flush=True,
    )


if __name__ == "__main__":
    main()
