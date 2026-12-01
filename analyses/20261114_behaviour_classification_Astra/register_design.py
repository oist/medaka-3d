"""Freeze the user-approved design before opening any behavioral test result."""

import shutil

from runtime import HERE, OUT, json_write, now, sha


def main():
    destination = OUT / "registration/v1"
    destination.mkdir(parents=True, exist_ok=False)
    sources = [
        HERE / "README.md",
        HERE / "config.toml",
        OUT / "preflight/input_inventory.csv",
        OUT / "preflight/input_manifest.json",
        OUT / "dependency_receipt.json",
    ]
    hashes = {}
    for source in sources:
        if not source.exists():
            raise FileNotFoundError(source)
        shutil.copyfile(source, destination / source.name)
        hashes[source.name] = sha(source)
    json_write(
        destination / "registration.json",
        {
            "registered_at_utc": now(),
            "approval": "User: continue, after the design/dependency request",
            "run_label": "Astra",
            "hashes": hashes,
            "test_results_opened": False,
            "clarifications_before_test": [
                "Training annotations include male-female attacks and male-male courtship. "
                "Retain all "
                "bouts and evaluate all three targets by pair type; primary Q4 is female-male "
                "courtship and primary Q5 is male-male attack.",
                "Read annotation endpoint Image index as a cross-check only; registered Time*166 "
                "remains the mapping. BORIS observation duration equals last minus first event, "
                "not reviewed coverage; use media duration for temporal bounds and label unlabeled "
                "time provisional negative. Report Image-index discrepancies without remapping.",
                "Use equal total weight for two male-male orderings; never impose winner labels.",
                "Base velocity is symmetric; temporal analyses are offline, not causal detectors.",
                "The project environment changed since inventory (igraph appeared); all added "
                "analysis packages are nevertheless isolated and pinned in Astra. No project "
                "environment change was performed by this session.",
            ],
            "installation_incident": "uv cache rename failed twice; verified PyPI wheels were "
            "extracted directly under the same approved Astra dependency destination.",
        },
    )
    print("Registered", destination, flush=True)


if __name__ == "__main__":
    main()
