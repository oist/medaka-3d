"""Amendment 1 to design version 2: leave out frames of behaviours outside the groups.

What changed. The request fixes this evaluation rule: behaviours outside the
three groups (follow, chase, approach, ...) are *excluded from the evaluation*.
Design versions 1 and 2 implemented them as background, i.e. as negatives.
The amendment makes the frames of a pair that lie inside a bout of such a
behaviour between the two fish (either direction) neither positive nor
negative: they are not fitted on, not scored, and an above-threshold run
inside them is not a false-detection interval. A bout of the evaluated group
keeps all its frames.

When and why. Found on 2026-11-14 after the registered runs had finished and
their results had been saved, while reading the request again to explain a
difference from the earlier analysis (whose report states that these frames
are "unknown, not evaluated"). The change is the rule as the request states
it; nothing else in the design is changed, and no setting is re-tuned by hand.
It was made after the test results of the registered design had been seen,
which the README states wherever the amended numbers are used.

What is kept. The registered results (design version 2 as run) stay in the
run directory and are published under ``pre_amendment_1/``. This script writes
the amended task lists (the registered lists with ``"other": "excluded"``) and
a time stamp with hashes; it refuses to overwrite them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import bc_common as bc


def main():
    design = bc.HERE / "design"
    out = design / "amendment_1"
    stamp = out / "amendment_registration.json"
    if stamp.is_file():
        raise SystemExit(f"{stamp} exists.")
    out.mkdir(exist_ok=True)
    registration = json.loads((design / "design_registration.json").read_text())
    hashed = []
    for name in ("detection_tasks.json", "detection_tasks_holdout.json"):
        tasks = json.loads((design / name).read_text())
        for t in tasks:
            t["other"] = "excluded"
        (out / name).write_text(json.dumps(tasks, indent=1) + "\n", encoding="utf-8")
        hashed.append(out / name)
    scripts = ["bc_detect.py", "s05_detection.py", "s06_identity_free.py",
               "s07_cluster_behaviour.py", "s12_amendment_1.py"]
    changed = [n for n in scripts if n in registration["sha256"]
               and bc.sha256(bc.HERE / n) != registration["sha256"][n]]
    bc.write_json(
        stamp,
        {
            "amendment": 1,
            "of_design_version": registration["version"],
            "design_registered_at_utc": registration["registered_at_utc"],
            "amended_at_utc": datetime.now(UTC).isoformat(),
            "made_after_seeing_test_results_of_the_registered_design": True,
            "rule": "frames of a pair inside a bout of a behaviour outside the three groups "
                    "are excluded from fitting and evaluation; bouts of the evaluated group "
                    "keep their frames",
            "reason": "the request's evaluation rule excludes follow, chase, approach etc. "
                      "from the evaluation; versions 1 and 2 treated them as background",
            "scripts_changed_since_registration": changed,
            "sha256": {p.name: bc.sha256(p) for p in hashed}
            | {n: bc.sha256(bc.HERE / n) for n in scripts},
        },
    )
    print(json.loads(stamp.read_text())["amended_at_utc"], changed)


if __name__ == "__main__":
    main()
