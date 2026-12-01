"""Write the registered job and task lists and stamp them with a time and hashes.

The lists under ``design/`` are the machine-readable design: every Infomap job
and every detection task that will be run on the test recordings, with their
settings. ``design_registration.json`` records the UTC time and the SHA-256 of
the lists, the configuration and the analysis scripts.

This is version 2 of the design. Version 1 (registered 2026-11-14T00:29:20Z,
never run on a test recording) is kept unchanged in ``design/v1/`` with the
scripts it hashed. Version 2 was written after the supervisor's review of
version 1 and before any test or holdout recording was scored or clustered.
The script refuses to run unless version 1 is archived, and refuses to
overwrite a version-2 registration; a later change goes into README.md.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import bc_common as bc
import bc_states as bs
from s05_detection import folds_of

TAU = 17  # frames; 0.102 s at 166 fps (the paper: 10 frames at 100 fps)
TAU_SWEEP = [3, 5, 8, 12, 15, 17, 20, 23, 25, 33, 42, 50, 66, 83, 125, 166]
TRIALS_PRIMARY, TRIALS_SWEEP, TRIALS_STATE6 = 500, 20, 50
SEED = 20261114


def infomap_jobs(cfg: dict, partition_sets: list[list[str]]) -> list[dict]:
    full = bs.names_with_role(cfg, "train", "test", "unsupervised_only")
    trials = sorted({bs.trial_name(n) for n in full})
    jobs = []

    def add(job_id, **kw):
        jobs.append({"id": job_id, "seed": SEED, **kw})

    for pt in ("FM", "MM"):
        # Q1: the paper's setting as is, the tau sweep, nulls and sensitivities.
        add(f"q1_{pt}_tau{TAU:03d}_t500", recordings=full, pair_type=pt, tau=TAU,
            trials=TRIALS_PRIMARY, timescales=True)
        for tau in TAU_SWEEP:
            add(f"q1_{pt}_tau{tau:03d}_t20", recordings=full, pair_type=pt, tau=tau,
                trials=TRIALS_SWEEP)
        for s in (1, 2, 3):
            add(f"q1_{pt}_tau{TAU:03d}_permute_s{s}", recordings=full, pair_type=pt, tau=TAU,
                trials=TRIALS_SWEEP, null="permute", seed=SEED + s, timescales=True)
        for tau in (8, TAU, 33, 66):
            for s in (1, 2, 3):
                add(f"q1_{pt}_tau{tau:03d}_shift_s{s}", recordings=full, pair_type=pt, tau=tau,
                    trials=TRIALS_SWEEP, null="partner_shift", seed=SEED + s, timescales=True)
        for tau in (8, 33, 66):
            add(f"q1_{pt}_tau{tau:03d}_ts", recordings=full, pair_type=pt, tau=tau,
                trials=TRIALS_SWEEP, timescales=True, seed=SEED + 9)
        add(f"q1_{pt}_tau{TAU:03d}_raw", recordings=full, pair_type=pt, tau=TAU,
            trials=TRIALS_SWEEP, version="raw")
        add(f"q1_{pt}_tau{TAU:03d}_reviewer", recordings=full, pair_type=pt, tau=TAU,
            trials=TRIALS_SWEEP, start="reviewer")
        # Pose versions on identical frames (added in version 2).
        for version in ("sg", "raw"):
            add(f"q1_{pt}_tau{TAU:03d}_{version}_common", recordings=full, pair_type=pt, tau=TAU,
                trials=TRIALS_SWEEP, version=version, frames="common")
        for trial in trials:
            names = [n for n in full if bs.trial_name(n) == trial]
            add(f"q1_{pt}_tau{TAU:03d}_trial{trial}", recordings=names, pair_type=pt, tau=TAU,
                trials=TRIALS_SWEEP)
        # Q3: data amount x distance range x grid.
        conditions = [
            (n, n, 200.0, lim) for n in (20, 12, 8, 6) for lim in (None, 100.0, 50.0)
        ] + [(n, n, 50.0, None) for n in (20, 12, 8)]
        for n_theta, n_d, d_max, lim in conditions:
            grid = {"n_theta": n_theta, "n_d": n_d, "d_max_mm": d_max}
            tag = f"g{n_theta}x{n_d}_dmax{int(d_max)}_lim{int(lim) if lim else 'none'}"
            add(f"q3_{pt}_{tag}_f1000_s0", recordings=full, pair_type=pt, tau=TAU, grid=grid,
                d_limit_mm=lim, trials=TRIALS_SWEEP)
            add(f"q3_{pt}_{tag}_f1000_shift", recordings=full, pair_type=pt, tau=TAU, grid=grid,
                d_limit_mm=lim, trials=TRIALS_SWEEP, null="partner_shift", seed=SEED + 1)
            for frac in (0.5, 0.25, 0.125):
                for s in (1, 2, 3):
                    add(f"q3_{pt}_{tag}_f{round(frac * 1000):04d}_s{s}", recordings=full,
                        pair_type=pt, tau=TAU, grid=grid, d_limit_mm=lim, trials=TRIALS_SWEEP,
                        fraction=frac, seed=SEED + s)
        # Partitions used by the cluster lookups: one per set of recordings a model is
        # fitted on (the training set of a task and each of its trial-level folds).
        for names in partition_sets:
            key = bs.partition_key(names)
            add(f"state3_{pt}_{key}", recordings=names, pair_type=pt, tau=TAU,
                trials=TRIALS_PRIMARY)
            add(f"state6_{pt}_{key}", recordings=names, pair_type=pt, tau=TAU,
                trials=TRIALS_STATE6, space="state6")
    return jobs


QC_MODELS = ["dist", "state3", "clust3", "state6", "clust6", "mlp:six"]
#: The four arms of H5 (base, +third, +order, +both) and the arm with joint features.
H5_ARMS = ["mlp:six", "mlp:six+third", "mlp:six+order", "mlp:six+third+order"]
ATTACK_MODELS = [
    "dist", "state3", "clust3", "state6", "clust6", *H5_ARMS,
    "mlp:six+third+order+order_third",
]
POSE_MODELS = ["dist", "state3", "state6", "mlp:six"]
LIGHT = {
    "qc": ["dist", "state6", "mlp:six"],
    "attack": ["dist", "state6", "mlp:six", "mlp:six+third+order+order_third"],
}


def detection_tasks(cfg: dict) -> tuple[list[dict], list[dict]]:
    rec = cfg["recordings"]
    by_trial: dict[str, list[str]] = {}
    for n in rec:
        by_trial.setdefault(bs.trial_name(n), []).append(n)
    k1, p1, e1 = by_trial["K_1"], by_trial["P_1"], by_trial["E_1"]
    train_j = bs.names_with_role(cfg, "train")
    test_j = bs.names_with_role(cfg, "test")
    tasks = []
    for g, models in (("qc", QC_MODELS), ("attack", ATTACK_MODELS)):
        # Main analyses: split J (shared with the earlier analysis) and leave one trial
        # out. All models; every setting is chosen across training trials.
        tasks.append({"id": f"J_{g}", "group": g, "train": train_j, "test": test_j,
                      "models": models})
        for held, others in (("K_1", p1 + e1), ("P_1", k1 + e1), ("E_1", k1 + p1)):
            tasks.append({"id": f"LOTO_{held}_{g}", "group": g, "train": others,
                          "test": by_trial[held], "models": models})
    for g in ("qc", "attack"):
        light = LIGHT[g]
        # One trio only: same fish / other fish, same / other vocabulary (descriptive).
        tasks.append({"id": f"Konly_{g}", "group": g, "train": k1[:2],
                      "test": [k1[2], *e1, p1[2]], "models": light})
        tasks.append({"id": f"Ponly_{g}", "group": g, "train": p1[:2],
                      "test": [p1[2], k1[2], *e1], "models": light})
        # Training amount: one recording.
        for name, test in ((k1[0], k1[2]), (k1[1], k1[2]), (p1[0], p1[2]), (p1[1], p1[2])):
            tasks.append({"id": f"One_{bs.short(name)}_{g}", "group": g, "train": [name],
                          "test": [test], "models": light})
        # Narrow definitions exist only in the v2 vocabulary.
        tasks.append({"id": f"Ponly_{g}_narrow", "group": g, "narrow": True, "train": p1[:2],
                      "test": [p1[2]], "models": light})
        # Reviewer analysis start instead of 300 s (comparability with the earlier analysis).
        tasks.append({"id": f"J_{g}_reviewer", "group": g, "start": "reviewer", "train": train_j,
                      "test": test_j, "models": light})
        # Pose versions on identical frames (added in version 2).
        for pose in ("sg", "raw"):
            tasks.append({"id": f"J_{g}_{pose}_common", "group": g, "pose": pose,
                          "frames": "common", "train": train_j, "test": test_j,
                          "models": POSE_MODELS})
    holdout = bs.names_with_role(cfg, "holdout")
    held_tasks = []
    for g in ("qc", "attack"):
        for tid, train in (("J", train_j), ("Konly", k1[:2]), ("Ponly", p1[:2])):
            held_tasks.append({"id": f"HOLD_{tid}_{g}", "group": g, "train": train,
                               "test": holdout, "models": LIGHT[g]})
    return tasks, held_tasks


def partition_sets_of(tasks: list[dict]) -> list[list[str]]:
    """Every set of recordings a cluster lookup is fitted on, over all tasks."""
    sets: dict[str, list[str]] = {}
    for t in tasks:
        if not any(m.startswith("clust") for m in t["models"]):
            continue
        fitted = [t["train"]] + [rest for _, rest in folds_of(t["train"])[1]]
        for names in fitted:
            sets.setdefault(bs.partition_key(names), sorted(names))
    return [sets[k] for k in sorted(sets)]


def main():
    cfg = bc.load_config()
    design = bc.HERE / "design"
    stamp = design / "design_registration.json"
    v1_stamp = design / "v1" / "design_registration.json"
    if not v1_stamp.is_file():
        raise SystemExit("Version 1 is not archived under design/v1; refusing to register.")
    v1 = json.loads(v1_stamp.read_text())
    if stamp.is_file() and json.loads(stamp.read_text()) != v1:
        raise SystemExit(f"{stamp} is already version 2; a later change goes into README.md.")
    for name, digest in v1["sha256"].items():
        if bc.sha256(design / "v1" / name) != digest:
            raise SystemExit(f"design/v1/{name} differs from the version-1 registration.")
    tasks, held = detection_tasks(cfg)
    jobs = infomap_jobs(cfg, partition_sets_of(tasks))
    files = {
        "infomap_jobs.json": jobs,
        "detection_tasks.json": tasks,
        "detection_tasks_holdout.json": held,
    }
    for name, value in files.items():
        (design / name).write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    hashed = [design / n for n in files] + [bc.HERE / "config.toml", bc.HERE / "DESIGN.md"]
    hashed += sorted(bc.HERE.glob("*.py"))
    bc.write_json(
        stamp,
        {
            "version": 2,
            "registered_at_utc": datetime.now(UTC).isoformat(),
            "supersedes": {
                "path": "design/v1/design_registration.json",
                "registered_at_utc": v1["registered_at_utc"],
                "sha256": bc.sha256(v1_stamp),
                "run_on_test_recordings": False,
            },
            "supervisor_review": {
                "received_local": "2026-11-14T16:54+09:00",
                "decision": (
                    "proceed with the basic plan with the changes listed in DESIGN.md "
                    "('Changes from version 1'); no further confirmation requested"
                ),
            },
            "n_infomap_jobs": len(jobs),
            "n_detection_tasks": len(tasks),
            "n_holdout_tasks": len(held),
            "sha256": {p.name: bc.sha256(p) for p in hashed},
            "note": "Written before any test or holdout recording was scored or clustered.",
        },
    )
    print(json.loads(stamp.read_text())["registered_at_utc"], len(jobs), len(tasks), len(held))


if __name__ == "__main__":
    main()
