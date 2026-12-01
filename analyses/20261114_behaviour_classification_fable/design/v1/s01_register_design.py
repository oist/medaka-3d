"""Write the registered job and task lists and stamp them with a time and hashes.

The lists under ``design/`` are the machine-readable design: every Infomap job
and every detection task that will be run on the test recordings, with their
settings. ``design_registration.json`` records the UTC time and the SHA-256 of
the lists, the configuration and the analysis scripts. It refuses to overwrite
an existing registration; a change after registration goes into a new file
(``design/amendment_*.json``) and into README.md.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import bc_common as bc
import bc_states as bs

TAU = 17  # frames; 0.102 s at 166 fps (the paper: 10 frames at 100 fps)
TAU_SWEEP = [3, 5, 8, 12, 15, 17, 20, 23, 25, 33, 42, 50, 66, 83, 125, 166]
TRIALS_PRIMARY, TRIALS_SWEEP, TRIALS_STATE6 = 500, 20, 50
SEED = 20261114


def infomap_jobs(cfg: dict) -> list[dict]:
    full = bs.names_with_role(cfg, "train", "test", "unsupervised_only")
    train = bs.names_with_role(cfg, "train")
    trials = sorted({"_".join(map(str, bc.trial_of(n))) for n in full})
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
        for trial in trials:
            names = [n for n in full if "_".join(map(str, bc.trial_of(n))) == trial]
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
        # Partitions used by the cluster lookups (training recordings of split J only).
        add(f"state3_{pt}_J", recordings=train, pair_type=pt, tau=TAU, trials=TRIALS_PRIMARY)
        add(f"state6_{pt}_J", recordings=train, pair_type=pt, tau=TAU, trials=TRIALS_STATE6,
            space="state6")
    return jobs


QC_MODELS = ["dist", "state3", "clust3", "state6", "clust6", "mlp:six"]
ATTACK_MODELS = [
    *QC_MODELS, "mlp:six+third", "mlp:six+order", "mlp:six+third+order",
    "mlp:six+third+order+order_third",
]
LIGHT = {
    "qc": ["dist", "state6", "mlp:six"],
    "attack": ["dist", "state6", "mlp:six", "mlp:six+third+order+order_third"],
}


def detection_tasks(cfg: dict) -> tuple[list[dict], list[dict]]:
    rec = cfg["recordings"]
    by_trial: dict[str, list[str]] = {}
    for n in rec:
        by_trial.setdefault("_".join(map(str, bc.trial_of(n))), []).append(n)
    k1, p1, e1 = by_trial["K_1"], by_trial["P_1"], by_trial["E_1"]
    train_j = bs.names_with_role(cfg, "train")
    test_j = bs.names_with_role(cfg, "test")
    tasks = []
    for g, models in (("qc", QC_MODELS), ("attack", ATTACK_MODELS)):
        tasks.append({"id": f"J_{g}", "group": g, "train": train_j, "test": test_j,
                      "models": models, "train_key": "J"})
    for g in ("qc", "attack"):
        light = LIGHT[g]
        # Leave one trial out.
        for held, others in (("K_1", p1 + e1), ("P_1", k1 + e1), ("E_1", k1 + p1)):
            tasks.append({"id": f"LOTO_{held}_{g}", "group": g, "train": others,
                          "test": by_trial[held], "models": light})
        # One trio only: same fish / other fish, same / other vocabulary.
        tasks.append({"id": f"Konly_{g}", "group": g, "train": k1[:2],
                      "test": [k1[2], *e1, p1[2]], "models": light})
        tasks.append({"id": f"Ponly_{g}", "group": g, "train": p1[:2],
                      "test": [p1[2], k1[2], *e1], "models": light})
        # Training amount: one recording.
        for name, test in ((k1[0], k1[2]), (k1[1], k1[2]), (p1[0], p1[2]), (p1[1], p1[2])):
            tasks.append({"id": f"One_{name[9:14]}_{g}", "group": g, "train": [name],
                          "test": [test], "models": light})
        # Narrow definitions exist only in the v2 vocabulary.
        tasks.append({"id": f"Ponly_{g}_narrow", "group": g, "narrow": True, "train": p1[:2],
                      "test": [p1[2]], "models": light})
        # Reviewer analysis start instead of 300 s (comparability with the earlier analysis).
        tasks.append({"id": f"J_{g}_reviewer", "group": g, "start": "reviewer", "train": train_j,
                      "test": test_j, "models": light})
    holdout = bs.names_with_role(cfg, "holdout")
    held_tasks = []
    for g in ("qc", "attack"):
        for tid, train in (("J", train_j), ("Konly", k1[:2]), ("Ponly", p1[:2])):
            held_tasks.append({"id": f"HOLD_{tid}_{g}", "group": g, "train": train,
                               "test": holdout, "models": LIGHT[g]})
    return tasks, held_tasks


def main():
    cfg = bc.load_config()
    design = bc.HERE / "design"
    stamp = design / "design_registration.json"
    if stamp.is_file():
        raise SystemExit(f"{stamp} exists; a change after registration is an amendment.")
    design.mkdir(exist_ok=True)
    jobs = infomap_jobs(cfg)
    tasks, held = detection_tasks(cfg)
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
            "registered_at_utc": datetime.now(UTC).isoformat(),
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
