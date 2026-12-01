"""Run a list of transition-matrix + Infomap jobs in parallel.

Each job is a dict (see ``default_job``) that fully states its inputs and
settings; its outputs are ``<out>/<id>.json`` (settings, metrics, seed, trials,
igraph version) and ``<out>/<id>.npz`` (visited states, membership, occupancy).
A finished job is never recomputed or overwritten.

    .venv/Scripts/python.exe analyses/20261114_behaviour_classification_fable/s03_infomap_jobs.py \
        --jobs <jobs.json> --out <dir> --workers 16
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import bc_common as bc
import bc_states as bs
import numpy as np


def default_job() -> dict:
    return {
        "id": "",
        "recordings": [],
        "pair_type": "FM",
        "space": "paper3",  # paper3 (theta_i, theta_j, D) | state6 (six-variable state)
        "grid": {"n_theta": 20, "n_d": 20, "d_max_mm": 200.0},
        "tau": 17,
        "version": "sg",
        "start": "300s",
        "d_limit_mm": None,
        "null": "none",  # none | permute | partner_shift
        "fraction": 1.0,
        "trials": 500,
        "seed": 20261114,
        "timescales": False,
    }


def run_job(args) -> dict:
    job, out_dir = args
    out_dir = Path(out_dir)
    meta_path = out_dir / f"{job['id']}.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text())
    cfg = bc.load_config()
    spec = default_job() | job
    recs = bs.load_recordings(cfg, spec["recordings"])
    grid = bs.Grid(**spec["grid"])
    rng = np.random.default_rng(spec["seed"])
    if spec["space"] == "state6":
        import bc_detect as bd

        if spec["null"] == "partner_shift" or spec["d_limit_mm"] is not None:
            raise ValueError("state6 jobs support only the plain and permuted series")
        series, n_states = bs.state6_series(recs, spec["pair_type"], spec["start"]), bd.STATE6_N
    else:
        series = bs.state_series(
            recs,
            spec["pair_type"],
            grid,
            version=spec["version"],
            start=spec["start"],
            d_limit_mm=spec["d_limit_mm"],
            partner_shift=rng if spec["null"] == "partner_shift" else None,
        )
        n_states = grid.n_states
    if spec["null"] == "permute":
        series = bs.permute_in_time(series, rng)
    series = bs.thin(series, spec["fraction"], block=round(10.0 / recs[0].dt), rng=rng)
    counts = bs.transition_counts(series, spec["tau"], n_states)
    tau_s = spec["tau"] * float(np.mean([r.dt for r in recs]))
    res = bs.run_infomap(counts, spec["trials"], spec["seed"])
    metrics = bs.partition_metrics(res, tau_s)
    if spec["timescales"]:
        metrics["implied_timescales_s"] = bs.implied_timescales(res["counts_kept"], tau_s)
    usable = int(sum((s >= 0).sum() for s in series))
    window = int(sum(r.start_mask(spec["start"]).sum() for r in recs)) * len(
        bs.ordered_pairs(spec["pair_type"])
    )
    metrics["usable_pair_frames"] = usable
    metrics["window_pair_frames"] = window
    meta = {
        "job": spec,
        "metrics": metrics,
        "infomap": {k: res[k] for k in ("trials", "seed", "igraph", "seconds")},
    }
    occ = np.asarray(res["counts_kept"].sum(axis=1)).ravel()
    np.savez_compressed(
        out_dir / f"{job['id']}.npz", states=res["states"], membership=res["membership"],
        occupancy=occ,
    )
    bc.write_json(meta_path, meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    jobs = json.loads(args.jobs.read_text())
    ids = [j["id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate job ids")
    args.out.mkdir(parents=True, exist_ok=True)
    # Longest jobs first.
    jobs = sorted(jobs, key=lambda j: -(j.get("trials", 500) * len(j["recordings"])))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for meta in pool.imap_unordered(run_job, [(j, str(args.out)) for j in jobs]):
            m = meta["metrics"]
            print(
                f"{meta['job']['id']}: clusters {m['n_clusters']}, "
                f"95% {m['n_clusters_95pct_time']}, "
                f"largest {m['largest_cluster_time_fraction']:.3f}, "
                f"{meta['infomap']['seconds']:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
