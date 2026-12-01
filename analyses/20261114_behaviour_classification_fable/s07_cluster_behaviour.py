"""H3: how annotated behaviour frames distribute over the Infomap clusters.

For one partition (an Infomap job of ``s03_infomap_jobs.py``) and the annotated
recordings, every usable frame of every directed pair with a male actor is
assigned its cluster; a frame is positive for a behaviour group when a bout of
the group with that actor and target covers it. Per cluster c: frames n_c,
positive frames b_c, purity b_c / n_c.

Summary per (partition, behaviour group, scope), where scope is all annotated
recordings or one trial:

* the largest purity among clusters with at least ``MIN_FRAMES`` frames, and
  the share of the behaviour's frames that cluster holds;
* the number of clusters needed to hold 50% and 90% of the behaviour's frames
  (largest b_c first) and the pooled purity of those sets;
* the share of the behaviour's frames in clusters of purity >= 0.5 and >= 0.2;
* the number of clusters covering 95% of all usable time, of the time at
  D < 50 mm (paper state only) and of the annotated-bout frames.

The partition is unsupervised; this describes it and tunes nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bc_common as bc
import bc_detect as bd
import bc_states as bs
import numpy as np
import pandas as pd

from medaka3d.provenance import provenance

MIN_FRAMES = 500  # 3 s at 166 fps
GROUPS = {"FM": ["qc", "attack"], "MM": ["attack", "qc"]}


def n_to_cover(mass: np.ndarray, share: float) -> int:
    total = mass.sum()
    if total <= 0:
        return 0
    cum = np.cumsum(np.sort(mass)[::-1]) / total
    return int(np.searchsorted(cum, share - 1e-12) + 1)


def summarise(n: np.ndarray, b: np.ndarray, near: np.ndarray | None) -> dict:
    """n, b: frames and positive frames per cluster."""
    out = {
        "n_frames": int(n.sum()),
        "n_positive_frames": int(b.sum()),
        "base_rate": float(b.sum() / n.sum()) if n.sum() else float("nan"),
        "n_clusters_with_frames": int((n > 0).sum()),
        "n_clusters_95pct_time": n_to_cover(n.astype(float), 0.95),
        "n_clusters_95pct_behaviour": n_to_cover(b.astype(float), 0.95),
    }
    if near is not None:
        out["n_clusters_95pct_time_D_lt_50mm"] = n_to_cover(near.astype(float), 0.95)
    if b.sum() == 0:
        return out
    purity = np.divide(b, n, out=np.zeros(len(n)), where=n > 0)
    big = n >= MIN_FRAMES
    if big.any():
        top = int(np.flatnonzero(big)[np.argmax(purity[big])])
        out |= {
            "max_purity_cluster": top,
            "max_purity": float(purity[top]),
            "max_purity_cluster_frames": int(n[top]),
            "max_purity_cluster_share_of_behaviour": float(b[top] / b.sum()),
            "max_lift": float(purity[top] / out["base_rate"]),
        }
    order = np.argsort(-b)
    cum = np.cumsum(b[order]) / b.sum()
    for share in (0.5, 0.9):
        k = int(np.searchsorted(cum, share - 1e-12) + 1)
        sel = order[:k]
        out[f"n_clusters_for_{round(share * 100)}pct_behaviour"] = k
        out[f"purity_of_{round(share * 100)}pct_set"] = float(b[sel].sum() / n[sel].sum())
        out[f"time_share_of_{round(share * 100)}pct_set"] = float(n[sel].sum() / n.sum())
    for level in (0.5, 0.2):
        sel = big & (purity >= level)
        out[f"behaviour_share_in_purity_ge_{level}"] = float(b[sel].sum() / b.sum())
        out[f"n_clusters_purity_ge_{level}"] = int(sel.sum())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--jobs", nargs="+", required=True, help="Infomap job ids")
    parser.add_argument("--recordings", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", default="cluster_behaviour")
    parser.add_argument("--other", choices=("background", "excluded"), default="background",
                        help="frames of behaviours outside the three groups (amendment 1)")
    args = parser.parse_args()
    cfg = bc.load_config()
    args.out.mkdir(parents=True, exist_ok=True)
    recs = bs.load_recordings(cfg, args.recordings)
    rows, cluster_rows = [], []
    with provenance("bc_cluster_behaviour", args.out,
                    name=f"bc_cluster_behaviour__{args.tag}") as rec:
        rec.params_from(args)
        rec.param("min_frames", MIN_FRAMES)
        rec.input("script", Path(__file__), sha256=bc.sha256(Path(__file__)))
        for job_id in args.jobs:
            meta = json.loads((args.partitions / f"{job_id}.json").read_text())
            job = meta["job"]
            part_path = args.partitions / f"{job_id}.npz"
            rec.input(f"partition:{job_id}", part_path, sha256=bc.sha256(part_path))
            pt, space = job["pair_type"], job["space"]
            grid = bs.Grid(**job["grid"])
            n_states = bd.STATE6_N if space == "state6" else grid.n_states
            with np.load(part_path) as z:
                mapping = np.full(n_states, -1, np.int64)
                mapping[z["states"]] = z["membership"]
            k = int(mapping.max()) + 1
            if space == "state6":
                series = bs.state6_series(recs, pt, job["start"])
            else:
                series = bs.state_series(recs, pt, grid, version=job["version"],
                                         start=job["start"], d_limit_mm=job["d_limit_mm"])
            pairs = bs.ordered_pairs(pt)
            for group in GROUPS[pt]:
                n_by, b_by, near_by, absent = {}, {}, {}, 0
                idx = 0
                for r in recs:
                    every = bd.load_bouts(cfg, r.name)
                    bouts = bd.group_bouts(every, group, False)
                    trial = bs.trial_name(r.name)
                    for i, j in pairs:
                        s = series[idx]
                        idx += 1
                        sel = bouts[(bouts.actor == r.labels[i]) & (bouts.target == r.labels[j])]
                        y = bd.frame_mask(sel, r.n)
                        ok = s >= 0
                        if args.other == "excluded":
                            pair = (min(i, j), max(i, j))
                            ok &= ~bd.other_behaviour_mask(every, bouts, pair, r.n) | y
                        c = mapping[np.clip(s, 0, None)]
                        absent += int((ok & (c < 0)).sum())
                        ok &= c >= 0
                        n_by.setdefault(trial, np.zeros(k, np.int64))
                        b_by.setdefault(trial, np.zeros(k, np.int64))
                        near_by.setdefault(trial, np.zeros(k, np.int64))
                        n_by[trial] += np.bincount(c[ok], minlength=k)
                        b_by[trial] += np.bincount(c[ok & y], minlength=k)
                        if space != "state6":
                            d_bin = grid.unravel(np.clip(s, 0, None))[2]
                            close = ok & (d_bin * grid.d_max / grid.n_d < 50.0)
                            near_by[trial] += np.bincount(c[close], minlength=k)
                n_all, b_all = sum(n_by.values()), sum(b_by.values())
                near_all = sum(near_by.values()) if space != "state6" else None
                base = {"partition": job_id, "pair_type": pt, "space": space, "tau": job["tau"],
                        "group": group, "n_clusters_in_partition": k,
                        "frames_in_states_absent_from_partition": absent}
                rows.append(base | {"scope": "all", "n_trials": len(n_by),
                                    "n_recordings": len(recs)} | summarise(n_all, b_all, near_all))
                for trial in n_by:
                    near = near_by[trial] if space != "state6" else None
                    rows.append(base | {"scope": trial, "n_trials": 1}
                                | summarise(n_by[trial], b_by[trial], near))
                keep = np.flatnonzero(n_all > 0)
                table = pd.DataFrame({
                    "partition": job_id, "pair_type": pt, "group": group, "cluster": keep,
                    "n_frames": n_all[keep], "n_positive_frames": b_all[keep],
                })
                for trial in n_by:
                    table[f"n_frames_{trial}"] = n_by[trial][keep]
                    table[f"n_positive_frames_{trial}"] = b_by[trial][keep]
                cluster_rows.append(table)
        for stem, frame in (("summary", pd.DataFrame(rows)),
                            ("clusters", pd.concat(cluster_rows, ignore_index=True))):
            path = args.out / f"{args.tag}__{stem}.csv"
            frame.to_csv(path, index=False)
            rec.output(stem, path)


if __name__ == "__main__":
    main()
