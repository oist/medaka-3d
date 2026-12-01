"""What does dropping the reviewer's unusable intervals do to a distance detector?

An identity-free, tank-level detector that needs no names and no pose: the
score of a frame is minus the smallest pectoral distance between any two chain
slots that have a position. A frame is positive if any annotated bout of the
behaviour group (any pair) covers it. Because no identity is used, the same
detector can be evaluated

* on every frame after 300 s where at least two slots have a position (A),
* only where the ID-pass names all three fish (B, the frames every other
  analysis here is restricted to),
* only where it does not (C, the reviewer's unusable intervals and gaps).

The threshold is fixed per frame set and smoothing window on the training
recordings at 0.5 false-detection intervals per tank-minute, as in the main
evaluation; rows are written for every smoothing window, with the
training-side choice marked.

Scope. This is a sensitivity analysis of the exclusion for one detector
(distance only, tank level). It says whether annotated frames are more or less
frequent, and whether this one score separates them better or worse, inside
the unusable intervals. It does not say what a pair-level state or network
detector would do there (those need names), it cannot attribute a detection to
a pair, and the threshold is tuned in sample on the training recordings (a
fixed score with no fitted parameters).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import bc_common as bc
import bc_detect as bd
import bc_states as bs
import numpy as np
import pandas as pd

from medaka3d.provenance import provenance


def units_of(cfg, stage, name, group, rec, other="background"):
    with np.load(stage.record(rec, f"{name}:chain_label")) as z:
        xyz, slot_track = z["xyz"].astype(np.float64), z["slot_track"]
    valid = np.isfinite(xyz).all(axis=2) & (slot_track >= 0)
    d = np.full((len(xyz), 3), np.inf)
    for c, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        ok = valid[:, a] & valid[:, b]
        d[ok, c] = np.linalg.norm(xyz[ok, a] - xyz[ok, b], axis=1)
    min_d = d.min(axis=1)
    r = bs.Recording(cfg, name)
    base = np.isfinite(min_d) & r.post
    named = r["known"].all(axis=1)
    every = bd.load_bouts(cfg, name)
    bouts = bd.group_bouts(every, group, False)
    label = bd.frame_mask(bouts, r.n)
    if other == "excluded":
        # Amendment 1: tank-level frames inside a bout of a behaviour outside the three
        # groups (any pair) are left out, unless a bout of the evaluated group covers them.
        paired = every[(every.group == "other") & every.actor.notna() & (every.actor != "")]
        base &= ~(bd.frame_mask(paired, r.n) & ~label)
    out = {}
    for key, usable in (("A_all", base), ("B_named", base & named), ("C_unnamed", base & ~named)):
        out[key] = {
            "score": -np.where(np.isfinite(min_d), min_d, 1e9), "usable": usable,
            "annotated": label, "label": label, "bouts": bouts, "dt": r.dt,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", default="identity_free")
    parser.add_argument("--other", choices=("background", "excluded"), default="background",
                        help="frames of behaviours outside the three groups (amendment 1)")
    args = parser.parse_args()
    cfg = bc.load_config()
    stage = bc.Stage(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with provenance("bc_identity_free", args.out, name=f"bc_identity_free__{args.tag}") as rec:
        rec.params_from(args)
        rec.input("script", Path(__file__), sha256=bc.sha256(Path(__file__)))
        for group in ("attack", "qc"):
            units = {n: units_of(cfg, stage, n, group, rec, args.other)
                     for n in [*args.train, *args.test]}
            for key in ("A_all", "B_named", "C_unnamed"):
                per_w, best = {}, None
                for w in bd.SMOOTH_GRID_S:
                    sm = {n: bd.smooth_units([units[n][key]], w) for n in units}
                    thr = bd.choose_threshold([sm[n][0] for n in args.train])
                    ev = {n: bd.evaluate_units(sm[n], thr) for n in units}
                    score = (sum(ev[n]["n_bouts_detected"] for n in args.train), -w)
                    per_w[w] = ev
                    if best is None or score > best[0]:
                        best = (score, w)
                for w, ev in per_w.items():
                    for n in units:
                        rows.append(
                            {
                                "group": group, "frame_set": key, "other": args.other,
                                "recording": n,
                                "split": "train_in_sample" if n in args.train else "test",
                                "smooth_window_s": w, "window_selected": w == best[1],
                            }
                            | ev[n]
                        )
        path = args.out / f"{args.tag}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        rec.output("rows", path)


if __name__ == "__main__":
    main()
