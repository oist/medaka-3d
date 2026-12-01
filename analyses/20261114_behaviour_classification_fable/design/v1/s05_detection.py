"""Fit detectors on training recordings and evaluate them with the fixed rules.

One invocation runs a list of *tasks* (JSON). A task names the training and
test recordings, the behaviour group, the definition (broad or narrow), the
analysis start and the models. For every model the script

1. scores each training recording out of fold (leave one recording out) and
   fixes, on those scores only, the smoothing window of the score and the
   threshold at 0.5 false-detection intervals per pair-minute;
2. fits on all training recordings and scores the test recordings (skipped
   with ``--train-only``, the mode used before the design was registered);
3. writes one row per (task, model, recording, evaluated pair set).

Cluster lookups need the Infomap partition of the task's training recordings
(``--partitions`` directory, job ids ``<space>_<pairtype>_<train key>``); the
partition is unsupervised, so it is shared by the out-of-fold label tables.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import bc_common as bc
import bc_detect as bd
import bc_states as bs
import numpy as np
import pandas as pd

from medaka3d.provenance import provenance

DIRECTED = [(1, 0), (2, 0), (1, 2), (2, 1)]
PAIR_SETS = {"FM": [(0, 1), (0, 2)], "MM": [(1, 2)], "ALL": [(0, 1), (0, 2), (1, 2)]}
EVALUATED = {"qc": ["FM"], "attack": ["ALL", "MM", "FM"], "wrap": ["FM"]}
N_SEEDS = 3
MLP_STEP_GRID = (300, 1000)
MLP_STEPS_DEFAULT = 1000


def tables_of(cfg: dict, name: str, start: str) -> dict:
    """Directed tables of one recording, cached on local disk."""
    cache = Path(cfg["local_stage"]) / "derived" / "features" / f"{name}__{start}.npz"
    if cache.is_file():
        with np.load(cache) as z:
            return {
                d: {k: z[f"{d[0]}{d[1]}_{k}"] for k in ("X", "usable", "state3", "state6", "D")}
                for d in DIRECTED
            } | {"dt": float(z["dt"]), "n": int(z["n"])}
    r = bs.Recording(cfg, name)
    out, flat = {}, {}
    for d in DIRECTED:
        out[d] = bd.directed_table(r, d[0], d[1], start)
        for k, v in out[d].items():
            flat[f"{d[0]}{d[1]}_{k}"] = v
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, dt=r.dt, n=r.n, **flat)
    return out | {"dt": r.dt, "n": r.n}


def directed_labels(bouts: pd.DataFrame, n: int, labels=("F", "M1", "M2")) -> dict:
    out = {}
    for i, j in DIRECTED:
        b = bouts[(bouts.actor == labels[i]) & (bouts.target == labels[j])]
        out[(i, j)] = bd.frame_mask(b, n)
    return out


def pair_bouts(bouts: pd.DataFrame, pair, labels=("F", "M1", "M2")) -> pd.DataFrame:
    a, b = labels[pair[0]], labels[pair[1]]
    sel = ((bouts.actor == a) & (bouts.target == b)) | ((bouts.actor == b) & (bouts.target == a))
    return bouts[sel]


class Data:
    """Feature tables and labels of the recordings of one task."""

    def __init__(self, cfg, names, group, narrow, start):
        self.rec = {}
        for name in names:
            t = tables_of(cfg, name, start)
            b = bd.group_bouts(bd.load_bouts(cfg, name), group, narrow)
            self.rec[name] = {"t": t, "bouts": b, "y": directed_labels(b, t["n"])}

    def rows(self, names, directed, key):
        """Usable rows of the given directed pairs: (values, labels)."""
        xs, ys = [], []
        for name in names:
            r = self.rec[name]
            for d in directed:
                u = r["t"][d]["usable"]
                xs.append(r["t"][d][key][u])
                ys.append(r["y"][d][u])
        return np.concatenate(xs), np.concatenate(ys)


def load_partition(part_dir: Path, space: str, pair_type: str, train_key: str, n_states: int):
    path = part_dir / f"{space}_{pair_type}_{train_key}.npz"
    with np.load(path) as z:
        mapping = np.full(n_states, -1, np.int64)
        mapping[z["states"]] = z["membership"]
    return mapping


def make_model(model: str, data: Data, train, part_dir, train_key, steps=None):
    """Fit on ``train``; return f(recording name, directed pair) -> scores for all frames."""
    if model == "dist":
        return lambda name, d: -data.rec[name]["t"][d]["D"].astype(np.float64)
    kind = model.split(":")[0]
    if kind in ("state3", "clust3", "state6", "clust6"):
        key = "state3" if kind.endswith("3") else "state6"
        n_states = 8000 if key == "state3" else bd.STATE6_N
        fitted = {}
        for pt, directed in (("FM", [(1, 0), (2, 0)]), ("MM", [(1, 2), (2, 1)])):
            mapping = None
            if kind.startswith("clust"):
                mapping = load_partition(part_dir, key, pt, train_key, n_states)
            s, y = data.rows(train, directed, key)
            fitted[pt] = bd.Lookup(n_states, mapping=mapping).fit(s, y)

        def score(name, d):
            pt = "FM" if d[1] == 0 else "MM"
            return fitted[pt].predict(data.rec[name]["t"][d][key])

        return score
    if kind == "mlp":
        cols = bd.block_columns(model.split(":")[1].split("+"))
        xs, ys = [], []
        for name in train:
            r = data.rec[name]
            for d in DIRECTED:
                u = r["t"][d]["usable"]
                x = r["t"][d]["X"][u][:, cols]
                xs.append(np.column_stack([x, np.full(len(x), float(d[1] == 0), np.float32)]))
                ys.append(r["y"][d][u])
        x, y = np.concatenate(xs), np.concatenate(ys)
        if y.sum() < 10:
            return lambda name, d: np.zeros(data.rec[name]["t"]["n"])
        scorers = [bd.fit_mlp(x, y, seed, steps=steps) for seed in range(N_SEEDS)]

        def score(name, d):
            t = data.rec[name]["t"][d]
            xx = np.column_stack(
                [t["X"][:, cols], np.full(len(t["X"]), float(d[1] == 0), np.float32)]
            )
            return np.mean([s(xx) for s in scorers], axis=0).astype(np.float64)

        return score
    raise ValueError(model)


def units_of(data: Data, name: str, score_fn, pairs) -> list[dict]:
    r = data.rec[name]
    units = []
    for pair in pairs:
        directed = bd.directed_of(pair)
        score = np.max([score_fn(name, d) for d in directed], axis=0)
        usable = r["t"][directed[0]]["usable"]
        b = pair_bouts(r["bouts"], pair)
        annotated = bd.frame_mask(b, r["t"]["n"])
        units.append(
            {
                "score": score, "usable": usable, "annotated": annotated, "label": annotated,
                "bouts": b, "dt": r["t"]["dt"], "pair": bd.PAIR_NAME[pair],
            }
        )
    return units


def run_task(cfg, task, part_dir, train_only: bool) -> list[dict]:
    group, narrow = task["group"], task.get("narrow", False)
    start = task.get("start", "300s")
    train = task["train"]
    test = [] if train_only else task["test"]
    data = Data(cfg, sorted(set(train) | set(test)), group, narrow, start)
    train_key = task.get("train_key", "")
    rows = []
    for model in task["models"]:
        t0 = time.time()
        # MLP training length: chosen on the training folds only (mean out-of-fold AP
        # on the group's first pair set); a single training recording uses the default.
        is_mlp = model.startswith("mlp")
        variants = MLP_STEP_GRID if is_mlp and len(train) > 1 else (MLP_STEPS_DEFAULT,)
        if not is_mlp:
            variants = (None,)
        chosen = None
        for steps in variants:
            cand = {}
            for held in train:
                rest = [n for n in train if n != held]
                if not rest:
                    continue
                fn = make_model(model, data, rest, part_dir, train_key, steps)
                cand[held] = {
                    ps: units_of(data, held, fn, PAIR_SETS[ps]) for ps in EVALUATED[group]
                }
            first = EVALUATED[group][0]
            mean_ap = float(
                np.nanmean([bd.evaluate_units(c[first], np.inf)["ap"] for c in cand.values()])
            ) if cand else float("nan")
            if chosen is None or mean_ap > chosen[0]:
                chosen = (mean_ap, steps, cand)
        _, steps, oof = chosen
        fn = make_model(model, data, train, part_dir, train_key, steps) if test else None
        if not oof:  # a single training recording: tuned in sample, flagged
            fn1 = make_model(model, data, train, part_dir, train_key, steps)
            oof = {
                train[0]: {ps: units_of(data, train[0], fn1, PAIR_SETS[ps])
                           for ps in EVALUATED[group]}
            }
            source = "train_in_sample"
        else:
            source = "train_oof"
        for ps in EVALUATED[group]:
            # Smoothing window and threshold from the training side only.
            best = None
            for w in bd.SMOOTH_GRID_S:
                by_rec = {held: bd.smooth_units(oof[held][ps], w) for held in oof}
                thr = bd.choose_threshold([u for us in by_rec.values() for u in us])
                ev = {held: bd.evaluate_units(us, thr) for held, us in by_rec.items()}
                key = (
                    sum(e["n_bouts_detected"] for e in ev.values()),
                    float(np.nanmean([e["ap"] for e in ev.values()])),
                    -w,
                )
                if best is None or key > best[0]:
                    best = (key, w, thr, ev)
            _, w, thr, ev = best
            base = {
                "task": task["id"], "group": group, "narrow": narrow, "start": start,
                "model": model, "pair_set": ps, "train": "+".join(n[9:14] for n in train),
                "threshold_source": source, "smooth_window_s": w,
                "mlp_steps": steps if is_mlp else "",
            }
            for held in oof:
                raw_ap = bd.evaluate_units(oof[held][ps], np.inf)["ap"]
                rows.append(
                    base | {"recording": held, "split": source} | ev[held] | {"ap_raw": raw_ap}
                )
            for name in test:
                units = units_of(data, name, fn, PAIR_SETS[ps])
                raw_ap = bd.evaluate_units(units, np.inf)["ap"]
                rows.append(
                    base | {"recording": name, "split": "test"}
                    | bd.evaluate_units(bd.smooth_units(units, w), thr) | {"ap_raw": raw_ap}
                )
        print(f"  {task['id']} {model}: {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, default=None)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="task ids to run")
    args = parser.parse_args()
    cfg = bc.load_config()
    tasks = json.loads(args.tasks.read_text())
    if args.only:
        tasks = [t for t in tasks if t["id"] in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.tasks.stem + ("__train_only" if args.train_only else "")
    with provenance("bc_detection", args.out, name=f"bc_detection__{stem}") as rec:
        rec.params_from(args)
        rec.param("tasks", tasks)
        rec.param("mlp_seeds", list(range(N_SEEDS)))
        rec.param("mlp_step_grid", list(MLP_STEP_GRID))
        rec.param("smooth_grid_s", list(bd.SMOOTH_GRID_S))
        rec.input("tasks", args.tasks, sha256=bc.sha256(args.tasks))
        for script in ("bc_detect.py", "bc_states.py", "s05_detection.py"):
            rec.input(script, bc.HERE / script, sha256=bc.sha256(bc.HERE / script))
        rows = []
        for task in tasks:
            print(task["id"], flush=True)
            rows += run_task(cfg, task, args.partitions, args.train_only)
            pd.DataFrame(rows).to_csv(args.out / f"{stem}.csv", index=False)
        rec.output("rows", args.out / f"{stem}.csv")


if __name__ == "__main__":
    main()
