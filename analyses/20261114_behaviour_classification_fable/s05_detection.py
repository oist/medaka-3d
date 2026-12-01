"""Fit detectors on training recordings and evaluate them with the fixed rules.

One invocation runs a list of *tasks* (JSON). A task names the training and
test recordings, the behaviour group, the definition (broad or narrow), the
analysis start, the pose version and the models. For every model the script

1. scores each training recording out of fold. The folds are **trials** (the
   independent unit): every recording of one trial is scored by a model fitted
   on the other training trials. A training set of a single trial falls back
   to leave-one-recording-out inside that trial, and a single recording to
   in-sample scores; both are flagged in ``threshold_source`` and are not
   trial-level selections;
2. fixes on those scores only: the training length of a network (best mean
   out-of-fold AP), the smoothing window of the score (most out-of-fold bouts
   detected) and, for every window, the threshold at 0.5 false-detection
   intervals per pair-minute;
3. fits on all training recordings and scores the test recordings (skipped
   with ``--train-only``, the mode used before the design was registered);
4. writes one row per (task, model, training length, smoothing window,
   recording, evaluated pair set). Rows of every window and of every training
   length are written, with ``window_selected`` and ``steps_selected`` marking
   the training-side choice, so the result without smoothing (window 0) and
   comparisons at identical settings are always available.

Cluster lookups need the Infomap partition of exactly the recordings a model
is fitted on (``--partitions`` directory, job ids
``<space>_<pairtype>_<partition key>``), so an out-of-fold model never sees a
partition that included the held-out trial.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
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
TABLE_KEYS = ("X", "usable", "state3", "state6", "D")
PARTITIONS_USED: set[Path] = set()


def cache_path(cfg: dict, name: str, start: str, version: str) -> Path:
    suffix = "" if version == "sg" else f"__{version}"
    return Path(cfg["local_stage"]) / "derived" / "features" / f"{name}__{start}{suffix}.npz"


def ensure_cache(cfg: dict, name: str, start: str, version: str) -> Path:
    cache = cache_path(cfg, name, start, version)
    if not cache.is_file():
        r = bs.Recording(cfg, name)
        flat = {}
        for d in DIRECTED:
            for k, v in bd.directed_table(r, d[0], d[1], start, version).items():
                flat[f"{d[0]}{d[1]}_{k}"] = v
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, dt=r.dt, n=r.n, **flat)
        os.replace(tmp, cache)
    return cache


def tables_of(cfg: dict, name: str, start: str, version: str = "sg") -> dict:
    """Directed tables of one recording, cached on local disk."""
    with np.load(ensure_cache(cfg, name, start, version)) as z:
        return {
            d: {k: z[f"{d[0]}{d[1]}_{k}"] for k in TABLE_KEYS} for d in DIRECTED
        } | {"dt": float(z["dt"]), "n": int(z["n"])}


def usable_of(cfg: dict, name: str, start: str, version: str) -> dict:
    with np.load(ensure_cache(cfg, name, start, version)) as z:
        return {d: z[f"{d[0]}{d[1]}_usable"] for d in DIRECTED}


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
    """Feature tables and labels of the recordings of one task.

    ``frames='common'`` keeps only the pair frames usable in both pose
    versions, so 'sg' and 'raw' are compared on identical frames.
    """

    def __init__(self, cfg, names, group, narrow, start, pose="sg", frames="own",
                 other="background"):
        if other not in ("background", "excluded"):
            raise ValueError(other)
        self.rec = {}
        for name in names:
            t = tables_of(cfg, name, start, pose)
            if frames == "common":
                twin = usable_of(cfg, name, start, "raw" if pose == "sg" else "sg")
                for d in DIRECTED:
                    t[d]["usable"] = t[d]["usable"] & twin[d]
            elif frames != "own":
                raise ValueError(frames)
            every = bd.load_bouts(cfg, name)
            b = bd.group_bouts(every, group, narrow)
            if other == "excluded":
                # Amendment 1 (the request's evaluation rule): frames of a pair inside a
                # bout of a behaviour outside the three groups (follow, chase, approach,
                # ...) are neither positive nor negative; a bout of the evaluated group
                # keeps its frames.
                for pair in PAIR_SETS["ALL"]:
                    drop = bd.other_behaviour_mask(every, b, pair, t["n"])
                    for d in bd.directed_of(pair):
                        t[d]["usable"] = t[d]["usable"] & ~drop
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


def load_partition(part_dir: Path, space: str, pair_type: str, key: str, n_states: int):
    path = part_dir / f"{space}_{pair_type}_{key}.npz"
    PARTITIONS_USED.add(path)
    with np.load(path) as z:
        mapping = np.full(n_states, -1, np.int64)
        mapping[z["states"]] = z["membership"]
    return mapping


def memo(fn):
    cache = {}

    def cached(name, d):
        if (name, d) not in cache:
            cache[(name, d)] = fn(name, d)
        return cache[(name, d)]

    return cached


def make_model(model: str, data: Data, train, part_dir, steps=None):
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
                mapping = load_partition(part_dir, key, pt, bs.partition_key(train), n_states)
            s, y = data.rows(train, directed, key)
            fitted[pt] = bd.Lookup(n_states, mapping=mapping).fit(s, y)

        def score(name, d):
            pt = "FM" if d[1] == 0 else "MM"
            return fitted[pt].predict(data.rec[name]["t"][d][key])

        return memo(score)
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

        return memo(score)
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


def folds_of(train: list[str]) -> tuple[str, list[tuple[list[str], list[str]]]]:
    """Training-side folds: (label, [(held recordings, recordings fitted on)]).

    Two or more trials: leave one trial out. One trial: leave one recording
    out inside it (flagged). One recording: in sample (flagged).
    """
    by_trial: dict[str, list[str]] = {}
    for n in train:
        by_trial.setdefault(bs.trial_name(n), []).append(n)
    if len(by_trial) >= 2:
        return "train_oof_trial", [
            (held, [n for n in train if n not in held]) for held in by_trial.values()
        ]
    if len(train) >= 2:
        return "train_oof_recording_same_trial", [
            ([n], [m for m in train if m != n]) for n in train
        ]
    return "train_in_sample", [(list(train), list(train))]


def nanmean(values) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = float(np.nanmean(values)) if len(values) else float("nan")
    return m


def run_task(cfg, task, part_dir, train_only: bool) -> list[dict]:
    group, narrow = task["group"], task.get("narrow", False)
    start, pose, frames = task.get("start", "300s"), task.get("pose", "sg"), task.get(
        "frames", "own"
    )
    other = task.get("other", "background")
    train = task["train"]
    test = [] if train_only else task["test"]
    data = Data(cfg, sorted(set(train) | set(test)), group, narrow, start, pose, frames, other)
    source, folds = folds_of(train)
    n_trials = len({bs.trial_name(n) for n in train})
    first = EVALUATED[group][0]
    rows = []
    for model in task["models"]:
        t0 = time.time()
        is_mlp = model.startswith("mlp")
        if not is_mlp:
            variants = (None,)
        elif source == "train_in_sample":
            variants = (MLP_STEPS_DEFAULT,)
        else:
            variants = MLP_STEP_GRID
        oof, final, mean_ap = {}, {}, {}
        for steps in variants:
            oof[steps] = {}
            fn = None
            for held, rest in folds:
                fn = make_model(model, data, rest, part_dir, steps)
                for name in held:
                    oof[steps][name] = {
                        ps: units_of(data, name, fn, PAIR_SETS[ps]) for ps in EVALUATED[group]
                    }
            mean_ap[steps] = nanmean(
                [bd.evaluate_units(u[first], np.inf)["ap"] for u in oof[steps].values()]
            )
            if not test:
                final[steps] = None
            elif source == "train_in_sample":
                final[steps] = fn
            else:
                final[steps] = make_model(model, data, train, part_dir, steps)
        # Training length: best mean out-of-fold AP; ties and NaN go to the shorter fit.
        steps_sel = max(variants, key=lambda s: np.nan_to_num(mean_ap[s], nan=-1.0))
        for steps in variants:
            test_units = {
                name: {ps: units_of(data, name, final[steps], PAIR_SETS[ps])
                       for ps in EVALUATED[group]}
                for name in test
            }
            for ps in EVALUATED[group]:
                per_w, best = {}, None
                for w in bd.SMOOTH_GRID_S:
                    by_rec = {h: bd.smooth_units(oof[steps][h][ps], w) for h in oof[steps]}
                    thr = bd.choose_threshold([u for us in by_rec.values() for u in us])
                    ev = {h: bd.evaluate_units(us, thr) for h, us in by_rec.items()}
                    key = (
                        sum(e["n_bouts_detected"] for e in ev.values()),
                        np.nan_to_num(nanmean([e["ap"] for e in ev.values()]), nan=-1.0),
                        -w,
                    )
                    per_w[w] = (thr, ev)
                    if best is None or key > best[0]:
                        best = (key, w)
                for w in bd.SMOOTH_GRID_S:
                    thr, ev = per_w[w]
                    base = {
                        "task": task["id"], "group": group, "narrow": narrow, "start": start,
                        "pose": pose, "frames": frames, "other": other, "model": model,
                        "pair_set": ps,
                        "train": "+".join(bs.short(n) for n in train),
                        "n_train_trials": n_trials, "threshold_source": source,
                        "mlp_steps": steps if is_mlp else "",
                        "steps_selected": steps == steps_sel,
                        "oof_mean_ap_unsmoothed": mean_ap[steps],
                        "smooth_window_s": w, "window_selected": w == best[1],
                    }
                    for held in oof[steps]:
                        rows.append(base | {"recording": held, "split": source} | ev[held])
                    for name in test:
                        units = bd.smooth_units(test_units[name][ps], w)
                        rows.append(
                            base | {"recording": name, "split": "test"}
                            | bd.evaluate_units(units, thr)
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
    parser.add_argument("--shard", default=None, help="i/n: run tasks i, i+n, ... of the list")
    parser.add_argument("--cache-only", action="store_true",
                        help="build the feature caches of the listed tasks and stop")
    args = parser.parse_args()
    cfg = bc.load_config()
    tasks = json.loads(args.tasks.read_text())
    if args.only:
        tasks = [t for t in tasks if t["id"] in args.only]
    stem = args.tasks.stem + ("__train_only" if args.train_only else "")
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        tasks = tasks[i::n]
        stem += f"__shard{i}of{n}"
    if args.cache_only:
        wanted = set()
        for t in tasks:
            names = t["train"] if args.train_only else [*t["train"], *t["test"]]
            versions = ["sg", "raw"] if t.get("frames") == "common" else [t.get("pose", "sg")]
            wanted |= {(n, t.get("start", "300s"), v) for n in names for v in versions}
        for name, start, version in sorted(wanted):
            print(ensure_cache(cfg, name, start, version).name, flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with provenance("bc_detection", args.out, name=f"bc_detection__{stem}") as rec:
        rec.params_from(args)
        rec.param("tasks", tasks)
        rec.param("mlp_seeds", list(range(N_SEEDS)))
        rec.param("mlp_step_grid", list(MLP_STEP_GRID))
        rec.param("smooth_grid_s", list(bd.SMOOTH_GRID_S))
        rec.input("tasks", args.tasks, sha256=bc.sha256(args.tasks))
        for script in ("bc_detect.py", "bc_states.py", "s05_detection.py"):
            rec.input(script, bc.HERE / script, sha256=bc.sha256(bc.HERE / script))
        names = sorted(
            {n for t in tasks for n in (t["train"] if args.train_only else t["train"] + t["test"])}
        )
        for name in names:
            path = Path(cfg["local_stage"]) / "derived" / "dataset" / f"{name}.npz"
            rec.input(f"{name}:dataset", path, sha256=bc.sha256(path))
        rows = []
        for task in tasks:
            print(task["id"], flush=True)
            rows += run_task(cfg, task, args.partitions, args.train_only)
            pd.DataFrame(rows).to_csv(args.out / f"{stem}.csv", index=False)
        for path in sorted(PARTITIONS_USED):
            rec.input(f"partition:{path.stem}", path, sha256=bc.sha256(path))
        rec.output("rows", args.out / f"{stem}.csv")


if __name__ == "__main__":
    main()
