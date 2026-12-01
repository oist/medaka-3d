"""Reporting: flatten the run outputs into tables (no new computation on poses).

Reads the outputs of the registered scripts under ``--run`` (sub-directories
``infomap``, ``pca``, ``detection``, ``h3``, ``identity_free``, ``holdout``)
and the bout tables of the dataset, applies the read-out rules of DESIGN.md
and writes CSV tables to ``--out``/tables. Nothing here touches a pose.

Tables:

* ``bout_retention``      original -> in window -> evaluable bouts and reasons lost;
* ``infomap_runs``        one row per Infomap job (settings and partition metrics);
* ``tau_rule``            the paper's tau rule applied to the sweep;
* ``detection_rows``      every row written by s05 (all windows, all training lengths);
* ``detection_primary``   one row per task, model, pair set and recording at the
                          training-side settings, with the no-smoothing result alongside;
* ``detection_by_trial``  the same summed over the test recordings of a trial;
* ``h5_four_arms``        the four arms of H5 at identical settings;
* ``holdout_primary``     the partially reviewed holdout, counts only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bc_common as bc
import bc_states as bs
import numpy as np
import pandas as pd

from medaka3d.provenance import provenance

H5_ARMS = {
    "mlp:six": "A0 base",
    "mlp:six+third": "A1 +third",
    "mlp:six+order": "A2 +order",
    "mlp:six+third+order": "A3 +both",
    "mlp:six+third+order+order_third": "A4 +both+joint",
}
KEYS = ["task", "model", "pair_set"]


def bout_retention(cfg: dict) -> pd.DataFrame:
    rows = []
    for name, rc in cfg["recordings"].items():
        path = Path(cfg["local_stage"]) / "derived" / "dataset" / f"{name}_bouts.csv"
        b = pd.read_csv(path)
        b = b[b.group.isin(["qc", "attack", "wrap"])]
        pair = np.where(
            b.actor.isna() | (b.actor == ""), "no_pair",
            np.where((b.actor == "F") | (b.target == "F"), "FM", "MM"),
        )
        b = b.assign(pair_type=pair)
        for (group, pt), g in b.groupby(["group", "pair_type"]):
            in_rec = g.n_frames.notna()
            evaluable = in_rec & (g.n_usable > 0)
            lost = g[~evaluable]
            reason = lost.main_loss_reason.where(lost.n_frames.notna(), "outside_recording")
            row = {
                "recording": bs.short(name), "trial": bs.trial_name(name), "role": rc["role"],
                "vocabulary": rc["vocabulary"], "group": group, "pair_type": pt,
                "n_original": len(g),
                "n_in_window": int((in_rec & (g.n_before_300s < g.n_frames)).sum()),
                "n_evaluable": int(evaluable.sum()),
                "n_half_usable": int((in_rec & (g.n_usable >= 0.5 * g.n_frames)).sum()),
            }
            for key in ("before_300s", "identity_unusable", "pose_incomplete",
                        "pose_marked_bad", "position_missing", "outside_recording"):
                row[f"lost_{key}"] = int((reason == key).sum())
            row["retention"] = row["n_evaluable"] / row["n_original"]
            in_window = max(row["n_in_window"], 1)
            row["retention_of_in_window"] = row["n_evaluable"] / in_window
            rows.append(row)
    return pd.DataFrame(rows)


def infomap_runs(run: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((run / "infomap").glob("*.json")):
        if path.name.endswith(".provenance.json"):
            continue
        meta = json.loads(path.read_text())
        if "job" not in meta:
            continue
        job, m = meta["job"], dict(meta["metrics"])
        ts = m.pop("implied_timescales_s", None)
        row = {
            "id": job["id"], "pair_type": job["pair_type"], "space": job["space"],
            "n_recordings": len(job["recordings"]),
            "n_trials_of_fish": len({bs.trial_name(n) for n in job["recordings"]}),
            "recordings": bs.partition_key(job["recordings"]),
            "grid": "{n_theta}x{n_theta}x{n_d}@{d_max_mm:g}mm".format(**job["grid"]),
            "tau_frames": job["tau"], "version": job["version"], "frames": job.get("frames", "own"),
            "start": job["start"], "d_limit_mm": job["d_limit_mm"], "null": job["null"],
            "fraction": job["fraction"], "infomap_trials": job["trials"], "seed": job["seed"],
            "igraph": meta["infomap"]["igraph"], "infomap_seconds": meta["infomap"]["seconds"],
        } | m
        if ts is not None:
            finite = [t for t in ts if t <= 600.0]
            row["implied_timescales_s"] = ";".join(f"{t:.2f}" for t in ts)
            row["n_timescales_above_600s"] = len(ts) - len(finite)
            row["slowest_timescale_below_600s"] = max(finite) if finite else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def tau_rule(runs: pd.DataFrame) -> pd.DataFrame:
    """tau_jump: first sweep value with largest-cluster share >= 0.15 and >= 2x the previous."""
    rows = []
    sweep = runs[runs.id.str.match(r"q1_(FM|MM)_tau\d+_t20$")]
    for pt, g in sweep.groupby("pair_type"):
        g = g.sort_values("tau_frames")
        share = g.largest_cluster_time_fraction.to_numpy()
        taus = g.tau_frames.to_numpy()
        jump = [k for k in range(1, len(taus)) if share[k] >= 0.15 and share[k] >= 2 * share[k - 1]]
        row = {"pair_type": pt, "tau_jump_frames": np.nan, "tau_star_frames": np.nan}
        if jump:
            k = jump[0]
            row = {
                "pair_type": pt, "tau_jump_frames": int(taus[k]),
                "tau_star_frames": int(taus[k - 1]),
                "share_at_tau_jump": float(share[k]), "share_at_tau_star": float(share[k - 1]),
                "tau_star_s": float(g.tau_s.to_numpy()[k - 1]),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def load_detection(directory: Path) -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted(directory.glob("*.csv"))]
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d["mlp_steps"] = d.mlp_steps.fillna(0).astype(int)
    if "other" not in d:  # rows written before amendment 1
        d["other"] = "background"
    return d


def relation_columns(d: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    vocab = {bs.short(n): rc["vocabulary"] for n, rc in cfg["recordings"].items()}
    d = d.assign(recording=d.recording.map(bs.short))
    trial = d.recording.str.rsplit("_", n=1).str[0]
    train_trials = d.train.map(lambda s: {x.rsplit("_", 1)[0] for x in s.split("+")})
    train_vocab = d.train.map(lambda s: {vocab[x] for x in s.split("+")})
    same_fish = [t in tt for t, tt in zip(trial, train_trials, strict=True)]
    same_vocab = [vocab[r] in tv for r, tv in zip(d.recording, train_vocab, strict=True)]
    return d.assign(
        trial=trial,
        fish=np.where(same_fish, "training fish", "unseen fish"),
        vocabulary=np.where(same_vocab, "training vocabulary", "other vocabulary"),
    )


def add_rates(d: pd.DataFrame) -> pd.DataFrame:
    def ratio(a, b):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)

    return d.assign(
        retention=ratio(d.n_bouts_evaluable, d.n_bouts_annotated),
        recall_evaluable=ratio(d.n_bouts_detected, d.n_bouts_evaluable),
        recall_original=ratio(d.n_bouts_detected, d.n_bouts_annotated),
    )


def detection_primary(d: pd.DataFrame) -> pd.DataFrame:
    """Selected training length; selected window with the window-0 result alongside."""
    d = d[d.steps_selected]
    sel = d[d.window_selected]
    raw = d[d.smooth_window_s == 0.0]
    on = [*KEYS, "recording", "split"]
    cols = ["ap", "n_bouts_detected", "n_false_intervals", "false_per_pair_minute", "threshold"]
    out = sel.merge(raw[on + cols], on=on, suffixes=("", "_no_smoothing"))
    out = out.rename(columns={"ap": "ap_at_selected_window", "ap_no_smoothing": "ap"})
    out = add_rates(out)
    n = out.n_bouts_evaluable
    out["recall_evaluable_no_smoothing"] = np.where(
        n > 0, out.n_bouts_detected_no_smoothing / n.where(n > 0, 1), np.nan
    )
    return out.drop(columns=["steps_selected", "window_selected"])


def by_trial(p: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    """Sum bouts and false intervals over the recordings of a trial; mean AP over recordings."""
    keys = ["task", "group", "narrow", "start", "pose", "frames", "other", "model", "pair_set",
            "train", "threshold_source", "split", "trial", "fish", "vocabulary", *(extra or [])]
    agg = p.groupby(keys, dropna=False).agg(
        n_recordings=("recording", "nunique"),
        mean_ap=("ap", "mean"),
        mean_chance=("chance", "mean"),
        n_recordings_with_positives=("ap", "count"),
        n_bouts_original=("n_bouts_annotated", "sum"),
        n_bouts_evaluable=("n_bouts_evaluable", "sum"),
        n_bouts_detected=("n_bouts_detected", "sum"),
        n_bouts_detected_no_smoothing=("n_bouts_detected_no_smoothing", "sum"),
        n_false_intervals=("n_false_intervals", "sum"),
        n_false_intervals_no_smoothing=("n_false_intervals_no_smoothing", "sum"),
        pair_minutes=("pair_minutes", "sum"),
    ).reset_index()
    ev = agg.n_bouts_evaluable.where(agg.n_bouts_evaluable > 0)
    orig = agg.n_bouts_original.where(agg.n_bouts_original > 0)
    agg["retention"] = agg.n_bouts_evaluable / orig
    agg["recall_evaluable"] = agg.n_bouts_detected / ev
    agg["recall_original"] = agg.n_bouts_detected / orig
    agg["recall_evaluable_no_smoothing"] = agg.n_bouts_detected_no_smoothing / ev
    agg["false_per_pair_minute"] = agg.n_false_intervals / agg.pair_minutes
    agg["false_per_pair_minute_no_smoothing"] = (
        agg.n_false_intervals_no_smoothing / agg.pair_minutes
    )
    return agg


def h5_four_arms(d: pd.DataFrame) -> pd.DataFrame:
    """The four arms at one common (training length, window), chosen on the training side."""
    out = []
    arms4 = list(H5_ARMS)[:4]
    d = d[d.model.isin(H5_ARMS) & (d.group == "attack")]
    for _, g in d.groupby(["task", "pair_set"]):
        four = g[g.model.isin(arms4)]
        if four.model.nunique() < 4:
            continue
        train = four[four.split != "test"]
        score = train.groupby(["mlp_steps", "smooth_window_s"]).agg(
            detected=("n_bouts_detected", "sum"), ap=("ap", "mean")
        ).reset_index()
        score = score.sort_values(
            ["detected", "ap", "smooth_window_s", "mlp_steps"],
            ascending=[False, False, True, True],
        )
        steps_star, w_star = int(score.iloc[0].mlp_steps), float(score.iloc[0].smooth_window_s)
        settings = {"matched_primary": (steps_star, w_star)}
        for steps in sorted(four.mlp_steps.unique()):
            settings[f"matched_no_smoothing_{steps}"] = (int(steps), 0.0)
        for label, (steps, w) in settings.items():
            sel = g[(g.mlp_steps == steps) & (g.smooth_window_s == w)]
            out.append(sel.assign(setting=label))
        own = g[g.steps_selected & g.window_selected]
        out.append(own.assign(setting="own_selected"))
    if not out:
        return pd.DataFrame()
    res = pd.concat(out, ignore_index=True)
    res["arm"] = res.model.map(H5_ARMS)
    # AP is quoted on unsmoothed scores: take it from the window-0 row of the same fit.
    on = [*KEYS, "recording", "split", "mlp_steps"]
    raw = d.loc[d.smooth_window_s == 0.0, [*on, "ap"]].rename(columns={"ap": "ap_unsmoothed"})
    res = res.rename(columns={"ap": "ap_at_window"}).merge(raw, on=on, how="left")
    res = res.rename(columns={"ap_unsmoothed": "ap"})
    return add_rates(res)


def h5_by_trial(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys =["task", "pair_set", "setting", "split", "trial", "fish"]
    agg = h.groupby([*keys, "arm"]).agg(
        mean_ap=("ap", "mean"),
        n_bouts_original=("n_bouts_annotated", "sum"),
        n_bouts_evaluable=("n_bouts_evaluable", "sum"),
        n_bouts_detected=("n_bouts_detected", "sum"),
        n_false_intervals=("n_false_intervals", "sum"),
        pair_minutes=("pair_minutes", "sum"),
        mlp_steps=("mlp_steps", "first"),
        smooth_window_s=("smooth_window_s", "first"),
    ).reset_index()
    ev = agg.n_bouts_evaluable.where(agg.n_bouts_evaluable > 0)
    agg["recall_evaluable"] = agg.n_bouts_detected / ev
    agg["recall_original"] = agg.n_bouts_detected / agg.n_bouts_original.where(
        agg.n_bouts_original > 0
    )
    agg["false_per_pair_minute"] = agg.n_false_intervals / agg.pair_minutes
    wide = agg.pivot_table(index=keys, columns="arm",
                           values=["mean_ap", "n_bouts_detected", "recall_evaluable"])
    wide.columns = [f"{a}__{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    for metric in ("mean_ap", "n_bouts_detected", "recall_evaluable"):
        a = [wide.get(f"{metric}__{H5_ARMS[m]}") for m in list(H5_ARMS)[:4]]
        if all(x is not None for x in a):
            wide[f"{metric}__interaction"] = (a[3] - a[2]) - (a[1] - a[0])
            wide[f"{metric}__both_minus_base"] = a[3] - a[0]
    return agg, wide


def amendment_effect(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Registered against amended evaluation, per task, model, pair set and test trial."""
    on = ["task", "group", "model", "pair_set", "split", "trial", "fish"]
    cols = ["mean_ap", "mean_chance", "n_bouts_original", "n_bouts_evaluable", "n_bouts_detected",
            "n_bouts_detected_no_smoothing", "false_per_pair_minute", "pair_minutes"]
    a = before.loc[before.split == "test", on + cols]
    b = after.loc[after.split == "test", on + cols]
    out = a.merge(b, on=on, suffixes=("_registered", "_amended"))
    out["pair_minutes_left_out"] = out.pair_minutes_registered - out.pair_minutes_amended
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--amend", type=Path, default=None,
                        help="outputs of an amendment (detection, holdout, h3, identity_free) "
                             "that replace those of --run in the tables")
    args = parser.parse_args()

    def source(sub: str) -> Path:
        if args.amend is not None and (args.amend / sub).is_dir():
            return args.amend / sub
        return args.run / sub

    cfg = bc.load_config()
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    with provenance("bc_tables", args.out, name="bc_tables") as rec:
        rec.params_from(args)
        rec.input("script", Path(__file__), sha256=bc.sha256(Path(__file__)))
        for path in sorted(args.run.rglob("*.provenance.json")):
            rec.input(f"run:{path.relative_to(args.run).as_posix()}", path,
                      sha256=bc.sha256(path))
        if args.amend is not None:
            for path in sorted(args.amend.rglob("*.provenance.json")):
                rec.input(f"amend:{path.relative_to(args.amend).as_posix()}", path,
                          sha256=bc.sha256(path))
        written = {}

        def save(name: str, frame: pd.DataFrame):
            if frame is None or frame.empty:
                return
            path = tables / f"{name}.csv"
            frame.to_csv(path, index=False)
            written[name] = path

        save("bout_retention", bout_retention(cfg))
        runs = infomap_runs(args.run)
        save("infomap_runs", runs)
        if not runs.empty:
            save("tau_rule", tau_rule(runs))
        for sub in ("pca", "h3", "identity_free"):
            for path in sorted(source(sub).glob("*.csv")):
                save(path.stem, pd.read_csv(path))
        d = load_detection(source("detection"))
        if not d.empty:
            d = relation_columns(d, cfg)
            save("detection_rows", d)
            p = detection_primary(d)
            save("detection_primary", p)
            save("detection_by_trial", by_trial(p))
            if source("detection") != args.run / "detection":
                before = load_detection(args.run / "detection")
                before = by_trial(detection_primary(relation_columns(before, cfg)))
                save("amendment_1_effect", amendment_effect(before, by_trial(p)))
            h = h5_four_arms(d)
            if not h.empty:
                save("h5_four_arms", h)
                agg, wide = h5_by_trial(h)
                save("h5_four_arms_by_trial", agg)
                save("h5_four_arms_contrasts", wide)
        hold = load_detection(source("holdout"))
        if not hold.empty:
            hold = relation_columns(hold, cfg)
            save("holdout_rows", hold)
            save("holdout_primary", detection_primary(hold))
        for name, path in written.items():
            rec.output(name, path)
    print("\n".join(sorted(written)))


if __name__ == "__main__":
    main()
