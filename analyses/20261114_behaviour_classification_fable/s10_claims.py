"""Reporting: collect the numbers behind every statement into ``claims.csv``.

One row per number: question, claim, metric, value, unit, split, n_trials,
n_recordings, note. Rows are read from the tables of ``s08_tables.py``; this
script computes nothing from poses. ``n_trials`` counts independent trials
(group + trial), ``n_recordings`` the recordings behind the number.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import bc_common as bc
import numpy as np
import pandas as pd

from medaka3d.provenance import provenance

PT = {"FM": "female-male", "MM": "male-male"}
SUBSETS = ["all", "D<100mm", "D<60mm", "D<40mm", "D<20mm"]
QC_MODELS = ["dist", "state3", "clust3", "state6", "clust6", "mlp:six"]
ATTACK_MODELS = [*QC_MODELS, "mlp:six+third", "mlp:six+order", "mlp:six+third+order",
                 "mlp:six+third+order+order_third"]
ALL12 = "twelve fully reviewed recordings (K_1, P_1, E_1, G_1)"


class Claims:
    def __init__(self):
        self.rows = []

    def add(self, question, claim, metric, value, unit, split, n_trials, n_recordings, note=""):
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return
        if isinstance(value, (float, np.floating)):
            value = float(f"{value:.5g}")
        self.rows.append({
            "question": question, "claim": claim, "metric": metric, "value": value,
            "unit": unit, "split": split, "n_trials": int(n_trials),
            "n_recordings": int(n_recordings), "note": note,
        })


def read(tables: Path, name: str) -> pd.DataFrame | None:
    path = tables / f"{name}.csv"
    return pd.read_csv(path) if path.is_file() else None


def one(runs, job_id, col):
    v = runs.loc[runs.id == job_id, col]
    return float(v.iloc[0]) if len(v) else None


def q1(c: Claims, runs, rule):
    metrics = [("n_clusters", "clusters"), ("n_clusters_95pct_time", "clusters"),
               ("effective_clusters", "clusters"), ("largest_cluster_time_fraction", "fraction"),
               ("retention", "fraction"), ("retention_chance", "fraction"),
               ("codelength_bits", "bits"), ("n_states_visited", "states")]
    for pt, name in PT.items():
        base = f"q1_{pt}_tau017"
        for metric, unit in metrics:
            c.add("Q1", f"{name}: paper state at tau = 17 frames (0.102 s), 500 Infomap trials",
                  metric, one(runs, f"{base}_t500", metric), unit, ALL12, 4, 12,
                  "paper: 56 clusters, 16 covering 95% of fight time")
        for metric, unit in metrics[:7]:
            c.add("Q1", f"{name}: same with 20 Infomap trials", metric,
                  one(runs, f"{base}_t20", metric), unit, ALL12, 4, 12)
            for null, label in (("shift", "null N2: partner shifted by >= 60 s"),
                                ("permute", "null N1: states permuted in time")):
                g = runs[runs.id.str.startswith(f"{base}_{null}_s")]
                if len(g):
                    c.add("Q1", f"{name}: {label}, tau = 17 frames, 20 trials", metric,
                          float(g[metric].mean()), unit, ALL12, 4, 12,
                          f"mean of {len(g)} seeds; range {g[metric].min():.4g}"
                          f"-{g[metric].max():.4g}")
        sweep = runs[runs.id.str.match(rf"q1_{pt}_tau\d+_t20$")].sort_values("tau_frames")
        if len(sweep):
            k = sweep.n_clusters.idxmin()
            c.add("Q1", f"{name}: smallest cluster count over the tau sweep (0.018-1.0 s)",
                  "n_clusters", float(sweep.n_clusters.min()), "clusters", ALL12, 4, 12,
                  f"at tau = {int(sweep.tau_frames[k])} frames; 20 trials")
            for _, r in sweep.iterrows():
                c.add("Q1", f"{name}: tau sweep, tau = {int(r.tau_frames)} frames "
                      f"({r.tau_s:.3f} s), 20 trials", "n_clusters", float(r.n_clusters),
                      "clusters", ALL12, 4, 12)
                c.add("Q1", f"{name}: tau sweep, tau = {int(r.tau_frames)} frames "
                      f"({r.tau_s:.3f} s), 20 trials", "largest_cluster_time_fraction",
                      float(r.largest_cluster_time_fraction), "fraction", ALL12, 4, 12)
        for tau in (8, 33, 66):
            g = runs[runs.id.str.startswith(f"q1_{pt}_tau{tau:03d}_shift_s")]
            if len(g):
                c.add("Q1", f"{name}: null N2 at tau = {tau} frames, 20 trials", "n_clusters",
                      float(g.n_clusters.mean()), "clusters", ALL12, 4, 12,
                      f"mean of {len(g)} seeds")
        if rule is not None and len(rule[rule.pair_type == pt]):
            r = rule[rule.pair_type == pt].iloc[0]
            c.add("Q1", f"{name}: the paper's tau rule (largest cluster >= 0.15 and doubling)",
                  "tau_jump_frames", r.tau_jump_frames, "frames", ALL12, 4, 12,
                  "no value means no sweep step qualifies")
            c.add("Q1", f"{name}: tau just below the jump", "tau_star_frames",
                  r.tau_star_frames, "frames", ALL12, 4, 12)
            for metric, unit in metrics[:4]:
                c.add("Q1", f"{name}: paper state at tau-star, 500 Infomap trials", metric,
                      one(runs, f"q1_{pt}_taustar_t500", metric), unit, ALL12, 4, 12)
        variants = [("raw", "triangulated poses, own frames"),
                    ("sg_common", "smoothed poses on the frames common to both versions"),
                    ("raw_common", "triangulated poses on the frames common to both versions"),
                    ("reviewer", "analysis start at the reviewer's frame instead of 300 s")]
        for suffix, label in variants:
            for metric, unit in (("n_clusters", "clusters"),
                                 ("n_clusters_95pct_time", "clusters"),
                                 ("usable_pair_frames", "pair frames")):
                c.add("Q1", f"{name}: {label}, tau = 17 frames, 20 trials", metric,
                      one(runs, f"{base}_{suffix}", metric), unit, ALL12, 4, 12)
        per = runs[runs.id.str.match(rf"{base}_trial")]
        for _, r in per.iterrows():
            c.add("Q1", f"{name}: one trial only ({r.id.split('trial')[-1]}), tau = 17 frames, "
                  "20 trials", "n_clusters", float(r.n_clusters), "clusters", "one trial", 1,
                  int(r.n_recordings))
        ts = runs.loc[runs.id == f"{base}_t500"]
        if len(ts) and "slowest_timescale_below_600s" in ts:
            c.add("Q1", f"{name}: slowest implied time scale below 600 s at tau = 17 frames",
                  "implied_timescale", float(ts.slowest_timescale_below_600s.iloc[0]), "s",
                  ALL12, 4, 12, "values above 600 s are disconnected components")


def q2(c: Claims, pca, bend, dz):
    pooled = pca[pca.recording == "pooled"]
    per = pca[(pca.recording != "pooled") & (pca.version == "sg") & (pca.frame_set == "own")]
    for pt, name in PT.items():
        for sub in SUBSETS:
            g = pooled[(pooled.pair_type == pt) & (pooled.version == "sg")
                       & (pooled.frame_set == "common") & (pooled.subset == sub)]
            if g.empty:
                continue
            r = g.iloc[0]
            what = f"{name}, {sub} frames, pooled"
            for metric, unit in (("pc1_var_frac", "fraction"), ("pc2_var_frac", "fraction"),
                                 ("pc1_on_vertical", "squared projection"),
                                 ("pc1_on_horizontal", "squared projection"),
                                 ("pc2_on_horizontal", "squared projection"),
                                 ("var_dz_mm2", "mm^2"), ("var_dxy_mm2", "mm^2"),
                                 ("second_moment_dz_mm2", "mm^2"),
                                 ("second_moment_per_horizontal_axis_mm2", "mm^2"),
                                 ("last6_var_frac", "fraction"), ("n_frames", "pair frames")):
                c.add("Q2", f"PCA of the 14-D configuration: {what}", metric, float(r[metric]),
                      unit, ALL12, 4, 12, "smoothed poses, frames common to four pose versions")
            h = per[(per.pair_type == pt) & (per.subset == sub)]
            c.add("Q2", f"Recordings in which PC1 is the vertical direction: {name}, {sub}",
                  "n_recordings_pc1_vertical", int((h.pc1_on_vertical > 0.5).sum()),
                  "recordings", ALL12, 4, len(h), "squared projection > 0.5; per recording")
            c.add("Q2", f"Recordings in which PC1 is the horizontal direction: {name}, {sub}",
                  "n_recordings_pc1_horizontal", int((h.pc1_on_horizontal > 0.5).sum()),
                  "recordings", ALL12, 4, len(h), "squared projection > 0.5; per recording")
        for sub in ("all", "D<40mm", "D<20mm"):
            g = pooled[(pooled.pair_type == pt) & (pooled.frame_set == "common")
                       & (pooled.subset == sub)]
            if len(g) == 4:
                c.add("Q2", f"Largest difference in PC1 variance share between the four pose "
                      f"versions on identical frames: {name}, {sub}",
                      "max_abs_difference_pc1_var_frac",
                      float(g.pc1_var_frac.max() - g.pc1_var_frac.min()), "fraction", ALL12, 4,
                      12, "sg, raw, review package before and after its fill")
                c.add("Q2", f"Largest difference in the last-six-PC variance share between the "
                      f"four pose versions on identical frames: {name}, {sub}",
                      "max_abs_difference_last6_var_frac",
                      float(g.last6_var_frac.max() - g.last6_var_frac.min()), "fraction", ALL12,
                      4, 12)
            own = pooled[(pooled.pair_type == pt) & (pooled.frame_set == "own")
                         & (pooled.subset == sub)].set_index("version")
            if {"rd_tri", "rd_fill"} <= set(own.index):
                c.add("Q2", f"PC1 variance share before and after the review package's fill, "
                      f"each on its own frames: {name}, {sub}", "pc1_var_frac_after_minus_before",
                      float(own.pc1_var_frac["rd_fill"] - own.pc1_var_frac["rd_tri"]),
                      "fraction", ALL12, 4, 12)
                c.add("Q2", f"Pair frames added by the fill: {name}, {sub}",
                      "n_frames_after_minus_before",
                      int(own.n_frames["rd_fill"] - own.n_frames["rd_tri"]), "pair frames",
                      ALL12, 4, 12)
    if bend is not None:
        b = bend[bend.version == "rd_fill"]
        for fs, label in (("own:filled", "filled"), ("own:measured", "measured")):
            g = b[b.frame_set == fs]
            w = g.n_frames.to_numpy(float)
            if w.sum() > 0:
                c.add("Q2", f"Fish-frames with a {label} node in the review package",
                      "n_fish_frames", int(w.sum()), "fish frames", ALL12, 4, 12)
                for metric, unit in (("bend_sd_deg", "degrees"), ("lateral_tail_var_mm2", "mm^2"),
                                     ("vertical_tail_var_mm2", "mm^2")):
                    c.add("Q2", f"Body bend on {label} frames (frame-weighted mean over fish)",
                          metric, float(np.average(g[metric].fillna(0), weights=w)), unit,
                          ALL12, 4, 12)
    if dz is not None:
        frac = dz.var_dz_slow60s_mm2 / dz.var_dz_mm2
        c.add("Q2", "Share of var(dz) carried by its 60 s running mean (median over pairs)",
              "slow_fraction_of_var_dz", float(frac.median()), "fraction", ALL12, 4, 12,
              f"range {frac.min():.3f}-{frac.max():.3f} over {len(frac)} pairs")


def q3(c: Claims, runs):
    q = runs[runs.id.str.startswith("q3_")]
    for pt, name in PT.items():
        g = q[q.pair_type == pt]
        for (grid, lim), h in g.groupby(["grid", "d_limit_mm"], dropna=False):
            cond = f"{name}: grid {grid}, D limit {'none' if pd.isna(lim) else f'{lim:g} mm'}"
            for null, frac, label in (("none", 1.0, "all data"),
                                      ("none", 0.125, "one eighth of the data"),
                                      ("partner_shift", 1.0, "all data, null N2")):
                s = h[(h.null == null) & np.isclose(h.fraction, frac)]
                if s.empty:
                    continue
                for metric in ("n_clusters", "n_clusters_95pct_time", "effective_clusters",
                               "median_transitions_per_state"):
                    c.add("Q3", f"{cond}, {label}", metric, float(s[metric].mean()),
                          "clusters" if "cluster" in metric else "transitions", ALL12, 4, 12,
                          f"mean of {len(s)} run(s); tau = 17 frames, 20 trials")


def h3(c: Claims, summary):
    s = summary[summary.scope == "all"]
    for _, r in s.iterrows():
        what = (f"{PT[r.pair_type]} partition {r.partition}, "
                f"{'quick-circle' if r.group == 'qc' else 'attack'} type")
        for metric, unit in (
            ("n_positive_frames", "frames"), ("base_rate", "fraction"),
            ("max_purity", "fraction"), ("max_purity_cluster_frames", "frames"),
            ("max_purity_cluster_share_of_behaviour", "fraction"),
            ("n_clusters_for_50pct_behaviour", "clusters"), ("purity_of_50pct_set", "fraction"),
            ("n_clusters_for_90pct_behaviour", "clusters"), ("purity_of_90pct_set", "fraction"),
            ("behaviour_share_in_purity_ge_0.5", "fraction"),
            ("n_clusters_purity_ge_0.5", "clusters"),
            ("behaviour_share_in_purity_ge_0.2", "fraction"),
            ("n_clusters_95pct_time", "clusters"), ("n_clusters_95pct_time_D_lt_50mm", "clusters"),
            ("n_clusters_95pct_behaviour", "clusters"),
        ):
            if metric in r and pd.notna(r[metric]):
                c.add("Q4/H3", f"Annotated frames over clusters: {what}", metric,
                      float(r[metric]), unit, f"{int(r.n_recordings)} annotated recordings",
                      int(r.n_trials), int(r.n_recordings),
                      "clusters with >= 500 frames for purity")


MAIN_METRICS = (("mean_ap", "average precision"), ("mean_chance", "fraction"),
                ("n_bouts_original", "bouts"), ("n_bouts_evaluable", "bouts"),
                ("n_bouts_detected", "bouts"), ("n_bouts_detected_no_smoothing", "bouts"),
                ("recall_evaluable", "fraction"), ("recall_original", "fraction"),
                ("false_per_pair_minute", "per pair-minute"),
                ("false_per_pair_minute_no_smoothing", "per pair-minute"))
SHORT_METRICS = (("mean_ap", "average precision"), ("n_bouts_evaluable", "bouts"),
                 ("n_bouts_detected", "bouts"), ("false_per_pair_minute", "per pair-minute"))


def detection(c: Claims, bt, question, group, pair_set, models, tasks, label,
              metrics=MAIN_METRICS):
    d = bt[(bt.group == group) & (bt.pair_set == pair_set) & (bt.split == "test")
           & bt.task.isin(tasks)]
    for _, r in d[d.model.isin(models)].iterrows():
        what = f"{label}: {r.model}, trained on {r.train}, tested on {r.trial} ({r.fish})"
        note = (f"{pair_set} pairs; selection {r.threshold_source}; "
                f"{int(r.n_bouts_evaluable)} evaluable of {int(r.n_bouts_original)} bouts; "
                f"{r.vocabulary}")
        for metric, unit in metrics:
            c.add(question, what, metric, float(r[metric]), unit, r.task, 1,
                  int(r.n_recordings), note)


def h5(c: Claims, agg, wide, n_rec):
    d = agg[(agg.split == "test") & (agg.pair_set == "ALL")]
    for _, r in d.iterrows():
        what = (f"Attack type, {r.arm}, {r.setting} (steps {int(r.mlp_steps)}, window "
                f"{r.smooth_window_s:g} s), tested on {r.trial} ({r.fish})")
        for metric, unit in (("mean_ap", "average precision"), ("n_bouts_detected", "bouts"),
                             ("recall_evaluable", "fraction"),
                             ("false_per_pair_minute", "per pair-minute")):
            c.add("Q5/H5", what, metric, float(r[metric]), unit, f"{r.task} [ALL pairs]", 1,
                  n_rec.get((r.task, r.trial), 0),
                  f"{int(r.n_bouts_evaluable)} evaluable of {int(r.n_bouts_original)} bouts")
    w = wide[(wide.split == "test") & (wide.pair_set == "ALL")]
    for _, r in w.iterrows():
        for metric in ("mean_ap", "n_bouts_detected"):
            for kind in ("interaction", "both_minus_base"):
                col = f"{metric}__{kind}"
                if col in r and pd.notna(r[col]):
                    c.add("Q5/H5", f"Attack type, {kind.replace('_', ' ')} of the four arms, "
                          f"{r.setting}, tested on {r.trial} ({r.fish})", col, float(r[col]),
                          "difference", f"{r.task} [ALL pairs]", 1,
                          n_rec.get((r.task, r.trial), 0),
                          "interaction = (both - order) - (third - base)")


def retention(c: Claims, ret):
    d = ret[(ret.pair_type != "no_pair") & ret.group.isin(["qc", "attack"])]
    for role, label in (("train", "training recordings of split J"),
                        ("test", "test recordings of split J"),
                        ("holdout", "partially reviewed holdout K_2_1")):
        for group in ("qc", "attack"):
            g = d[(d.role == role) & (d.group == group)]
            if group == "qc":
                g = g[g.pair_type == "FM"]
            if g.empty:
                continue
            name = "quick-circle type (female-male)" if group == "qc" else "attack type"
            for metric in ("n_original", "n_in_window", "n_evaluable", "lost_identity_unusable",
                           "lost_before_300s", "lost_pose_incomplete"):
                c.add("retention", f"Original bouts kept for evaluation: {name}, {label}", metric,
                      int(g[metric].sum()), "bouts", label, g.trial.nunique(),
                      g.recording.nunique())
            c.add("retention", f"Original bouts kept for evaluation: {name}, {label}",
                  "retention", float(g.n_evaluable.sum() / g.n_original.sum()), "fraction", label,
                  g.trial.nunique(), g.recording.nunique(), "evaluable / original")


def identity_free(c: Claims, idf):
    d = idf[idf.smooth_window_s == 0.0]
    for (group, fs), g in d.groupby(["group", "frame_set"]):
        name = "quick-circle type" if group == "qc" else "attack type"
        label = {"A_all": "all frames", "B_named": "frames with all fish named",
                 "C_unnamed": "frames the review left unnamed"}[fs]
        pos, n = g.n_positive_frames.sum(), g.n_usable_frames.sum()
        c.add("identity-free", f"Tank-level share of frames inside a {name} bout: {label}",
              "positive_fraction", float(pos / n), "fraction", "nine annotated recordings", 3,
              g.recording.nunique(), f"{int(pos)} of {int(n)} frames")
        c.add("identity-free", f"AP of minus the closest slot distance for {name}: {label}",
              "mean_ap", float(g.ap.mean()), "average precision", "nine annotated recordings", 3,
              int(g.ap.notna().sum()), "mean over recordings with positives; no smoothing")
        c.add("identity-free", f"Share of all {name} frames that lie in: {label}",
              "share_of_positive_frames",
              float(pos / d[(d.group == group) & (d.frame_set == "A_all")]
                    .n_positive_frames.sum()), "fraction", "nine annotated recordings", 3,
              g.recording.nunique())


def holdout(c: Claims, hp):
    hp = hp[(hp.split == "test")
            & (((hp.group == "qc") & (hp.pair_set == "FM"))
               | ((hp.group == "attack") & (hp.pair_set == "ALL")))]
    for _, r in hp.iterrows():
        what = (f"Holdout K_2_1 (partial review), {r.group}, {r.model}, trained on {r.train}, "
                f"{r.pair_set} pairs")
        for metric in ("n_bouts_annotated", "n_bouts_evaluable", "n_bouts_detected",
                       "n_bouts_detected_no_smoothing", "n_false_intervals"):
            c.add("holdout", what, metric, int(r[metric]), "count", r.task, 1, 1,
                  f"{r.pair_minutes:.1f} pair-minutes usable; counts only, no rate claimed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    tables = args.results / "tables"
    c = Claims()
    with provenance("bc_claims", args.results, name="bc_claims") as rec:
        rec.params_from(args)
        rec.input("script", Path(__file__), sha256=bc.sha256(Path(__file__)))
        for path in sorted(tables.glob("*.csv")):
            rec.input(f"table:{path.stem}", path, sha256=bc.sha256(path))
        runs = read(tables, "infomap_runs")
        if runs is not None:
            q1(c, runs, read(tables, "tau_rule"))
            q3(c, runs)
        pca = read(tables, "pca12__pca")
        if pca is not None:
            q2(c, pca, read(tables, "pca12__bend"), read(tables, "pca12__dz_components"))
        for name in ("cluster_behaviour__summary", "cluster_behaviour_taustar__summary",
                     "cluster_behaviour_state6__summary"):
            summary = read(tables, name)
            if summary is not None:
                h3(c, summary)
        bt = read(tables, "detection_by_trial")
        if bt is not None:
            main_qc = ["J_qc", "LOTO_K_1_qc", "LOTO_P_1_qc", "LOTO_E_1_qc"]
            main_at = [t.replace("_qc", "_attack") for t in main_qc]
            detection(c, bt, "Q4/H4", "qc", "FM", QC_MODELS, main_qc, "Quick-circle type")
            detection(c, bt, "Q5", "attack", "ALL", ATTACK_MODELS, main_at, "Attack type")
            for ps in ("MM", "FM"):
                detection(c, bt, "Q5 (pair breakdown)", "attack", ps,
                          ["dist", "state6", "mlp:six", "mlp:six+third+order"], main_at,
                          "Attack type", SHORT_METRICS)
            other = sorted(set(bt.task) - set(main_qc) - set(main_at))
            detection(c, bt, "Q6 (secondary)", "qc", "FM", QC_MODELS,
                      [t for t in other if "_qc" in t], "Quick-circle type", SHORT_METRICS)
            detection(c, bt, "Q6 (secondary)", "attack", "ALL", ATTACK_MODELS,
                      [t for t in other if "_attack" in t], "Attack type", SHORT_METRICS)
        agg, wide = read(tables, "h5_four_arms_by_trial"), read(tables, "h5_four_arms_contrasts")
        if agg is not None and wide is not None and bt is not None:
            n_rec = {(r.task, r.trial): int(r.n_recordings)
                     for r in bt[bt.split == "test"].itertuples()}
            h5(c, agg, wide, n_rec)
        ret = read(tables, "bout_retention")
        if ret is not None:
            retention(c, ret)
        idf = read(tables, "identity_free_J")
        if idf is not None:
            identity_free(c, idf)
        hp = read(tables, "holdout_primary")
        if hp is not None:
            holdout(c, hp)
        out = args.results / "claims.csv"
        pd.DataFrame(c.rows).to_csv(out, index=False)
        rec.output("claims", out)
    print(len(c.rows), "claims")


if __name__ == "__main__":
    main()
