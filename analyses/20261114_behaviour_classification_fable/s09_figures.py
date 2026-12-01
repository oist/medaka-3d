"""Reporting: figures from the tables of ``s08_tables.py`` (one claim per figure).

Every figure reads only CSV tables under ``--results``/tables and is written
to ``--results``/figures as PNG. Titles state what the figure shows; numbers
and their caveats are in ``claims.csv`` and README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import bc_common as bc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medaka3d.provenance import provenance

# Categorical colours in fixed order; neutral inks for text and axes.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, BASE, SURFACE = (
    "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb",
)
PAIR_LABEL = {"FM": "female-male pairs", "MM": "male-male pair", "ALL": "all three pairs"}
MODEL_LABEL = {
    "dist": "distance", "state3": "3-var state", "clust3": "3-var clusters",
    "state6": "6-var state", "clust6": "6-var clusters", "mlp:six": "6-var network",
    "mlp:six+third": "+ third fish", "mlp:six+order": "+ temporal order",
    "mlp:six+third+order": "+ both", "mlp:six+third+order+order_third": "+ both + joint",
}
SUBSETS = ["all", "D<100mm", "D<60mm", "D<40mm", "D<20mm"]
TRIALS = ["K_1", "P_1", "E_1"]


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASE, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2.0,
        "lines.markersize": 6, "figure.dpi": 150, "savefig.dpi": 200,
    })


def finish(fig, path: Path, title: str, note: str | None = None):
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    if note:
        fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=7.5, color=INK2, wrap=True)
    top = 0.86 if fig.legends else 0.94
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, top))
    fig.savefig(path)
    plt.close(fig)
    return path


def read(tables: Path, name: str) -> pd.DataFrame | None:
    path = tables / f"{name}.csv"
    return pd.read_csv(path) if path.is_file() else None


# ----------------------------------------------------------------------------
# Q1
# ----------------------------------------------------------------------------


def fig_q1_tau(runs, out):
    sweep = runs[runs.id.str.match(r"q1_(FM|MM)_tau\d+_t20$")]
    shift = runs[runs.id.str.contains("_shift_s") & runs.id.str.startswith("q1_")]
    made = []
    specs = [
        ("n_clusters", "Infomap clusters", "q1_cluster_count_vs_tau",
         "Q1. Cluster count against the transition lag: far above the paper's 56 at 0.1 s", True),
        ("largest_cluster_time_fraction", "largest cluster's share of time",
         "q1_largest_cluster_vs_tau",
         "Q1. Largest cluster's share of time against the transition lag", False),
    ]
    for col, ylabel, stem, title, logy in specs:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, pt in zip(axes, ("FM", "MM"), strict=True):
            g = sweep[sweep.pair_type == pt].sort_values("tau_s")
            ax.plot(g.tau_s, g[col], "-o", color=C[0], label="data (20 Infomap trials)")
            s = shift[shift.pair_type == pt].groupby("tau_s")[col].agg(["mean", "min", "max"])
            ax.errorbar(s.index, s["mean"], yerr=[s["mean"] - s["min"], s["max"] - s["mean"]],
                        fmt="s", color=C[1], capsize=3, label="partner shifted >= 60 s (3 seeds)")
            ax.axvline(17 / 166.0, color=MUTED, lw=1, ls=":")
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
                ax.axhline(56, color=MUTED, lw=1, ls="--")
                ax.text(g.tau_s.max(), 56, "paper: 56", ha="right", va="bottom", color=INK2,
                        fontsize=8)
            ax.set_title(PAIR_LABEL[pt])
            ax.set_xlabel("transition lag tau (s); dotted: 0.102 s")
        axes[0].set_ylabel(ylabel)
        axes[1].legend(loc="best", fontsize=8)
        made.append(finish(fig, out / f"{stem}.png", title,
                           "Paper state (20 x 20 x 20), twelve recordings of four trials."))
    return made


def fig_q1_nulls(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    cols = [("n_clusters", "Infomap clusters"),
            ("retention_excess", "retention above chance"),
            ("codelength_bits", "Infomap code length (bits)")]
    kinds = [("data", C[0]), ("partner shifted", C[1]), ("time permuted", C[2])]
    for ax, (col, label) in zip(axes, cols, strict=True):
        for k, pt in enumerate(("FM", "MM")):
            base = f"q1_{pt}_tau017"
            vals = [
                runs.loc[runs.id == f"{base}_t20", col].mean(),
                runs.loc[runs.id.str.startswith(f"{base}_shift_s"), col].mean(),
                runs.loc[runs.id.str.startswith(f"{base}_permute_s"), col].mean(),
            ]
            for j, ((name, colour), v) in enumerate(zip(kinds, vals, strict=True)):
                ax.bar(k + (j - 1) * 0.26, v, width=0.24, color=colour,
                       label=name if k == 0 else None)
                text = "0" if abs(v) < 1e-3 else f"{v:.3g}"
                ax.text(k + (j - 1) * 0.26, v, text, ha="center", va="bottom", fontsize=7.5,
                        color=INK2)
        ax.set_xticks([0, 1], ["female-male", "male-male"])
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=8,
               bbox_to_anchor=(0.99, 0.92))
    return [finish(fig, out / "q1_structure_vs_nulls.png",
                   "Q1/H2. The partition against two nulls at tau = 0.102 s",
                   "20 Infomap trials each; nulls are means of three seeds. Partner shift keeps "
                   "each fish's own motion and removes the interaction; time permutation removes "
                   "all dynamics.")]


# ----------------------------------------------------------------------------
# Q2
# ----------------------------------------------------------------------------


def fig_q2(pca, out):
    made = []
    p = pca[(pca.recording == "pooled") & (pca.frame_set == "common")]
    sg = p[p.version == "sg"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, pt in zip(axes, ("FM", "MM"), strict=True):
        g = sg[sg.pair_type == pt].set_index("subset").reindex(SUBSETS)
        x = np.arange(len(SUBSETS))
        ax.plot(x, g.pc1_on_vertical, "-o", color=C[0], label="PC1 on the vertical direction")
        ax.plot(x, g.pc2_on_horizontal, "-s", color=C[1], label="PC2 on the horizontal direction")
        ax.set_xticks(x, SUBSETS)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(PAIR_LABEL[pt])
        ax.set_xlabel("frames used (pectoral distance)")
    axes[0].set_ylabel("squared projection (1 = that direction)")
    axes[1].legend(fontsize=8, loc="lower left")
    made.append(finish(fig, out / "q2_pc_alignment_by_distance.png",
                       "Q2/H1. PC1 is the height difference down to D < 40 mm; below 20 mm it is "
                       "neither direction",
                       "14-D co-rotating representation, twelve recordings pooled, smoothed "
                       "poses on the frames common to all four pose versions."))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, pt in zip(axes, ("FM", "MM"), strict=True):
        g = sg[sg.pair_type == pt].set_index("subset").reindex(SUBSETS)
        x = np.arange(len(SUBSETS))
        ax.plot(x, g.var_dz_mm2 / g.var_dxy_mm2, "-o", color=C[0],
                label="variance: var(dz) / var(dxy)")
        ax.plot(x, g.second_moment_dz_mm2 / g.second_moment_per_horizontal_axis_mm2, "-s",
                color=C[1], label="second moment per axis: E[dz^2] / (E[dx^2+dy^2]/2)")
        ax.axhline(1.0, color=MUTED, lw=1, ls="--")
        ax.set_xticks(x, SUBSETS)
        ax.set_yscale("log")
        ax.set_title(PAIR_LABEL[pt])
        ax.set_xlabel("frames used (pectoral distance)")
    axes[0].set_ylabel("vertical / horizontal (log scale)")
    axes[1].legend(fontsize=8)
    made.append(finish(fig, out / "q2_vertical_vs_horizontal_spread.png",
                       "Q2/H1. Vertical against horizontal separation: variance and second "
                       "moment per axis",
                       "dz is signed (its variance is its full spread); dxy is a non-negative "
                       "length (its variance excludes its mean). Dashed: equal."))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    names = {"sg": "this analysis, smoothed", "raw": "this analysis, triangulated only",
             "rd_tri": "review package before fill", "rd_fill": "review package after fill"}
    for ax, pt in zip(axes, ("FM", "MM"), strict=True):
        for k, (v, label) in enumerate(names.items()):
            g = p[(p.version == v) & (p.pair_type == pt) & (p.subset == "D<40mm")]
            if g.empty:
                continue
            frac = g[[f"pc{i}_var_frac" for i in range(1, 15)]].to_numpy().ravel()
            ax.plot(np.arange(1, 15), frac, "-o", color=C[k], label=label, ms=4)
        ax.set_yscale("log")
        ax.set_title(PAIR_LABEL[pt])
        ax.set_xlabel("principal component")
    axes[0].set_ylabel("share of variance (log scale)")
    axes[1].legend(fontsize=8)
    made.append(finish(fig, out / "q2_spectrum_by_pose_version.png",
                       "Q2. On identical frames the four pose versions give the same spectrum "
                       "(D < 40 mm)",
                       "Frames common to all four versions, twelve recordings pooled."))
    return made


# ----------------------------------------------------------------------------
# Q3
# ----------------------------------------------------------------------------


def fig_q3(runs, out):
    q3 = runs[runs.id.str.startswith("q3_") & (runs.null == "none")].copy()
    q3["range"] = np.where(q3.grid.str.endswith("@50mm"), "D rescaled to 0-50 mm",
                           q3.d_limit_mm.map({100.0: "D < 100 mm", 50.0: "D < 50 mm"}).fillna(
                               "D < 200 mm (paper)"))
    q3["bins"] = q3.grid.str.split("x").str[0].astype(int)
    made = []
    ranges = ["D < 200 mm (paper)", "D < 100 mm", "D < 50 mm", "D rescaled to 0-50 mm"]
    for pt in ("FM", "MM"):
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharey=True)
        for ax, rng in zip(axes, ranges, strict=True):
            g = q3[(q3.pair_type == pt) & (q3["range"] == rng)]
            for k, bins in enumerate(sorted(g.bins.unique(), reverse=True)):
                s = g[g.bins == bins].groupby("fraction").n_clusters_95pct_time.agg(
                    ["mean", "min", "max"])
                ax.errorbar(s.index, s["mean"], yerr=[s["mean"] - s["min"], s["max"] - s["mean"]],
                            fmt="-o", color=C[k], capsize=2, label=f"{bins} bins per variable")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks([0.125, 0.25, 0.5, 1.0], ["1/8", "1/4", "1/2", "all"])
            ax.set_title(rng)
            ax.set_xlabel("share of the data")
        axes[0].set_ylabel("clusters covering 95% of time")
        axes[0].legend(fontsize=8)
        made.append(finish(fig, out / f"q3_fragmentation_{pt}.png",
                           f"Q3. What moves the cluster count: data amount, distance range, grid "
                           f"({PAIR_LABEL[pt]})",
                           "tau = 0.102 s, 20 Infomap trials; thinned data: three random draws "
                           "of 10 s blocks (bars: range)."))
    return made


# ----------------------------------------------------------------------------
# H3
# ----------------------------------------------------------------------------


def fig_h3(clusters, out, pattern=r"q1_(FM|MM)_tau017_t500$", stem="h3_cluster_purity",
           title="H3. No paper-state cluster consists mostly of one annotated behaviour",
           note="One dot per Infomap cluster (paper state, tau = 0.102 s, 500 trials), "
                "nine annotated recordings. Dashed: half of the cluster's frames."):
    made = []
    want = [("FM", "qc", "quick-circle type, female-male partition"),
            ("MM", "attack", "attack type, male-male partition")]
    main = clusters[clusters.partition.str.match(pattern)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (pt, group, panel) in zip(axes, want, strict=True):
        g = main[(main.pair_type == pt) & (main.group == group)]
        purity = g.n_positive_frames / g.n_frames
        ax.scatter(g.n_frames, purity, s=14, color=C[0], alpha=0.7, linewidths=0)
        ax.axhline(0.5, color=MUTED, lw=1, ls="--")
        ax.axvline(500, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_title(panel)
        ax.set_xlabel("frames in the cluster (dotted: 500)")
    axes[0].set_ylabel("share of the cluster's frames inside a bout")
    made.append(finish(fig, out / f"{stem}.png", title, note))
    return made


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------


def bars_by_model(ax, g, models, value, colour=C[0], fmt="{:.2f}"):
    x = np.arange(len(models))
    vals = [g.loc[g.model == m, value].mean() if (g.model == m).any() else np.nan for m in models]
    ax.bar(x, vals, width=0.7, color=colour)
    for xi, v in zip(x, vals, strict=True):
        if np.isfinite(v):
            ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [MODEL_LABEL[m] for m in models], rotation=35, ha="right")
    ax.grid(axis="x", visible=False)


def fig_detection_models(bt, out, group, pair_set, models, stem, title):
    """Leave-one-trial-out: one panel per held-out trial, recall and AP in two figures."""
    made = []
    d = bt[(bt.task.str.startswith("LOTO_")) & (bt.group == group) & (bt.pair_set == pair_set)
           & (bt.split == "test")]
    for value, ylabel, suffix in (("recall_evaluable", "evaluable bouts detected", "recall"),
                                  ("mean_ap", "average precision (mean over recordings)", "ap")):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
        for ax, trial in zip(axes, TRIALS, strict=True):
            g = d[d.trial == trial]
            bars_by_model(ax, g, models, value)
            if not g.empty:
                n_ev, n_or = int(g.n_bouts_evaluable.max()), int(g.n_bouts_original.max())
                extra = f"{n_ev} evaluable of {n_or} bouts"
                if value == "mean_ap":
                    extra = f"chance {g.mean_chance.mean():.4f}"
                ax.set_title(f"held out: {trial} ({extra})")
        axes[0].set_ylabel(ylabel)
        note = ("Trained on the other two trials (six recordings); settings chosen across "
                "training trials; threshold at 0.5 false intervals per pair-minute on the "
                "training side. " + PAIR_LABEL[pair_set] + ".")
        made.append(finish(fig, out / f"{stem}_{suffix}.png", title, note))
    return made


def fig_h5(h5, out):
    made = []
    arms = ["A0 base", "A1 +third", "A2 +order", "A3 +both"]
    d = h5[h5.task.str.startswith("LOTO_") & (h5.pair_set == "ALL") & (h5.split == "test")]
    for setting, label in (("matched_primary", "common setting chosen on the training side"),
                           ("matched_no_smoothing_1000", "no score smoothing, 1000 steps")):
        for value, ylabel, suffix in (("recall_evaluable", "evaluable bouts detected", "recall"),
                                      ("mean_ap", "average precision", "ap")):
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
            for ax, trial in zip(axes, TRIALS, strict=True):
                g = d[(d.trial == trial) & (d.setting == setting)].set_index("arm").reindex(arms)
                x = np.arange(4)
                ax.bar(x, g[value], width=0.7, color=[C[0], C[1], C[2], C[3]])
                for xi, v in zip(x, g[value], strict=True):
                    if np.isfinite(v):
                        ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5,
                                color=INK2)
                ax.set_xticks(x, ["six variables", "+ third fish", "+ temporal order", "+ both"],
                              rotation=30, ha="right")
                ax.grid(axis="x", visible=False)
                n_ev = g.n_bouts_evaluable.max()
                ax.set_title(f"held out: {trial} ({int(n_ev) if np.isfinite(n_ev) else 0} "
                             "evaluable bouts)")
            axes[0].set_ylabel(ylabel)
            tag = "matched" if setting == "matched_primary" else "no_smoothing"
            made.append(finish(
                fig, out / f"h5_attack_four_arms_{tag}_{suffix}.png",
                f"H5. Attack-type bouts, four arms at identical settings ({label})",
                "Same training frames, negatives, seeds, training length and smoothing window "
                "for all four arms; all three pairs; leave one trial out."))
    return made


def fig_h6(bt, out):
    made = []
    picks = {"qc": ("FM", ["dist", "state6", "mlp:six"]),
             "attack": ("ALL", ["dist", "state6", "mlp:six", "mlp:six+third+order"])}
    d = bt[(bt.task.isin(["J_qc", "J_attack"])) & (bt.split == "test")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (group, (ps, models)) in zip(axes, picks.items(), strict=True):
        g = d[(d.group == group) & (d.pair_set == ps)]
        x = np.arange(len(models))
        for k, trial in enumerate(TRIALS):
            t = g[g.trial == trial]
            vals = [t.loc[t.model == m, "recall_evaluable"].mean() for m in models]
            fish = t.fish.iloc[0] if len(t) else ""
            ax.bar(x + (k - 1) * 0.27, vals, width=0.25, color=C[k], label=f"{trial} ({fish})")
            for xi, v in zip(x + (k - 1) * 0.27, vals, strict=True):
                if np.isfinite(v):
                    ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(x, [MODEL_LABEL[m] for m in models], rotation=25, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_title("quick-circle type" if group == "qc" else "attack type")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("evaluable bouts detected")
    made.append(finish(fig, out / "h6_training_fish_vs_unseen_fish.png",
                       "H6. Split J: recordings of the training fish against fish never seen",
                       "Trained on K_1_1, K_1_2, P_1_1, P_1_2. K_1 and P_1 bars: day 3 of the "
                       "training fish; E_1: three recordings of other fish."))
    return made


def fig_retention(ret, out):
    made = []
    reasons = [("n_evaluable", "evaluable", C[0]),
               ("lost_identity_unusable", "identity unusable", C[1]),
               ("lost_before_300s", "before 300 s", C[2]),
               ("lost_pose_incomplete", "pose incomplete", C[3]),
               ("lost_pose_marked_bad", "pose marked bad", C[4]),
               ("lost_position_missing", "position missing", C[5])]
    d = ret[(ret.role != "unsupervised_only") & (ret.pair_type != "no_pair")]
    # Evaluated pairs only: quick-circle type on female-male pairs, attack type on all.
    d = d[(d.group == "attack") | ((d.group == "qc") & (d.pair_type == "FM"))]
    order = list(dict.fromkeys(ret.loc[ret.role != "unsupervised_only", "recording"]))
    names = [f"{n} (partial review)" if n.startswith("K_2") else n for n in order]
    d = d.groupby(["recording", "group"])[[r[0] for r in reasons] + ["n_original"]].sum()
    reasons = [r for r in reasons if d[r[0]].sum() > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, group in zip(axes, ("qc", "attack"), strict=True):
        g = d.xs(group, level="group").reindex(order, fill_value=0)
        y = np.arange(len(g))
        left = np.zeros(len(g))
        for col, label, colour in reasons:
            ax.barh(y, g[col], left=left, color=colour, label=label, height=0.7,
                    edgecolor=SURFACE, linewidth=1)
            left += g[col].to_numpy()
        for yi, (n_ev, n_or) in enumerate(zip(g.n_evaluable, g.n_original, strict=True)):
            ax.text(n_or, yi, f" {n_ev}/{n_or}", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y, names)
        ax.grid(axis="y", visible=False)
        ax.set_title("quick-circle type (female-male pairs)" if group == "qc"
                     else "attack type (all pairs)")
        ax.set_xlabel("annotated bouts")
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, loc="lower right")
    made.append(finish(fig, out / "bout_retention.png",
                       "Retention of the original bouts: evaluable bouts and why the others "
                       "are lost",
                       "Bouts with at least one usable frame are evaluable; a lost bout is "
                       "assigned its main reason. Labels: evaluable / original."))
    return made


def fig_smoothing(bt, out):
    d = bt[bt.task.str.startswith("LOTO_") & (bt.split == "test")]
    made = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    picks = {"qc": ("FM", ["dist", "state3", "clust3", "state6", "clust6", "mlp:six"]),
             "attack": ("ALL", ["dist", "state6", "mlp:six", "mlp:six+third", "mlp:six+order",
                                "mlp:six+third+order"])}
    for ax, (group, (ps, models)) in zip(axes, picks.items(), strict=True):
        g = d[(d.group == group) & (d.pair_set == ps)].groupby("model")[
            ["n_bouts_detected", "n_bouts_detected_no_smoothing", "n_bouts_evaluable"]].sum()
        g = g.reindex(models)
        x = np.arange(len(models))
        ax.bar(x - 0.2, g.n_bouts_detected / g.n_bouts_evaluable, width=0.38, color=C[0],
               label="selected smoothing window")
        ax.bar(x + 0.2, g.n_bouts_detected_no_smoothing / g.n_bouts_evaluable, width=0.38,
               color=C[1], label="no smoothing")
        ax.set_xticks(x, [MODEL_LABEL[m] for m in models], rotation=30, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_title("quick-circle type" if group == "qc" else "attack type")
    axes[0].set_ylabel("evaluable bouts detected")
    axes[1].legend(fontsize=8)
    made.append(finish(fig, out / "smoothing_selected_vs_none.png",
                       "Without score smoothing no quick-circle bout is detected; attack "
                       "detection changes little",
                       "Leave one trial out, three held-out trials pooled; each bar uses its own "
                       "training-side threshold at 0.5 false intervals per pair-minute."))
    return made


def fig_fish_vocabulary(bt, out):
    made = []
    d = bt[bt.task.isin(["Konly_qc", "Ponly_qc", "Konly_attack", "Ponly_attack"])
           & (bt.split == "test")]
    picks = {"qc": ("FM", "mlp:six"), "attack": ("ALL", "mlp:six")}
    kinds = {"same fish, same vocabulary": C[0], "other fish, same vocabulary": C[1],
             "other fish, other vocabulary": C[2]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (group, (ps, model)) in zip(axes, picks.items(), strict=True):
        g = d[(d.group == group) & (d.pair_set == ps) & (d.model == model)]
        labels, vals, colours, counts = [], [], [], []
        for task, name in ((f"Konly_{group}", "K_1"), (f"Ponly_{group}", "P_1")):
            for trial in TRIALS:
                t = g[(g.task == task) & (g.trial == trial)]
                if t.empty:
                    continue
                r = t.iloc[0]
                kind = ("same fish, same vocabulary" if r.fish.startswith("training") else
                        ("other fish, same vocabulary" if r.vocabulary.startswith("training")
                         else "other fish, other vocabulary"))
                labels.append(f"train {name} -> test {trial}")
                vals.append(r.recall_evaluable)
                colours.append(kinds[kind])
                counts.append(f" {int(r.n_bouts_detected)}/{int(r.n_bouts_evaluable)}")
        y = np.arange(len(vals))
        ax.barh(y, vals, color=colours, height=0.7)
        for yi, v, text in zip(y, vals, counts, strict=True):
            ax.text(v, yi, text, va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y, labels)
        ax.set_xlim(0, 1.08)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("evaluable bouts detected")
        ax.set_title(("quick-circle type" if group == "qc" else "attack type")
                     + f", {MODEL_LABEL[model]}")
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in kinds.values()]
    fig.legend(handles, list(kinds), loc="upper right", ncol=3, fontsize=8,
               bbox_to_anchor=(0.99, 0.92))
    made.append(finish(fig, out / "fish_and_vocabulary_cells.png",
                       "Fish and annotation vocabulary: the cells that exist",
                       "One trial per cell; no cell has the same fish with the other vocabulary; "
                       "settings chosen inside one trial. Descriptive: fish and vocabulary are "
                       "not separable here."))
    return made


def fig_identity_free(idf, out):
    d = idf[(idf.smooth_window_s == 0.0)]
    g = d.groupby(["group", "frame_set"]).agg(
        ap=("ap", "mean"), chance=("chance", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    sets = ["A_all", "B_named", "C_unnamed"]
    names = ["all frames", "all fish named", "review: unnamed"]
    for ax, group in zip(axes, ("attack", "qc"), strict=True):
        t = g[g.group == group].set_index("frame_set").reindex(sets)
        x = np.arange(3)
        ax.bar(x - 0.2, t.chance, width=0.38, color=C[0], label="share of frames inside a bout")
        ax.bar(x + 0.2, t.ap, width=0.38, color=C[1], label="AP of minus the closest distance")
        for xi, v in zip(np.r_[x - 0.2, x + 0.2], np.r_[t.chance, t.ap], strict=True):
            ax.text(xi, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x, names)
        ax.set_yscale("log")
        ax.grid(axis="x", visible=False)
        ax.set_title("attack type" if group == "attack" else "quick-circle type")
    axes[0].set_ylabel("mean over recordings (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=8,
               bbox_to_anchor=(0.99, 0.92))
    return [finish(fig, out / "identity_free_named_vs_unnamed.png",
                   "Attack-type frames are denser where the review names no fish; "
                   "quick-circle frames are not",
                   "Tank-level distance score that needs no names, nine annotated recordings. "
                   "One score only: not a candidate detector and no statement about other "
                   "detectors.")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    tables, out = args.results / "tables", args.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    style()
    made = []
    with provenance("bc_figures", args.results, name="bc_figures") as rec:
        rec.params_from(args)
        rec.input("script", Path(__file__), sha256=bc.sha256(Path(__file__)))
        for path in sorted(tables.glob("*.csv")):
            rec.input(f"table:{path.stem}", path, sha256=bc.sha256(path))
        runs = read(tables, "infomap_runs")
        if runs is not None:
            made += fig_q1_tau(runs, out) + fig_q1_nulls(runs, out) + fig_q3(runs, out)
        pca = read(tables, "pca12__pca")
        if pca is not None:
            made += fig_q2(pca, out)
        clusters = read(tables, "cluster_behaviour__clusters")
        if clusters is not None:
            made += fig_h3(clusters, out)
        clusters6 = read(tables, "cluster_behaviour_state6__clusters")
        if clusters6 is not None:
            made += fig_h3(
                clusters6, out, pattern=r"state6_", stem="h3_cluster_purity_six_variable_state",
                title="H3. Six-variable state: a few small clusters are mostly quick circle, "
                      "none is mostly attack",
                note="One dot per Infomap cluster of the six-variable state fitted on K_1 + P_1 "
                     "(six recordings, described in sample). Dashed: half of the cluster's "
                     "frames.")
        bt = read(tables, "detection_by_trial")
        if bt is not None:
            qc_models = ["dist", "state3", "clust3", "state6", "clust6", "mlp:six"]
            made += fig_detection_models(
                bt, out, "qc", "FM", qc_models, "h4_quick_circle_models",
                "H4. Quick-circle-type bouts on fish never seen: distance, states, clusters")
            made += fig_detection_models(
                bt, out, "attack", "ALL", [*qc_models, "mlp:six+third+order"],
                "q5_attack_models",
                "Q5. Attack-type bouts on fish never seen: distance, states, clusters, networks")
            made += fig_h6(bt, out) + fig_smoothing(bt, out) + fig_fish_vocabulary(bt, out)
        h5 = read(tables, "h5_four_arms_by_trial")
        if h5 is not None:
            made += fig_h5(h5, out)
        ret = read(tables, "bout_retention")
        if ret is not None:
            made += fig_retention(ret, out)
        idf = read(tables, "identity_free_J")
        if idf is not None:
            made += fig_identity_free(idf, out)
        for path in made:
            rec.output(path.stem, path)
    print("\n".join(p.name for p in made))


if __name__ == "__main__":
    main()
