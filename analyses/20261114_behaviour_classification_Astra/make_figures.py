"""Standalone scientific figures from saved tables; no model fitting or selection."""
# isort: skip_file

from runtime import FIGURES, TABLES, np, pd, provenance, sha, table
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 180,
        "axes.titleweight": "bold",
        "figure.dpi": 110,
    }
)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
manifest = []


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv", dtype={"start": str, "cutoff_mm": str})


def save(fig, name, claim, sources, limitation):
    fig.tight_layout()
    with provenance("astra_figure_" + name, FIGURES) as prov:
        for source in sources:
            path = TABLES / f"{source}.csv"
            prov.input(source, path, sha256=sha(path))
        for extension in ("png", "pdf", "svg"):
            path = FIGURES / f"{name}.{extension}"
            fig.savefig(path, bbox_inches="tight")
            prov.output(extension, path, sha256=sha(path))
    plt.close(fig)
    manifest.append(
        {
            "figure": name,
            "claim": claim,
            "source_tables": "|".join(sources),
            "limitation": limitation,
            "png": f"figures/{name}.png",
        }
    )


def pca_figures():
    data = read("pca_summary")
    selected = data[(data.split == "training") & (data.variant == "raw_available")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    for ax, pair in zip(axes, ("FM", "MM"), strict=True):
        frame = selected[selected.pair_type == pair]
        for pc, column, label, color in (
            (1, "r2_signed_height", "PC1 vs signed height", COLORS[0]),
            (2, "r2_horizontal_distance", "PC2 vs horizontal distance", COLORS[1]),
        ):
            values = (
                frame[frame.pc == pc].set_index("cutoff_mm")[column].reindex(["all", "40", "20"])
            )
            ax.plot(range(3), values, "o-", color=color, label=label)
        ax.set(
            xticks=range(3),
            xticklabels=["All distances", "<= 40 mm", "<= 20 mm"],
            ylim=(-0.03, 1.05),
            title="Female-male" if pair == "FM" else "Male-male",
            xlabel="3D pectoral distance subset",
        )
    axes[0].set_ylabel("Squared correlation with PC score")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.suptitle("The depth/distance PCA interpretation changes at close range", y=1.04)
    save(
        fig,
        "q2_pca_distance_conditioning",
        "All-distance PCA axes change geometric interpretation within 20 mm",
        ["pca_summary"],
        "Training recordings, two trios; covariance PCA, "
        "separately fit within each distance subset",
    )

    bends = read("body_bend_variation")
    variants = ["raw_matched", "filled_matched", "filled_expanded", "paper_filtered"]
    labels = ["Pre-fill\nmatched", "Post-fill\nmatched", "Post-fill\nexpanded", "Paper\nfiltered"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for ax, pair in zip(axes, ("FM", "MM"), strict=True):
        frame = bends[
            (bends.split == "training") & (bends.pair_type == pair) & (bends.cutoff_mm == "all")
        ].set_index("variant")
        for i, field in enumerate(["bend_first_sd_rad", "bend_second_sd_rad"]):
            ax.plot(
                range(4),
                frame[field].reindex(variants),
                "o-",
                color=COLORS[i],
                label=f"Fish {i + 1}",
            )
        ax.set(xticks=range(4), xticklabels=labels, title=pair, ylim=(0, 0.18))
    axes[0].set_ylabel("Body-bend angle SD (rad)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Final filling changes all-distance bend variation little", y=1.04)
    save(
        fig,
        "q2_fill_and_bend",
        "Matched pre/post final-fill coordinates have similar bend variation",
        ["body_bend_variation", "fill_coordinate_audit"],
        "Pre-fill coordinates already include upstream reconstruction constraints; "
        "this does not isolate raw camera evidence",
    )


def graph_figures():
    data = read("graph_fits")
    lag = data[data.key.str.match(r"Q1_(FM|MM)_tau")].copy()
    lag["tau"] = lag.key.str.extract(r"tau([0-9.]+)", expand=False).astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3))
    for i, pair in enumerate(("FM", "MM")):
        frame = lag[lag.pair_type == pair].sort_values("tau")
        axes[0].plot(frame.tau, frame.clusters, "o-", color=COLORS[i], label=pair)
        axes[1].plot(frame.tau, frame.largest_time_fraction, "o-", color=COLORS[i], label=pair)
    axes[0].axhline(56, color="gray", linestyle=":", label="Paper: 56")
    for ax in axes:
        ax.set(xscale="log", xlabel="Transition lag (s)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Infomap clusters")
    axes[1].set_ylabel("Largest cluster's occupancy fraction")
    fig.suptitle("Temporal lag changes the inferred partition", y=1.04)
    save(
        fig,
        "q1_lag_partition",
        "Cluster number and largest-cluster occupancy depend on lag",
        ["graph_fits"],
        "Training only; 20^3 states, 100 Hz, row-normalized edges, 500 Infomap trials per fit",
    )

    null = read("null_information_summary")
    null = null[null.metric == "mutual_information_bits"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for ax, pair in zip(axes, ("FM", "MM"), strict=True):
        frame = null[null.pair_type == pair].set_index("null_type").reindex(["shuffle", "shift"])
        ax.bar(
            np.arange(2) - 0.18,
            frame.observed,
            0.34,
            label="Observed (matched support)",
            color=COLORS[0],
        )
        ax.bar(np.arange(2) + 0.18, frame.null_mean, 0.34, label="Null mean", color=COLORS[1])
        ax.errorbar(
            np.arange(2) + 0.18,
            frame.null_mean,
            yerr=np.stack([frame.null_mean - frame.null_min, frame.null_max - frame.null_mean]),
            fmt="none",
            color="black",
            capsize=4,
        )
        ax.set(
            xticks=[0, 1],
            xticklabels=["State-order shuffle", "Separate variable shifts"],
            title=pair,
        )
    axes[0].set_ylabel("Transition mutual information (bits)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Excess transition information depends on the null model", y=1.04)
    save(
        fig,
        "q1_transition_nulls",
        "Observed transition information exceeds state-order shuffles "
        "but not separate variable shifts",
        ["null_information_summary"],
        "19 trajectory randomizations per null; sparse plug-in MI is biased; "
        "not a biological-replicate significance test",
    )

    partition_null = read("null_partition_summary")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    for ax, metric, title in zip(
        axes,
        ("retention_excess", "largest_time_fraction"),
        ("Within-cluster retention above independence", "Largest cluster occupancy"),
        strict=True,
    ):
        frame = partition_null[partition_null.metric == metric].set_index(
            ["pair_type", "null_type"]
        )
        frame = frame.reindex([(p, k) for p in ("FM", "MM") for k in ("shuffle", "shift")])
        x = np.arange(4)
        ax.scatter(x - 0.08, frame.observed, color=COLORS[0], label="Observed", zorder=3)
        ax.errorbar(
            x + 0.08,
            frame.null_mean,
            yerr=np.stack([frame.null_mean - frame.null_min, frame.null_max - frame.null_mean]),
            fmt="o",
            color=COLORS[1],
            capsize=3,
            label="Null mean / range",
        )
        ax.set(
            xticks=x,
            xticklabels=["FM\nshuffle", "FM\nshift", "MM\nshuffle", "MM\nshift"],
            title=title,
            ylim=(-0.03, 1.03),
        )
    axes[0].set_ylabel("Probability / occupancy fraction")
    axes[0].legend(fontsize=8)
    save(
        fig,
        "q1_partition_nulls",
        "Partition retention must be adjusted for cluster size",
        ["null_partition_summary"],
        "19 refitted null partitions per comparison; variable-shift observed "
        "controls use the same long-run support. No biological-replicate inference.",
    )

    amount = data[data.key.str.contains("_amount")].copy()
    amount["fraction"] = amount.key.str.extract(r"amount([0-9.]+)_", expand=False).astype(float)
    fig, ax = plt.subplots(figsize=(6, 3.7))
    for i, pair in enumerate(("FM", "MM")):
        frame = amount[amount.pair_type == pair]
        for j, (_, seed) in enumerate(frame.groupby("seed")):
            seed = seed.sort_values("fraction")
            ax.plot(
                seed.fraction,
                seed.clusters,
                "o-",
                color=COLORS[i],
                alpha=0.7,
                label=pair if j == 0 else None,
            )
    ax.set(
        xlabel="Fraction of 30-second blocks",
        ylabel="Infomap clusters",
        title="Sparse sampling increases inferred cluster counts",
    )
    ax.legend()
    save(
        fig,
        "q3_data_amount",
        "Less data generally produces more clusters in the tested block-sampling contrasts",
        ["graph_fits"],
        "Three sampling seeds, two training trios; all fractions add 30-second block boundaries",
    )

    close = data[data.key.str.contains(r"_close20$|_matched_close20$")]
    if len(close):
        fig, ax = plt.subplots(figsize=(6, 3.7))
        for i, pair in enumerate(("FM", "MM")):
            frame = close[close.pair_type == pair].set_index("key")
            keys = [f"Q3_{pair}_close20", f"Q3_{pair}_matched_close20"]
            ax.bar(
                np.arange(2) + i * 0.3 - 0.15,
                frame.clusters.reindex(keys),
                width=0.29,
                color=COLORS[i],
                label=pair,
            )
        ax.set(
            xticks=[0, 1],
            xticklabels=["Distance <= 20 mm", "All distance, equal transitions"],
            ylabel="Infomap clusters",
            title="Distance restriction changes more than the sample count",
        )
        ax.legend()
        save(
            fig,
            "q3_matched_distance",
            "Close-range graphs have fewer clusters than all-distance graphs "
            "with equal transition counts",
            ["graph_fits"],
            "Distance also restricts occupied state space; "
            "this does not count distinct biological behaviors",
        )

    grid = data[data.key.str.contains("_grid")].copy()
    grid["bins"] = grid.key.str.extract(r"grid([0-9]+)", expand=False).astype(int)
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for i, pair in enumerate(("FM", "MM")):
        frame = grid[grid.pair_type == pair].sort_values("bins")
        ax.plot(frame.bins, frame.clusters, "o-", color=COLORS[i], label=pair)
    ax.set(
        xticks=[5, 10, 20],
        xlabel="Bins per variable",
        ylabel="Infomap clusters",
        title="Grid resolution changes cluster number",
    )
    ax.legend()
    save(
        fig,
        "q3_grid_resolution",
        "Coarser state grids yield fewer clusters",
        ["graph_fits"],
        "Same training trajectories and 0.1-second lag; 500 Infomap trials",
    )


def detection_figures():
    primary = read("primary_recording_metrics")
    for target, pair, methods, title, filename in (
        (
            "quick_circle",
            "FM",
            ["distance", "distance3d", "state3", "state6", "cluster3", "cluster6"],
            "Quick-circle ranking varies across recordings",
            "q4_quick_circle_ap",
        ),
        (
            "attack",
            "MM",
            ["pair", "third", "time", "both", "retrospective"],
            "Attack feature gains depend on the recording",
            "q5_attack_ap",
        ),
    ):
        selected = primary[(primary.target == target) & (primary.pair_type == pair)]
        methods = [m for m in methods if m in selected.method.unique()]
        fig, ax = plt.subplots(figsize=(7.3, 4))
        for i, short in enumerate(["K_1_3", "P_1_3", "E_1_1", "E_1_2", "E_1_3"]):
            frame = selected[selected.recording == short].set_index("method")
            if frame.average_precision.notna().any():
                ax.plot(
                    range(len(methods)),
                    frame.average_precision.reindex(methods),
                    "o-",
                    color=COLORS[i],
                    label=short,
                )
                baseline = frame.chance_prevalence.reindex(methods).to_numpy()
                ax.plot(range(len(methods)), baseline, ":", color=COLORS[i], alpha=0.6)
        ax.set(
            xticks=range(len(methods)),
            xticklabels=[
                {
                    "distance": "Horizontal\ndistance",
                    "distance3d": "3D\ndistance",
                    "state3": "3-variable\nstate",
                    "state6": "6-variable\nstate",
                    "cluster3": "3-variable\nclusters",
                    "cluster6": "6-variable\nclusters",
                    "pair": "Pair only",
                    "third": "+ Third fish",
                    "time": "+ History",
                    "both": "+ Both",
                    "retrospective": "+ Future\ncontext",
                }[method]
                for method in methods
            ],
            ylabel="Recording average precision",
            title=title,
            ylim=(0, None),
        )
        ax.legend(fontsize=8, ncol=2)
        ax.text(
            1,
            -0.23,
            "Dotted: target prevalence on the same usable frames",
            transform=ax.transAxes,
            ha="right",
            fontsize=8,
        )
        save(
            fig,
            filename,
            title,
            ["primary_recording_metrics"],
            "Broad label families; frozen primary split; days are repeated measures. "
            "E_1_1 has no attack annotation and undefined attack AP",
        )

    attacks = primary[
        (primary.target == "attack")
        & (primary.pair_type == "MM")
        & primary.method.isin(["pair", "third", "time", "both", "retrospective"])
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for ax, relation in zip(axes, ("same_trio_new_day", "unseen_trio"), strict=True):
        frame = attacks[attacks.test_relation == relation]
        for i, method in enumerate(["pair", "third", "time", "both", "retrospective"]):
            selected = frame[frame.method == method]
            minutes = selected.usable_pair_minutes.sum()
            denom = selected.evaluable_bouts.sum()
            if minutes and denom:
                x, y = (
                    selected.false_intervals.sum() / minutes,
                    selected.detected_bouts.sum() / denom,
                )
                ax.scatter(
                    x,
                    y,
                    color=COLORS[i],
                    s=45,
                    label=f"{method}: {selected.detected_bouts.sum()}/{denom}",
                )
        ax.axvline(0.5, linestyle=":", color="gray")
        ax.set(
            xlabel="Test false intervals per pair-minute",
            title="Same trios, new day" if relation.startswith("same") else "Unseen trio (E_1)",
            ylim=(-0.03, 0.5),
            xlim=(-0.03, 1),
        )
        ax.legend(fontsize=8, loc="upper left", frameon=False)
    axes[0].set_ylabel("Detected / evaluable attack bouts")
    save(
        fig,
        "q5_attack_bouts_and_false_intervals",
        "Bout counts must be read together with transferred false-interval rates",
        ["primary_recording_metrics"],
        "Thresholds calibrated only in training trials; future-context model is offline; "
        "two known trios versus one unseen trio",
    )

    all_metrics = read("recording_metrics")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for ax, target in zip(axes, ("quick_circle", "attack"), strict=True):
        pair = "FM" if target == "quick_circle" else "MM"
        selected = all_metrics[
            (all_metrics.split == "primary")
            & (all_metrics.target == target)
            & (all_metrics.pair_type == pair)
            & (all_metrics.method == "state6")
            & (all_metrics.vocabulary == "broad")
            & (all_metrics.start == "300")
            & ~all_metrics.smoothed
        ]
        for i, trial in enumerate(["K_1", "P_1", "E_1"]):
            frame = (
                selected[selected.trial == trial]
                .groupby("training_fraction")
                .average_precision.mean()
            )
            ax.plot(frame.index, frame.values, "o-", color=COLORS[i], label=trial)
        ax.set(
            title=target.replace("_", " "),
            xlabel="Training 30-second block fraction",
            xticks=[0.25, 0.5, 1],
        )
    axes[0].set_ylabel("Mean recording AP within test trio")
    axes[0].legend()
    save(
        fig,
        "q6_learning_amount",
        "Learning amount and test-trio differences are distinct contrasts",
        ["recording_metrics"],
        "Six-state classifier, one seed; only E_1 is unseen in this split; "
        "block fractions do not match positive-bout counts",
    )


def coverage_figure():
    data = read("bout_exclusion_audit")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2))
    order = ["K_1_1", "K_1_2", "K_1_3", "P_1_1", "P_1_2", "P_1_3", "E_1_1", "E_1_2", "E_1_3"]
    for ax, target, pair in zip(axes, ("quick_circle", "attack"), ("FM", "MM"), strict=True):
        frame = data[(data.family == target) & (data.pair_type == pair)].copy()
        frame["status"] = np.where(
            frame.evaluable_categorical, "At least one usable frame", "No usable frames"
        )
        counts = (
            frame.groupby(["recording", "status"])
            .size()
            .unstack(fill_value=0)
            .reindex(order, fill_value=0)
        )
        bottom = np.zeros(len(order))
        for status, color in zip(
            ["At least one usable frame", "No usable frames"], [COLORS[0], "#BDBDBD"], strict=True
        ):
            values = counts.get(status, pd.Series(0, index=order))
            ax.bar(order, values, bottom=bottom, label=status, color=color)
            bottom += values.to_numpy()
        ax.set(title=f"{target.replace('_', ' ').title()} ({pair})", ylabel="Annotated bouts")
    axes[0].legend(fontsize=8)
    save(
        fig,
        "coverage_bout_denominators",
        "Unevaluable annotated bouts are a substantial and recording-dependent "
        "part of the denominator",
        ["bout_exclusion_audit"],
        "Broad labels, strict overlap policy, 300-second exclusion; "
        "usable does not mean fully observed; detailed reasons are in the source table",
    )


def enrichment_figure():
    data = read("cluster_behavior_enrichment")
    spread = read("cluster_behavior_spread")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), sharey=True)
    for ax, pair in zip(axes, ("FM", "MM"), strict=True):
        selected = data[(data.pair_type == pair) & (data.partition == "paper3")]
        training = selected[selected.group == "training"].sort_values(
            ["positive_frames_weighted", "cluster"], ascending=[False, True]
        )
        if not len(training):
            continue
        # Include clusters with no training evaluation exposure at the end,
        # using only the unsupervised training partition to define their IDs.
        graph = read("graph_fits").set_index("key").loc[f"Q1_{pair}_tau0.10"]
        order = training.cluster.to_list()
        present = set(order)
        order += [c for c in range(int(graph.clusters)) if c not in present]
        for i, group in enumerate(["training", "same_trio_test", "unseen_trio_test"]):
            frame = selected[selected.group == group].set_index("cluster")
            denom_row = spread[
                (spread.group == group)
                & (spread.pair_type == pair)
                & (spread.partition == "paper3")
            ]
            if not len(denom_row):
                continue
            denom = denom_row.iloc[0].eligible_positive_frames_weighted
            if denom:
                values = (
                    frame.positive_frames_weighted.reindex(order, fill_value=0).cumsum() / denom
                )
                ax.plot(
                    np.arange(len(values)) + 1,
                    values,
                    color=COLORS[i],
                    label=group.replace("_", " "),
                )
        ax.axhline(0.95, color="gray", linestyle=":")
        ax.set(
            xscale="log",
            ylim=(0, 1.02),
            xlabel="Clusters ranked by training target occupancy",
            title="Quick circle (F-M)" if pair == "FM" else "Attack (M-M)",
        )
    axes[0].set_ylabel("Fraction of eligible target frames covered")
    axes[0].legend(fontsize=7, loc="lower right")
    save(
        fig,
        "q4_behavior_spread",
        "Target frames span many unsupervised clusters",
        ["cluster_behavior_enrichment", "cluster_behavior_spread"],
        "Paper-state partitions fit only in training; ordering fixed by training labels; "
        "unmapped eligible positive frames remain in the denominator; pooled descriptive curves",
    )


def vocabulary_figure():
    data = read("bout_exclusion_audit")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for ax, target, pair, labels in zip(
        axes,
        ("quick_circle", "attack"),
        ("FM", "MM"),
        (["courtship", "quick circle", "incomplete qc"], ["dash", "attack", "attempted att"]),
        strict=True,
    ):
        frame = data[(data.family == target) & (data.pair_type == pair)]
        count = (
            frame.groupby(["trial", "label"])
            .size()
            .unstack(fill_value=0)
            .reindex(["K_1", "P_1", "E_1"], fill_value=0)
        )
        proportions = count.div(count.sum(axis=1), axis=0)
        bottom = np.zeros(3)
        for i, label in enumerate(labels):
            values = proportions.get(label, pd.Series(0, index=proportions.index))
            ax.bar(proportions.index, values, bottom=bottom, label=label, color=COLORS[i])
            bottom += values.to_numpy()
        ax.set(title=target.replace("_", " "), xlabel="Trial (trio)", ylim=(0, 1))
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("Fraction of annotated target bouts")
    save(
        fig,
        "q6_annotation_vocabulary",
        "Annotation vocabulary is strongly associated with trial",
        ["bout_exclusion_audit"],
        "All source target bouts, before coverage exclusions; "
        "matching words do not prove matching behavioral annotation criteria",
    )


def trial_holdout_figure():
    data = read("trial_metrics")
    data = data[
        (data.method == "state6")
        & (data.vocabulary == "broad")
        & (data.training_fraction == 1)
        & (data.start == "300")
        & ~data.smoothed
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for ax, target, pair in zip(axes, ("quick_circle", "attack"), ("FM", "MM"), strict=True):
        selected = data[(data.target == target) & (data.pair_type == pair)]
        for i, (label, mask) in enumerate(
            [
                ("Primary split", selected.split == "primary"),
                ("Leave one whole trial out", selected.split.str.startswith("LOTO_")),
            ]
        ):
            frame = selected[mask].set_index("trial").reindex(["K_1", "P_1", "E_1"])
            ax.plot(range(3), frame.mean_recording_ap, "o-", color=COLORS[i], label=label)
            ax.plot(range(3), frame.mean_recording_chance_on_ap_defined_days, ":", color=COLORS[i])
        ax.set(
            xticks=range(3),
            xticklabels=["K_1", "P_1", "E_1"],
            title=target.replace("_", " "),
            xlabel="Test trio",
            ylim=(0, None),
        )
    axes[0].set_ylabel("Mean recording AP within trial")
    axes[0].legend(fontsize=7)
    save(
        fig,
        "q6_trial_holdouts",
        "Generalization difficulty varies across held-out trios",
        ["trial_metrics"],
        "Six-state detector. Primary: four training recordings, K/P known and E unseen; "
        "LOTO: six training recordings and every tested trio unseen. Dotted lines are chance.",
    )


def purity_figure():
    data = read("cluster_behavior_enrichment")
    selected = data[(data.group == "training") & (data.positive_bouts > 0)]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), sharey=True)
    for ax, pair in zip(axes, ("FM", "MM"), strict=True):
        for i, partition in enumerate(["paper3", "cluster6"]):
            frame = selected[(selected.pair_type == pair) & (selected.partition == partition)]
            for supported in (False, True):
                points = frame[(frame.positive_trials >= 2) == supported]
                ax.scatter(
                    points.positive_bouts,
                    points.target_fraction,
                    s=20,
                    facecolors=COLORS[i] if supported else "none",
                    edgecolors=COLORS[i],
                    alpha=0.65,
                    label=("Paper" if partition == "paper3" else "6-variable")
                    + (", 2 trios" if supported else ", 1 trio"),
                )
        ax.set(
            xscale="log",
            ylim=(-0.02, 1.02),
            xlabel="Distinct target bouts touching a cluster",
            title="Quick circle (F-M)" if pair == "FM" else "Attack (M-M)",
        )
    axes[0].set_ylabel("Target frames / usable cluster frames")
    axes[0].legend(fontsize=7, loc="upper right")
    save(
        fig,
        "q4_cluster_purity_and_support",
        "Cluster purity must be read together with independent support",
        ["cluster_behavior_enrichment"],
        "Training only; one point per target-containing cluster; "
        "male-male orderings share original bout IDs; "
        "no purity cutoff was used to select a detector",
    )


def regime_figure():
    linkage_data = read("regime_linkage")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), sharey=True)
    for ax, pair in zip(axes, ("FM", "MM"), strict=True):
        tree = linkage_data[linkage_data.pair_type == pair].sort_values("merge")
        window_counts = tree.window_count.to_numpy()
        n_windows = len(tree) + 1
        dendrogram(
            tree[["left", "right", "js_linkage_height", "window_count"]].to_numpy(),
            truncate_mode="lastp",
            p=10,
            show_leaf_counts=True,
            color_threshold=0,
            above_threshold_color=COLORS[0],
            leaf_font_size=7,
            leaf_label_func=lambda node, counts=window_counts, nwindow=n_windows: (
                str(int(counts[node - nwindow])) if node >= nwindow else "1"
            ),
            ax=ax,
        )
        ax.set(title=pair, xlabel="Window count per displayed branch")
    axes[0].set_ylabel("Average-linkage Jensen-Shannon distance")
    save(
        fig,
        "q1_regime_hierarchy",
        "A two-branch regime cut is imposed on a continuous hierarchy",
        ["regime_linkage", "regime_training"],
        "Overlapping 60-second training windows; "
        "the lower-distance branch is not validated as fighting and never gates attack evaluation",
    )


def prevalence_figure():
    data = read("prevalence_standardized_ap")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    settings = [("quick_circle", "state6"), ("quick_circle", "both"), ("attack", "both")]
    for ax, (target, method) in zip(axes, settings, strict=True):
        selected = data[(data.target == target) & (data.method == method)]
        for i, short in enumerate(["K_1_3", "P_1_3", "E_1_1", "E_1_2", "E_1_3"]):
            frame = selected[selected.recording == short]
            if len(frame) and frame.primary_ap.notna().any():
                row = frame.iloc[0]
                ax.plot(
                    [0, 1],
                    [row.primary_ap, row.standardized_ap],
                    "o-",
                    color=COLORS[i],
                    label=short,
                )
        ax.set(
            xticks=[0, 1],
            xticklabels=["Observed prior", "Training prior"],
            title=target.replace("_", " ")
            + " / "
            + ("6-variable state" if method == "state6" else "combined model"),
            ylim=(0, 0.65),
            xlim=(-0.25, 1.25),
        )
    axes[0].set_ylabel("Average precision")
    axes[0].legend(fontsize=7)
    fig.suptitle("Exploratory A8: some transfer gaps shrink at the training prior", y=1.04)
    save(
        fig,
        "q6_prevalence_diagnostic",
        "Prevalence standardization reduces some apparent transfer gaps",
        ["prevalence_standardized_ap"],
        "Post-test diagnostic; original predictions, thresholds and bout counts remain fixed. "
        "The reference prior comes only from training; annotation criteria can still differ.",
    )


def near_fill_figure():
    paired = read("pca_fill_fixed_support")
    paired = paired[(paired.split == "training") & (paired.cutoff_mm == "20") & (paired.pc == 1)]
    available = read("body_bend_variation")
    available = available[(available.split == "training") & (available.cutoff_mm == "20")]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), sharey=True)
    labels = [
        "Before fill\npaired frames",
        "After fill\npaired frames",
        "After fill\nexpanded",
        "Paper\nprocessing",
    ]
    for axis, pair, title in zip(
        axes, ("FM", "MM"), ("Female-male", "Male-male (pooled orders)"), strict=True
    ):
        source = [
            paired[(paired.pair_type == pair) & (paired.variant == variant)].iloc[0]
            for variant in ("raw", "filled")
        ]
        source += [
            available[(available.pair_type == pair) & (available.variant == variant)].iloc[0]
            for variant in ("filled_expanded", "paper_filtered")
        ]
        for field, offset, color, label in (
            ("bend_first_sd_rad", -0.17 if pair == "FM" else 0, COLORS[0], "Male"),
            ("bend_second_sd_rad", 0.17, COLORS[1], "Female"),
        ):
            if pair == "MM" and field == "bend_second_sd_rad":
                continue
            axis.bar(
                np.arange(4) + offset,
                [row[field] for row in source],
                width=0.31,
                color=color,
                alpha=0.8,
                label=label,
            )
        axis.set(title=title, xticks=np.arange(4), xticklabels=labels, ylim=(0, 0.235))
        axis.tick_params(axis="x", labelsize=9)
    axes[0].set_ylabel("Body-bend standard deviation (rad)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Near-range bending depends on which filled frames enter the sample")
    save(
        fig,
        "q2_near_fill_support",
        "Filling on paired frames and expanding the filled sample have different effects",
        ["pca_fill_fixed_support", "body_bend_variation"],
        "Training only, <=20 mm. Paired support uses the raw-distance cutoff; expanded support "
        "uses filled distance. Paper processing also changes sampling and coverage. "
        "Pre-fill nodes already contain upstream reconstruction processing.",
    )


def smoothing_figure():
    data = read("recording_metrics")
    data = data[
        (data.split == "primary")
        & (data.target == "attack")
        & (data.pair_type == "MM")
        & (data.method == "both")
        & (data.vocabulary == "broad")
        & (data.training_fraction == 1)
        & (data.start == "300")
    ]
    order = ["K_1_3", "P_1_3", "E_1_1", "E_1_2", "E_1_3"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(order))
    for smoothed, offset, color, label in (
        (False, -0.19, COLORS[0], "Primary score"),
        (True, 0.19, COLORS[1], "17-frame mean score"),
    ):
        frame = data[data.smoothed == smoothed].set_index("recording").loc[order]
        axes[0].bar(x + offset, frame.evaluable_bouts, 0.36, color=color, alpha=0.8, label=label)
        for location, row in zip(x + offset, frame.itertuples(), strict=True):
            axes[0].text(
                location,
                row.evaluable_bouts + 0.4,
                f"{row.detected_bouts}/{row.evaluable_bouts}",
                ha="center",
                fontsize=8,
            )
        axes[1].plot(x, frame.false_intervals_per_pair_minute, "o-", color=color, label=label)
    original = data[~data.smoothed].set_index("recording").loc[order].annotated_bouts
    axes[0].set(
        ylabel="Usable bouts (labels: detected / usable)",
        ylim=(0, 29),
        xticks=x,
        xticklabels=[f"{name}\n{n} original" for name, n in zip(order, original, strict=True)],
    )
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].axhline(0.5, color="0.45", linestyle="--", linewidth=1)
    axes[1].set(
        ylabel="False intervals per pair-minute",
        xticks=x,
        xticklabels=order,
        ylim=(0, 1.4),
    )
    fig.suptitle("Registered smoothing changes attack detection and coverage (M-M)")
    save(
        fig,
        "q5_smoothing_detection_and_coverage",
        "Smoothing can increase detections while removing evaluable bouts",
        ["recording_metrics"],
        "Combined model only; each variant has a training-only calibrated threshold. "
        "Score-window support and thresholds both change. E_1_1 has no attack annotations; "
        "the dashed line is the training false-rate target, not a guaranteed test rate.",
    )


if __name__ == "__main__":
    pca_figures()
    near_fill_figure()
    graph_figures()
    detection_figures()
    coverage_figure()
    enrichment_figure()
    vocabulary_figure()
    trial_holdout_figure()
    purity_figure()
    regime_figure()
    prevalence_figure()
    smoothing_figure()
    table("figure_manifest", manifest)
    print("Saved", len(manifest), "standalone figures", flush=True)
