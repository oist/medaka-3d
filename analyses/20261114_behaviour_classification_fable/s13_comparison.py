"""Reporting: compare this run's results with the earlier analysis, hypothesis by hypothesis.

Own values are read from this run's tables. The earlier analysis' values were
opened only after this run's results had been saved (see README.md) and are
quoted here from its report and result tables; ``jingyi_source`` names the
file. Reasons for a difference are split into those checked in this run
(``verified_reasons``) and those not checked (``unverified_guesses``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import bc_common as bc
import pandas as pd

from medaka3d.provenance import provenance

REPORT = "medaka-mating-pipeline@9ce2a46:archive/notebooks/experiment_workflows/" \
         "20261108_KP_pair_state_report_v3b.md"
V6 = "runs/behavior_features/outputs/20261109_pca_origin_qc_abc_v6/data"
V7 = "runs/behavior_features/outputs/20261109_trio_female_centred_v7/data/05_totals__att__tau7"
V8 = "runs/behavior_features/outputs/20261110_trio_focalB_v8/data"
ARMS = ["A0 base", "A1 +third", "A2 +order", "A3 +both"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    t = args.results / "tables"
    runs = pd.read_csv(t / "infomap_runs.csv").set_index("id")
    pca = pd.read_csv(t / "pca12__pca.csv")
    bend = pd.read_csv(t / "pca12__bend.csv")
    bt = pd.read_csv(t / "detection_by_trial.csv")
    bt = bt[bt.split == "test"]
    h5 = pd.read_csv(t / "h5_four_arms_by_trial.csv")
    h3 = pd.read_csv(t / "cluster_behaviour__summary.csv")
    h36 = pd.read_csv(t / "cluster_behaviour_state6__summary.csv")
    rows = []

    def add(h, item, own, jingyi, verdict, verified="", guesses="", own_src="", j_src=""):
        rows.append({"hypothesis": h, "item": item, "own_value": own, "jingyi_value": jingyi,
                     "verdict": verdict, "verified_reasons": verified,
                     "unverified_guesses": guesses, "own_source": own_src,
                     "jingyi_source": j_src})

    def pc(pt, sub, col, version="sg", frames="common"):
        g = pca[(pca.recording == "pooled") & (pca.pair_type == pt) & (pca.subset == sub)
                & (pca.version == version) & (pca.frame_set == frames)]
        return float(g[col].iloc[0])

    def cell(task, model, ps, trial, col):
        g = bt[(bt.task == task) & (bt.model == model) & (bt.pair_set == ps)
               & (bt.trial == trial)]
        return float(g[col].iloc[0])

    def found(task, model, ps, trials=("K_1", "P_1", "E_1")):
        det = sum(cell(task, model, ps, tr, "n_bouts_detected") for tr in trials)
        ev = sum(cell(task, model, ps, tr, "n_bouts_evaluable") for tr in trials)
        return f"{int(det)}/{int(ev)}"

    def aps(task, model, ps, trials=("K_1", "P_1", "E_1")):
        return " / ".join(f"{cell(task, model, ps, tr, 'mean_ap'):.3f}" for tr in trials)

    # ---- H1
    per = pca[(pca.recording != "pooled") & (pca.version == "sg") & (pca.frame_set == "own")
              & (pca.subset == "all")]
    n_v = {p: int((per[per.pair_type == p].pc1_on_vertical > 0.5).sum()) for p in ("FM", "MM")}
    add("H1", "PC1 is the height difference, PC2 the horizontal distance (all frames)",
        f"PC1 {pc('FM', 'all', 'pc1_var_frac'):.1%} (FM) / {pc('MM', 'all', 'pc1_var_frac'):.1%} "
        f"(MM), squared projection on the vertical direction "
        f"{pc('FM', 'all', 'pc1_on_vertical'):.2f} / {pc('MM', 'all', 'pc1_on_vertical'):.2f}; "
        f"PC2 {pc('FM', 'all', 'pc2_var_frac'):.1%} / {pc('MM', 'all', 'pc2_var_frac'):.1%} "
        f"horizontal; twelve recordings pooled",
        "PC1 57.3% (FM) / 60.3% (MM), |r| with dz 0.98 / 0.93; PC2 38.0% / 34.3%, |r| with "
        "D_xy 0.96 / 0.81; four training recordings",
        "agree",
        verified="Same order with a different origin, a different pose pipeline and three times "
                 "the recordings. The male-male share differs (53% against 60%) with the "
                 "recordings used: on the four training recordings alone this run gave 58-59%.",
        own_src="tables/pca12__pca.csv", j_src=f"{V6}/01_pca_side_by_side__all__base__all.csv")
    add("H1", "Does the order hold in every recording?",
        f"PC1 vertical in {n_v['FM']}/12 recordings (FM) and {n_v['MM']}/12 (MM); horizontal in "
        "the other two of each (FM: K_1_3, E_1_2; MM: E_1_3, G_1_2)",
        "not reported per recording", "extends",
        verified="var(dz)/var(dxy) ranges 0.89-2.09 over recordings, so the order flips where "
                 "the ratio falls below 1.",
        own_src="tables/pca12__pca.csv", j_src=REPORT)
    add("H1", "Does the order hold at close range?",
        "PC1 on the vertical direction (FM / MM): D<100 mm "
        f"{pc('FM', 'D<100mm', 'pc1_on_vertical'):.2f} / "
        f"{pc('MM', 'D<100mm', 'pc1_on_vertical'):.2f}; D<60 "
        f"{pc('FM', 'D<60mm', 'pc1_on_vertical'):.2f} / {pc('MM', 'D<60mm', 'pc1_on_vertical'):.2f}"
        f"; D<40 {pc('FM', 'D<40mm', 'pc1_on_vertical'):.2f} / "
        f"{pc('MM', 'D<40mm', 'pc1_on_vertical'):.2f}; D<20 "
        f"{pc('FM', 'D<20mm', 'pc1_on_vertical'):.2f} / {pc('MM', 'D<20mm', 'pc1_on_vertical'):.2f}"
        ". PC2 is horizontal down to D<60 only.",
        "not examined", "extends",
        verified="Not an effect of time spent far apart: PC1 stays vertical down to 40 mm. "
                 "Below 20 mm neither leading component is a separation direction.",
        own_src="tables/pca12__pca.csv", j_src=REPORT)
    m2 = {p: pc(p, "all", "second_moment_dz_mm2")
          / pc(p, "all", "second_moment_per_horizontal_axis_mm2") for p in ("FM", "MM")}
    add("H1", "Is the vertical spread larger than the horizontal one?",
        "Per axis the second moments are equal or horizontal is larger: E[dz^2] / "
        f"(E[dx^2+dy^2]/2) = {m2['FM']:.2f} (FM), {m2['MM']:.2f} (MM); var(dz)/var(dxy) = "
        f"{pc('FM', 'all', 'var_dz_mm2') / pc('FM', 'all', 'var_dxy_mm2'):.2f} / "
        f"{pc('MM', 'all', 'var_dz_mm2') / pc('MM', 'all', 'var_dxy_mm2'):.2f}",
        "PC1 = dz read as 'the largest variation is the height difference'",
        "differs in reading, not in numbers",
        verified="In the co-rotating frame dz is signed and dxy is a non-negative length, so "
                 "var(dxy) leaves out its mean. The fish do not spread more in depth than "
                 "along a horizontal axis; the order follows from the representation and "
                 "from depth being used as fully as a horizontal axis.",
        guesses="Whether the paper's zebrafish order (horizontal first) reflects fights "
                "staying in one plane was not checked here.",
        own_src="tables/pca12__pca.csv", j_src=REPORT)
    fm = pca[(pca.recording == "pooled") & (pca.pair_type == "FM") & (pca.subset == "D<40mm")
             & (pca.frame_set == "common")]
    filled = bend[(bend.version == "rd_fill") & (bend.frame_set == "own:filled")]
    measured = bend[(bend.version == "rd_fill") & (bend.frame_set == "own:measured")]
    share = filled.n_frames.sum() / (filled.n_frames.sum() + measured.n_frames.sum())
    add("H1/Q2", "Why are body-bend components nearly absent?",
        f"Last six PCs hold {pc('FM', 'all', 'last6_var_frac'):.2%} (all frames) and "
        f"{pc('FM', 'D<20mm', 'last6_var_frac'):.2%} (D<20 mm). On identical frames the PC1 "
        f"share differs by at most {fm.pc1_var_frac.max() - fm.pc1_var_frac.min():.4f} across "
        "smoothed, triangulated-only, pre-fill and post-fill poses (D<40 mm). Filled "
        f"fish-frames: {share:.1%}.",
        "PC9-14 < 0.1%; suggested cause: the 3D reconstruction constrains body shape",
        "agree on the number, the suggested cause is not supported",
        verified="The fill and the smoothing do not change the spectrum on identical frames. "
                 "Lateral tail variance is about 10 mm^2 per fish against 12,500 mm^2 of "
                 "total variance (1,000 at D<40 mm): a three-node body bends too little, in "
                 "mm, to appear next to the separation.",
        guesses="Whether triangulation itself (before any fill) damps real bending cannot be "
                "told from these data; it needs frames with independent 2D checks.",
        own_src="tables/pca12__pca.csv, tables/pca12__bend.csv", j_src=REPORT)

    # ---- H2
    def r(job, col):
        return float(runs.loc[job, col])

    shift = runs[runs.index.str.startswith("q1_FM_tau017_shift_s")]
    add("H2", "More structure than a shuffle",
        f"Transitions staying in their cluster {r('q1_FM_tau017_t500', 'retention'):.2f} (FM), "
        f"{r('q1_MM_tau017_t500', 'retention'):.2f} (MM) against "
        f"{r('q1_FM_tau017_t500', 'retention_chance'):.3f} / "
        f"{r('q1_MM_tau017_t500', 'retention_chance'):.3f} for random labels; code length "
        f"{r('q1_FM_tau017_t500', 'codelength_bits'):.2f} bits against "
        f"{runs[runs.index.str.startswith('q1_FM_tau017_permute_s')].codelength_bits.mean():.2f} "
        "after permuting states in time",
        "0.26-0.37 of transitions to another state stay in the cluster against 0.001 after "
        "shuffling cluster labels",
        "agree",
        verified="Different statistics (this run counts self-transitions, the earlier one "
                 "does not), same conclusion against a label or time shuffle.",
        own_src="tables/infomap_runs.csv", j_src=REPORT)
    add("H2", "Is the structure about the interaction?",
        f"Shifting the partner by >= 60 s leaves it almost unchanged at 0.1 s: "
        f"{shift.n_clusters.mean():.0f} clusters against {r('q1_FM_tau017_t20', 'n_clusters'):.0f}"
        f", retention {shift.retention.mean():.3f} against "
        f"{r('q1_FM_tau017_t20', 'retention'):.3f}, code length "
        f"{shift.codelength_bits.mean():.2f} against "
        f"{r('q1_FM_tau017_t20', 'codelength_bits'):.2f} bits (FM). Differences appear at "
        "longer lags: largest cluster at 0.4 s "
        f"{r('q1_FM_tau066_t20', 'largest_cluster_time_fraction'):.2f} against "
        f"{runs[runs.index.str.startswith('q1_FM_tau066_shift_s')].largest_cluster_time_fraction.mean():.2f}"
        "; slowest implied time scale 5.2 s against 3.2-3.4 s.",
        "not tested (only the label shuffle)", "extends",
        verified="A null that keeps each fish's own motion and removes the interaction "
                 "reproduces the partition statistics at 0.1 s, so 'more structure than a "
                 "shuffle' does not show interaction structure at that lag.",
        own_src="tables/infomap_runs.csv", j_src=REPORT)
    s6 = runs[runs.index.str.startswith("state6_") & (runs.n_recordings == 6)]
    add("H2", "Far more clusters than the paper's 56",
        f"Paper state (8,000 states), 0.1 s, 500 trials: {r('q1_FM_tau017_t500', 'n_clusters'):.0f}"
        f" (FM) / {r('q1_MM_tau017_t500', 'n_clusters'):.0f} (MM) clusters, "
        f"{r('q1_FM_tau017_t500', 'n_clusters_95pct_time'):.0f} / "
        f"{r('q1_MM_tau017_t500', 'n_clusters_95pct_time'):.0f} covering 95% of time. This "
        f"run's six-variable state (40,960 states): {s6.n_clusters.min():.0f}-"
        f"{s6.n_clusters.max():.0f}.",
        "1,203-1,858 with a six-variable state of 16,129 states (1,300-1,600 at about 0.1 s)",
        "agree in direction; the size of the excess depends on the state",
        verified="With the paper's own three variables the excess is 3-4 fold, with either "
                 "six-variable state 20-60 fold. The count also falls with more data, with "
                 "D < 50 mm and with a coarser grid (Q3), and with the lag: "
                 f"{r('q1_FM_taustar_t500', 'n_clusters'):.0f} clusters, "
                 f"{r('q1_FM_taustar_t500', 'n_clusters_95pct_time'):.0f} covering 95% of "
                 "time, at 0.30 s.",
        own_src="tables/infomap_runs.csv", j_src=REPORT)
    add("H2", "Sudden growth of the largest cluster (the paper's rule for tau)",
        "Paper state: the largest cluster's share of time jumps between 0.30 s and 0.40 s for "
        f"female-male pairs ({r('q1_FM_tau050_t20', 'largest_cluster_time_fraction'):.2f} -> "
        f"{r('q1_FM_tau066_t20', 'largest_cluster_time_fraction'):.2f}); rule gives tau = 50 "
        "frames. Male-male: gradual growth, no step meets the rule.",
        "no jump (largest cluster <= 0.011 of states); rule-selected tau FM 50 frames, MM 20, "
        "called unstable",
        "differs for female-male pairs",
        verified="State design: this run's six-variable partitions also have no large "
                 f"cluster (largest share of time {s6.largest_cluster_time_fraction.max():.3f})"
                 ", the paper state does. The earlier analysis measured the share of states, "
                 "this run the share of time.",
        own_src="tables/infomap_runs.csv, tables/tau_rule.csv", j_src=REPORT)
    add("H2", "Preprocessing does not reduce the cluster count",
        f"On identical frames: smoothed {r('q1_FM_tau017_sg_common', 'n_clusters'):.0f} / "
        f"triangulated only {r('q1_FM_tau017_raw_common', 'n_clusters'):.0f} (FM), "
        f"{r('q1_MM_tau017_sg_common', 'n_clusters'):.0f} / "
        f"{r('q1_MM_tau017_raw_common', 'n_clusters'):.0f} (MM), 20 trials",
        "cleaning and smoothing (v3 against v3b) did not reduce the count", "agree",
        verified="The difference is within the run-to-run spread at 20 trials (two seeds at "
                 "the same setting differ by up to 20%).",
        own_src="tables/infomap_runs.csv", j_src=REPORT)

    def q3(tag, col="n_clusters"):
        return float(runs.loc[f"q3_FM_{tag}", col])

    add("H2/Q3", "Why the clusters fragment",
        f"Paper grid, FM: all data {q3('g20x20_dmax200_limnone_f1000_s0'):.0f} clusters; half "
        "the data "
        f"{runs[runs.index.str.startswith('q3_FM_g20x20_dmax200_limnone_f0500')].n_clusters.mean():.0f}"
        "; one eighth "
        f"{runs[runs.index.str.startswith('q3_FM_g20x20_dmax200_limnone_f0125')].n_clusters.mean():.0f}"
        f". D < 50 mm: {q3('g20x20_dmax200_lim50_f1000_s0'):.0f}. Eight bins per variable: "
        f"{q3('g8x8_dmax200_limnone_f1000_s0'):.0f}, and no longer dependent on data amount "
        "("
        f"{runs[runs.index.str.startswith('q3_FM_g8x8_dmax200_limnone_f0125')].n_clusters.mean():.0f}"
        " at one eighth).",
        "suggested: about ten times fewer frames per state than the paper, and most time "
        "spent swimming apart; a 2,048-state version gave about 50 clusters at the rule's tau",
        "agree; all three causes act",
        verified="Each factor moves the count with the others fixed. The partner-shift null "
                 "gives the same count in every condition, so the count reflects the state "
                 "space and each fish's kinematics rather than interaction structure.",
        own_src="tables/infomap_runs.csv", j_src=REPORT)

    # ---- H3
    def h(frame, pt, group, col):
        g = frame[(frame.scope == "all") & (frame.pair_type == pt) & (frame.group == group)]
        return float(g[col].iloc[0])

    add("H3", "No cluster collects only quick circles",
        f"Paper state: purest cluster {h(h3, 'FM', 'qc', 'max_purity'):.2f}; "
        f"{h(h3, 'FM', 'qc', 'n_clusters_for_50pct_behaviour'):.0f} clusters hold half of the "
        f"frames at purity {h(h3, 'FM', 'qc', 'purity_of_50pct_set'):.2f}. Six-variable state: "
        f"{h(h36, 'FM', 'qc', 'n_clusters_for_50pct_behaviour'):.0f} clusters at purity "
        f"{h(h36, 'FM', 'qc', 'purity_of_50pct_set'):.2f}; purest "
        f"{h(h36, 'FM', 'qc', 'max_purity'):.2f} holding "
        f"{h(h36, 'FM', 'qc', 'max_purity_cluster_share_of_behaviour'):.1%} of the frames; "
        f"{h(h36, 'FM', 'qc', 'n_clusters_purity_ge_0.5'):.0f} clusters above 0.5 hold "
        f"{h(h36, 'FM', 'qc', 'behaviour_share_in_purity_ge_0.5'):.0%}.",
        "18-43 clusters hold half of the frames at purity 0.14; purest about 0.60 holding 3%",
        "agree",
        verified="With a six-variable state the two analyses give nearly the same numbers. "
                 "A few small clusters are mostly quick circle but together hold a minority "
                 "of the behaviour; with the paper's three variables none exceeds 0.2.",
        own_src="tables/cluster_behaviour__summary.csv, cluster_behaviour_state6__summary.csv",
        j_src=REPORT)
    add("H3", "No cluster collects only attacks",
        f"Paper state (MM): purest {h(h3, 'MM', 'attack', 'max_purity'):.3f}. Six-variable "
        f"state: {h(h36, 'MM', 'attack', 'n_clusters_for_50pct_behaviour'):.0f} clusters hold "
        f"half at purity {h(h36, 'MM', 'attack', 'purity_of_50pct_set'):.3f}; purest "
        f"{h(h36, 'MM', 'attack', 'max_purity'):.2f}",
        "30 clusters hold half of the attack frames at purity 0.03", "agree",
        own_src="tables/cluster_behaviour__summary.csv, cluster_behaviour_state6__summary.csv",
        j_src=REPORT)

    # ---- H4
    add("H4", "Six-variable state against distance alone (quick-circle type; K_1_3 / P_1_3 / "
              "E_1 in split J)",
        f"AP state {aps('J_qc', 'state6', 'FM')} against distance {aps('J_qc', 'dist', 'FM')}; "
        f"bouts {found('J_qc', 'state6', 'FM')} against {found('J_qc', 'dist', 'FM')}. Leave "
        "one trial out (K_1 / P_1 / E_1 unseen): AP "
        + " / ".join(f"{cell(f'LOTO_{tr}_qc', 'state6', 'FM', tr, 'mean_ap'):.3f}"
                     for tr in ("K_1", "P_1", "E_1"))
        + " against "
        + " / ".join(f"{cell(f'LOTO_{tr}_qc', 'dist', 'FM', tr, 'mean_ap'):.3f}"
                     for tr in ("K_1", "P_1", "E_1")),
        "AP 0.506 / 0.473 / 0.020 (K_1_3 / P_1_3 / E_1_1) against 0.092 / 0.152 / 0.007; bouts "
        "31/66 against 25/66 at an F1 threshold (K_1_3 + P_1_3)",
        "agree",
        verified="The state beats distance on every held-out trial. The earlier AP values are "
                 "higher because they are computed on scores smoothed over 0.75 s: this "
                 "run's state reaches 0.45-0.49 (K_1_3) and 0.32-0.39 (P_1_3) at 0.5-1 s, and "
                 "the network on the same six variables 0.58-0.64 and 0.50-0.57. Before "
                 "amendment 1 (frames of 'follow' counted as negatives) P_1_3 was 0.13.",
        guesses="Remaining differences: bin edges, the contact state, the analysis start "
                "(31-91 s against 300 s) and a threshold tuned for F1 instead of a fixed "
                "false rate.",
        own_src="tables/detection_by_trial.csv, tables/detection_rows.csv",
        j_src=f"{V6}/02_abc_main_table__FM__tau25-sm124-prior50__test.csv")
    add("H4", "Infomap clusters do not improve on the states",
        f"AP clusters {aps('J_qc', 'clust6', 'FM')} against states {aps('J_qc', 'state6', 'FM')}"
        f"; bouts {found('J_qc', 'clust6', 'FM')} against {found('J_qc', 'state6', 'FM')}. "
        "Leave one trial out: clusters find fewer bouts on all three held-out trials ("
        + ", ".join(f"{cell(f'LOTO_{tr}_qc', 'clust6', 'FM', tr, 'n_bouts_detected'):.0f} vs "
                    f"{cell(f'LOTO_{tr}_qc', 'state6', 'FM', tr, 'n_bouts_detected'):.0f}"
                    for tr in ("K_1", "P_1", "E_1")) + ")",
        "AP C 0.348 / 0.456 against B 0.506 / 0.473 (tau = 25); pooled C 0.42-0.50 over tau "
        "against B 0.49",
        "agree",
        verified="Holds with the partition fitted without the held-out trial, and for the "
                 "paper state as well (3-variable clusters against 3-variable states).",
        own_src="tables/detection_by_trial.csv",
        j_src=f"{V6}/02_abc_main_table__FM__tau25-sm124-prior50__test.csv")

    # ---- H5
    def arms(task, ps, setting, col, trials):
        out = []
        for arm in ARMS:
            g = h5[(h5.task == task) & (h5.pair_set == ps) & (h5.setting == setting)
                   & (h5.arm == arm) & (h5.split == "test") & h5.trial.isin(trials)]
            out.append(g[col].sum() if col.startswith("n_") else g[col].mean())
        return out

    j_mm = arms("J_attack", "MM", "matched_primary", "n_bouts_detected", ["K_1", "P_1", "E_1"])
    j_ev = h5[(h5.task == "J_attack") & (h5.pair_set == "MM") & (h5.arm == "A0 base")
              & (h5.setting == "matched_primary") & (h5.split == "test")].n_bouts_evaluable.sum()
    j_ap = arms("J_attack", "MM", "matched_primary", "mean_ap", ["K_1", "P_1", "E_1"])
    loto = [sum(arms(f"LOTO_{tr}_attack", "ALL", "matched_primary", "n_bouts_detected", [tr])[k]
                for tr in ("K_1", "P_1", "E_1")) for k in range(4)]
    loto_ev = sum(cell(f"LOTO_{tr}_attack", "mlp:six", "ALL", tr, "n_bouts_evaluable")
                  for tr in ("K_1", "P_1", "E_1"))
    add("H5", "Attack detection rises strongly only when third-fish and temporal-order "
              "variables are combined (four arms: base / + third / + order / + both)",
        "Male-male pair, split J, identical settings: "
        + " / ".join(f"{int(x)}" for x in j_mm) + f" of {int(j_ev)} evaluable bouts; mean AP "
        + " / ".join(f"{x:.2f}" for x in j_ap)
        + ". Leave one trial out, all pairs: " + " / ".join(f"{int(x)}" for x in loto)
        + f" of {int(loto_ev)}.",
        "1 / 4 / 3 / 26 of 60 bouts (B / T / B+seq / T+seq), mean AP 0.085 / 0.075 / 0.111 / "
        "0.292; gradient boosting on both: 31 of 60, AP 0.404",
        "disagree on 'only when combined'; agree that both together is best or tied",
        verified="In this run temporal order alone gives most of the gain and the third fish "
                 "alone a smaller one; the interaction (both - order) - (third - base) is "
                 "zero or negative in bouts on every test trial. The arms were compared with "
                 "the same frames, negatives, seeds, training length and smoothing window. "
                 "The base arm here is already stronger than the earlier base (AP 0.12-0.51 "
                 "against 0.02-0.28 on the male-male pair).",
        guesses="The earlier arms are lookups on products of binned variables, where each "
                "added block multiplies the number of states; a network on continuous "
                "variables can use one block without the other. The earlier design was also "
                "revised while looking at the same test recordings. Neither was tested here. "
                "Realised false rates differ between arms (0.1-1.3 per pair-minute), so bout "
                "counts are not at equal false rates; AP is.",
        own_src="tables/h5_four_arms_by_trial.csv",
        j_src=f"{V8}/06_totals__att__base__test.csv; {V7}__test.csv")

    # ---- H6
    best_at = "mlp:six+third+order"
    add("H6", "On fish absent from training hardly anything is detected (quick-circle type)",
        f"E_1 in split J: {found('J_qc', 'state6', 'FM', ('E_1',))} (state), "
        f"{found('J_qc', 'mlp:six', 'FM', ('E_1',))} (network); training fish on day 3: "
        f"{found('J_qc', 'state6', 'FM', ('K_1', 'P_1'))}. Each trial held out in turn "
        "(state): "
        + ", ".join(f"{tr} {found(f'LOTO_{tr}_qc', 'state6', 'FM', (tr,))}"
                    for tr in ("K_1", "P_1", "E_1")),
        "E_1: 4-5 of 20 bouts; K_1_3 and P_1_3: 26/48 and 5-7/18",
        "disagree in degree",
        verified="Unseen fish are detected at 47-74% of evaluable bouts with the state "
                 "lookup, but at realised false rates of 0.5-1.0 per pair-minute. E_1 has "
                 "the lowest AP in every design: its base rate is 0.2% of frames against 2% "
                 "in K_1, and its AP of 0.05-0.07 is about 25 times chance, no lower a lift "
                 "than on the other trials (8-23 times).",
        guesses="Whether E_1 is low because of its fish, its few bouts or its annotation "
                "cannot be separated with one trial per cell.",
        own_src="tables/detection_by_trial.csv", j_src=f"{V8}/03_results__qc__base__test.csv")
    add("H6", "On fish absent from training hardly anything is detected (attack type)",
        f"E_1 in split J: {found('J_attack', best_at, 'ALL', ('E_1',))} (network with third "
        f"fish and order); training fish on day 3: "
        f"{found('J_attack', best_at, 'ALL', ('K_1', 'P_1'))}. Each trial held out in turn: "
        + ", ".join(f"{tr} {found(f'LOTO_{tr}_attack', best_at, 'ALL', (tr,))}"
                    for tr in ("K_1", "P_1", "E_1")),
        "E_1: 0-3 of 15 bouts; K_1_3 and P_1_3: 6-7/10 and 18-21/35 with both blocks",
        "disagree",
        verified="With temporal-order variables 58-88% of evaluable attack bouts of unseen "
                 "fish are found (realised false rate 0.3-1.1 per pair-minute). Training on "
                 "P_1 alone finds 9/12 on K_1_3 and 8/13 on E_1 across vocabularies.",
        guesses="Model class (network on continuous variables against lookups on binned "
                "states) is the likeliest reason for the difference on E_1; not tested.",
        own_src="tables/detection_by_trial.csv", j_src=f"{V8}/03_results__att__base__test.csv")

    out = args.results / "comparison_with_jingyi.csv"
    with provenance("bc_comparison", args.results, name="bc_comparison") as rec:
        rec.params_from(args)
        rec.input("script", Path(__file__), sha256=bc.sha256(Path(__file__)))
        for name in ("infomap_runs", "pca12__pca", "pca12__bend", "detection_by_trial",
                     "h5_four_arms_by_trial", "cluster_behaviour__summary",
                     "cluster_behaviour_state6__summary"):
            rec.input(f"table:{name}", t / f"{name}.csv", sha256=bc.sha256(t / f"{name}.csv"))
        pd.DataFrame(rows).to_csv(out, index=False)
        rec.output("comparison", out)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
