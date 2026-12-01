"""Behavior enrichment and regime occupancy of fixed training-only partitions."""

import hashlib
from collections import defaultdict

from geometry import paper_state
from inputs import PAIRS
from model_data import record, support
from runtime import ALL, OUT, TRAIN, json_write, np, table


def nearest(times, query):
    right = np.minimum(np.searchsorted(times, query), len(times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(times[left] - query) < np.abs(times[right] - query), left, right)


def graph_key(kind, pair):
    if kind == "paper3":
        return f"Q1_{pair}_tau0.10"
    signature = hashlib.sha256("|".join(sorted(TRAIN)).encode()).hexdigest()[:12]
    return f"detection_{pair}_{kind}_{signature}"


def run():
    rows, summaries, regimes, regime_summary, pending = [], [], [], [], []
    for pair, target in (("FM", "quick_circle"), ("MM", "attack")):
        for kind in ("paper3", "cluster3", "cluster6"):
            key = graph_key(kind, pair)
            path = OUT / "models/graphs" / f"{key}.npz"
            if not path.exists():
                pending.append(key)
                continue
            with np.load(path) as source:
                mapping = source["mapping"]
            nclusters = int(mapping.max()) + 1
            aggregate = {}
            for short in ALL:
                data = record(short)
                labels, valid = support(short, target)
                if kind == "paper3":
                    with np.load(OUT / "derived" / f"{short}_features.npz") as source:
                        states = np.stack(
                            [paper_state(source["paper_values"][:, p]) for p in range(4)], axis=1
                        )
                        times = source["paper_times"]
                    source_index = nearest(data["times"], times)
                else:
                    states = data["state3" if kind == "cluster3" else "state6"]
                    source_index = np.arange(len(states))
                split = (
                    "training"
                    if short in TRAIN
                    else "same_trio_test"
                    if short[0] in "KP"
                    else "unseen_trio_test"
                )
                counts = np.zeros(nclusters)
                positives = np.zeros(nclusters)
                eligible_frames = eligible_positive_frames = 0.0
                bout_sets = defaultdict(set)
                regime_counts = np.zeros(nclusters)
                regime_total = regime_unknown = 0.0
                for p in range(2) if pair == "FM" else range(2, 4):
                    state = states[:, p]
                    cluster = np.where(state >= 0, mapping[np.maximum(state, 0)], -1)
                    candidate = valid[source_index, p] & (state >= 0)
                    keep = candidate & (cluster >= 0)
                    weight = 1 if pair == "FM" else 0.5
                    eligible_frames += candidate.sum() * weight
                    eligible_positive_frames += (candidate & labels[source_index, p]).sum() * weight
                    counts += np.bincount(cluster[keep], minlength=nclusters) * weight
                    positives += (
                        np.bincount(cluster[keep & labels[source_index, p]], minlength=nclusters)
                        * weight
                    )
                    for event in data["bouts"].itertuples():
                        if (
                            event.family != target
                            or event.actor < 0
                            or set(PAIRS[p]) != {event.actor, event.target}
                        ):
                            continue
                        selected = (
                            keep & (source_index >= event.start) & (source_index < event.stop)
                        )
                        for c in np.unique(cluster[selected]):
                            bout_sets[c].add(event.bout_id)
                    if kind == "paper3":
                        with np.load(
                            OUT / "derived" / f"{short}_pair{min(p, 2)}_regime.npz"
                        ) as source:
                            in_regime = (source["mask"] == 1) & (state >= 0)
                        regime_total += in_regime.sum() * weight
                        regime_unknown += (in_regime & (cluster < 0)).sum() * weight
                        regime_counts += (
                            np.bincount(cluster[in_regime & (cluster >= 0)], minlength=nclusters)
                            * weight
                        )
                aggregate[short] = (
                    counts,
                    positives,
                    bout_sets,
                    split,
                    eligible_frames,
                    eligible_positive_frames,
                )
                if kind == "paper3":
                    for c in np.flatnonzero(regime_counts):
                        regimes.append(
                            {
                                "recording": short,
                                "split": split,
                                "pair_type": pair,
                                "cluster": c,
                                "frames_weighted": regime_counts[c],
                                "total_regime_frames": regime_total,
                            }
                        )
                    ranked = np.sort(regime_counts)[::-1]
                    regime_summary.append(
                        {
                            "recording": short,
                            "split": split,
                            "pair_type": pair,
                            "regime_frames_weighted": regime_total,
                            "unmapped_regime_frames": regime_unknown,
                            "occupied_clusters": int((ranked > 0).sum()),
                            "clusters_covering_95pct": int(
                                np.searchsorted(np.cumsum(ranked), 0.95 * regime_total) + 1
                            )
                            if regime_total and ranked.sum() >= 0.95 * regime_total
                            else np.nan,
                        }
                    )
            for group in [*ALL, "training", "same_trio_test", "unseen_trio_test"]:
                selected = [
                    name for name, item in aggregate.items() if name == group or item[3] == group
                ]
                counts = sum(aggregate[name][0] for name in selected)
                positives = sum(aggregate[name][1] for name in selected)
                eligible_frames = sum(aggregate[name][4] for name in selected)
                eligible_positive_frames = sum(aggregate[name][5] for name in selected)
                prevalence = positives.sum() / counts.sum() if counts.sum() else np.nan
                for c in np.flatnonzero(counts):
                    events = set().union(*(aggregate[name][2][c] for name in selected))
                    positive_recordings = {e.split(":")[0] for e in events}
                    rows.append(
                        {
                            "group": group,
                            "pair_type": pair,
                            "target": target,
                            "partition": kind,
                            "graph_key": key,
                            "cluster": c,
                            "frames_weighted": counts[c],
                            "positive_frames_weighted": positives[c],
                            "target_fraction": positives[c] / counts[c],
                            "chance_prevalence": prevalence,
                            "enrichment_over_chance": positives[c] / counts[c] / prevalence
                            if prevalence
                            else np.nan,
                            "positive_bouts": len(events),
                            "positive_recordings": len(positive_recordings),
                            "positive_trials": len(
                                {r.rsplit("_", 1)[0] for r in positive_recordings}
                            ),
                        }
                    )
                ranked = np.sort(positives)[::-1]
                summaries.append(
                    {
                        "group": group,
                        "pair_type": pair,
                        "target": target,
                        "partition": kind,
                        "occupied_clusters": int((counts > 0).sum()),
                        "target_occupied_clusters": int((positives > 0).sum()),
                        "positive_frames_weighted": positives.sum(),
                        "eligible_frames_weighted": eligible_frames,
                        "eligible_positive_frames_weighted": eligible_positive_frames,
                        "unmapped_positive_frames_weighted": eligible_positive_frames
                        - positives.sum(),
                        "chance_prevalence": prevalence,
                        **{
                            f"clusters_covering_{q}pct_target": int(
                                np.searchsorted(
                                    np.cumsum(ranked), q / 100 * eligible_positive_frames
                                )
                                + 1
                            )
                            if eligible_positive_frames
                            and ranked.sum() >= q / 100 * eligible_positive_frames
                            else np.nan
                            for q in (50, 90, 95)
                        },
                    }
                )
            print(pair, kind, "enrichment complete", flush=True)
    table("cluster_behavior_enrichment", rows)
    table("cluster_behavior_spread", summaries)
    table("regime_cluster_occupancy", regimes)
    table("regime_cluster_coverage", regime_summary)
    json_write(
        OUT / "results/cluster_enrichment_status.json",
        {"complete": not pending, "pending_partitions": pending},
    )


if __name__ == "__main__":
    run()
