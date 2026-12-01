"""Independent sparse transition graphs and reproducibly seeded igraph Infomap."""
# isort: skip_file
# Import runtime before igraph to select the approved isolated dependency.

import random
import time

from runtime import CFG, OUT, json_write, np, runs

import igraph as ig
from scipy import sparse


def count_transitions(sequences, n_states, lag=10):
    source, target, weight = [], [], []
    occupancy = np.zeros(n_states, float)
    for sequence in sequences:
        state, segment = sequence["state"], sequence["segment"]
        factor = sequence.get("weight", 1.0)
        occupancy += np.bincount(state[state >= 0], minlength=n_states) * factor
        for lo, hi in runs(state >= 0, segment):
            if "target_index" in sequence:
                start_index = np.arange(lo, hi)
                end_index = sequence["target_index"][lo:hi]
                usable = (end_index > start_index) & (end_index < hi)
                source.append(state[start_index[usable]])
                target.append(state[end_index[usable]])
                weight.append(np.full(usable.sum(), factor))
                continue
            if hi - lo <= lag:
                continue
            source.append(state[lo : hi - lag])
            target.append(state[lo + lag : hi])
            weight.append(np.full(hi - lo - lag, factor))
    if not source:
        return sparse.csr_matrix((n_states, n_states)), occupancy
    matrix = sparse.coo_matrix(
        (np.concatenate(weight), (np.concatenate(source), np.concatenate(target))),
        shape=(n_states, n_states),
    ).tocsr()
    matrix.eliminate_zeros()
    return matrix, occupancy


def fit_graph(key, sequences, n_states=8000, lag=10, seed=20261114):
    """Serialize identical fit keys while allowing independent fits in parallel."""
    import os

    folder = OUT / "models" / "graphs"
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / f"{key}.lock"
    while True:
        try:
            with lock.open("x") as handle:
                handle.write(str(os.getpid()))
            break
        except FileExistsError:
            time.sleep(5)
    try:
        return _fit_graph_unlocked(key, sequences, n_states, lag, seed)
    finally:
        lock.unlink()


def _fit_graph_unlocked(key, sequences, n_states=8000, lag=10, seed=20261114):
    folder = OUT / "models" / "graphs"
    folder.mkdir(parents=True, exist_ok=True)
    meta, partition_path = folder / f"{key}.json", folder / f"{key}.npz"
    if meta.exists() and partition_path.exists():
        import json

        with np.load(partition_path) as source:
            mapping = source["mapping"]
        return mapping, json.loads(meta.read_text())
    start = time.perf_counter()
    matrix, occupancy = count_transitions(sequences, n_states, lag)
    original = float(matrix.sum())
    keep = np.asarray(matrix.sum(axis=1)).ravel() > 0
    while True:
        selected = matrix[keep][:, keep]
        next_keep = np.asarray(selected.sum(axis=1)).ravel() > 0
        if next_keep.all() or not len(next_keep):
            break
        where = np.flatnonzero(keep)
        keep[where[~next_keep]] = False
    states = np.flatnonzero(keep)
    mapping = np.full(n_states, -1, np.int32)
    summary = {
        "key": key,
        "seed": seed,
        "infomap_trials": CFG["paper"]["infomap_trials"],
        "lag_samples": lag,
        "occupied_states": int(np.count_nonzero(occupancy)),
        "observations_weighted": float(occupancy.sum()),
        "transitions": original,
        "retained_states": len(states),
        "lost_transition_mass": float(1 - selected.sum() / original) if original else np.nan,
    }
    if not len(states):
        summary.update(clusters=0, largest_state_fraction=np.nan, largest_time_fraction=np.nan)
    else:
        counts = selected.tocoo()
        print(
            key, "fitting", len(states), "states", len(counts.data), "edges, 500 trials", flush=True
        )
        totals = np.asarray(selected.sum(axis=1)).ravel()
        probabilities = counts.data / totals[counts.row]
        graph = ig.Graph(
            n=len(states),
            edges=list(zip(counts.row.tolist(), counts.col.tolist(), strict=True)),
            directed=True,
        )
        ig.set_random_number_generator(random)
        random.seed(seed)
        result = graph.community_infomap(
            edge_weights=probabilities.tolist(), trials=CFG["paper"]["infomap_trials"]
        )
        member = np.asarray(result.membership)
        mapping[states] = member
        sizes = np.bincount(member)
        mass = np.bincount(member, weights=occupancy[states])
        p = counts.data / counts.data.sum()
        outgoing = np.bincount(counts.row, weights=p, minlength=len(states))
        incoming = np.bincount(counts.col, weights=p, minlength=len(states))
        within = member[counts.row] == member[counts.col]
        marginal = float(
            np.dot(np.bincount(member, weights=outgoing), np.bincount(member, weights=incoming))
        )
        summary.update(
            clusters=len(sizes),
            largest_state_fraction=float(sizes.max() / len(states)),
            largest_time_fraction=float(mass.max() / occupancy.sum()),
            singleton_clusters=int((sizes == 1).sum()),
            weak_components=len(graph.connected_components(mode="weak")),
            strong_components=len(graph.connected_components(mode="strong")),
            code_length=float(result.codelength),
            within_retention=float(p[within].sum()),
            independent_retention=marginal,
            retention_excess=float(p[within].sum() - marginal),
            mutual_information_bits=float(
                np.sum(p * np.log2(p / (outgoing[counts.row] * incoming[counts.col])))
            ),
            transitions_per_occupied_state=original / max(1, np.count_nonzero(occupancy)),
        )
    summary["elapsed_s"] = time.perf_counter() - start
    np.savez_compressed(partition_path, mapping=mapping, occupancy=occupancy)
    json_write(meta, summary)
    print(
        key, "clusters", summary["clusters"], "seconds", round(summary["elapsed_s"], 2), flush=True
    )
    return mapping, summary
