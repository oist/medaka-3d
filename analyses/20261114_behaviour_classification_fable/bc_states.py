"""Pair variables, microstates, transition matrices and Infomap.

Written from the Methods of O'Shaughnessy et al. (PRX Life 2, 043006, 2024)
and the authors' released scripts (bin edges, row normalisation, removal of
unvisited states, igraph call), not from any earlier analysis of this dataset.

Conventions (ours where the paper leaves the sign open):

* heading of a fish: pectoral -> mouth, projected on the horizontal (XY) plane;
* ``theta_i``: signed horizontal angle from the bearing "pectoral of i ->
  pectoral of j" to the heading of i, wrapped to [-pi, pi), counter-clockwise
  positive seen from above (+Z up). 0 = i faces j, +-pi = i faces away;
* ``D``: 3D distance between the two pectoral points (mm);
* mirror image of a configuration: (theta_i, theta_j) -> (-theta_i, -theta_j).
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import bc_common as bc
import numpy as np
from scipy import sparse

TWO_PI = 2.0 * np.pi


def wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


class Recording:
    """Derived arrays of one recording (see s02_build_dataset.py)."""

    def __init__(self, cfg: dict, name: str):
        self.name = name
        self.cfg = cfg
        self.path = Path(cfg["local_stage"]) / "derived" / "dataset" / f"{name}.npz"
        self._cache: dict[str, np.ndarray] = {}
        self.n = len(self["times"])
        self.labels = [str(x) for x in self["labels"]]
        self.dt = float(self["dt"])
        self.post = self["post_start"]

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._cache:
            with np.load(self.path) as z:
                self._cache[key] = z[key]
        return self._cache[key]

    def pose(self, version: str) -> np.ndarray:
        if version == "sg":
            return self["pose_sg"]
        if version == "raw":
            out = self["pose_raw"].copy()
            out[~self["raw_ok"]] = np.nan
            return out
        raise ValueError(version)

    def velocity(self, version: str) -> np.ndarray:
        """Velocity of the pectoral point (mm/s), (n, fish, 3).

        'sg': derivative of the Savitzky-Golay fit. 'raw': central difference
        over +-1 frame of the triangulated positions, nothing filled or smoothed.
        """
        if version == "sg":
            return self["velocity_sg"].astype(np.float64)
        if version == "raw":
            p = self.pose("raw")[:, :, 1].astype(np.float64)
            out = np.full(p.shape, np.nan)
            out[1:-1] = (p[2:] - p[:-2]) / (2.0 * self.dt)
            return out
        raise ValueError(version)

    def start_mask(self, start: str) -> np.ndarray:
        """Frames inside the analysis window: '300s' (delivery policy) or 'reviewer'."""
        if start == "300s":
            return self.post
        if start == "reviewer":
            return np.arange(self.n) >= int(self["reviewer_start_frame"])
        raise ValueError(start)


def pair_variables(pose_i: np.ndarray, pose_j: np.ndarray) -> dict[str, np.ndarray]:
    """Variables of the ordered pair (i, j); poses are (n, 3 nodes, 3), NaN where unusable."""
    d = (pose_j[:, 1] - pose_i[:, 1]).astype(np.float64)
    bearing = np.arctan2(d[:, 1], d[:, 0])
    hi = (pose_i[:, 0] - pose_i[:, 1]).astype(np.float64)
    hj = (pose_j[:, 0] - pose_j[:, 1]).astype(np.float64)
    return {
        "D": np.linalg.norm(d, axis=1),
        "dxy": np.hypot(d[:, 0], d[:, 1]),
        "dz": d[:, 2],
        "theta_i": wrap(np.arctan2(hi[:, 1], hi[:, 0]) - bearing),
        "theta_j": wrap(np.arctan2(hj[:, 1], hj[:, 0]) - bearing - np.pi),
    }


def ordered_pairs(pair_type: str) -> list[tuple[int, int]]:
    """Fish index pairs (i, j) with labels F=0, M1=1, M2=2.

    'FM': the male is i and the female j (two pairs per recording).
    'MM': both orderings of the two males (one physical pair, counted twice
    for learning; never counted twice in an evaluation).
    """
    if pair_type == "FM":
        return [(1, 0), (2, 0)]
    if pair_type == "MM":
        return [(1, 2), (2, 1)]
    if pair_type == "ALL":
        return [(1, 0), (2, 0), (1, 2), (2, 1)]
    raise ValueError(pair_type)


class Grid:
    """Uniform microstate grid over (theta_i, theta_j, D)."""

    def __init__(self, n_theta: int = 20, n_d: int = 20, d_max_mm: float = 200.0):
        self.n_theta, self.n_d, self.d_max = int(n_theta), int(n_d), float(d_max_mm)
        self.n_states = self.n_theta * self.n_theta * self.n_d

    def spec(self) -> dict:
        return {"n_theta": self.n_theta, "n_d": self.n_d, "d_max_mm": self.d_max}

    def index(self, v: dict[str, np.ndarray], d_limit_mm: float | None = None) -> np.ndarray:
        """State index per frame, -1 where a variable is missing or D is out of range."""
        ti = np.floor((v["theta_i"] + np.pi) / TWO_PI * self.n_theta)
        tj = np.floor((v["theta_j"] + np.pi) / TWO_PI * self.n_theta)
        dd = np.floor(v["D"] / self.d_max * self.n_d)
        ok = np.isfinite(ti) & np.isfinite(tj) & np.isfinite(dd) & (dd < self.n_d) & (dd >= 0)
        if d_limit_mm is not None:
            ok &= v["D"] < d_limit_mm
        ti = np.clip(np.nan_to_num(ti), 0, self.n_theta - 1).astype(np.int64)
        tj = np.clip(np.nan_to_num(tj), 0, self.n_theta - 1).astype(np.int64)
        dd = np.clip(np.nan_to_num(dd), 0, self.n_d - 1).astype(np.int64)
        s = (ti * self.n_theta + tj) * self.n_d + dd
        return np.where(ok, s, -1)

    def unravel(self, s: np.ndarray):
        dd = s % self.n_d
        tj = (s // self.n_d) % self.n_theta
        ti = s // (self.n_d * self.n_theta)
        return ti, tj, dd

    def mirror(self, s: np.ndarray) -> np.ndarray:
        """Index of the left-right mirror image of each state."""
        ti, tj, dd = self.unravel(np.asarray(s))
        return ((self.n_theta - 1 - ti) * self.n_theta + (self.n_theta - 1 - tj)) * self.n_d + dd


def state_series(
    recs: list[Recording],
    pair_type: str,
    grid: Grid,
    *,
    version: str = "sg",
    start: str = "300s",
    d_limit_mm: float | None = None,
    partner_shift: np.random.Generator | None = None,
    frames: str = "own",
) -> list[np.ndarray]:
    """One state sequence per (recording, ordered pair); -1 outside the usable set.

    ``partner_shift``: surrogate that circularly shifts fish j in time by a
    random lag of at least 60 s, keeping each fish's own motion and removing
    the interaction.

    ``frames``: 'own' uses every frame the pose version has; 'common' keeps
    only the frames on which the state exists in both pose versions ('sg' and
    'raw'), so the two versions are compared on identical frames.
    """
    if frames not in ("own", "common"):
        raise ValueError(frames)
    if frames == "common" and partner_shift is not None:
        raise ValueError("The common-frame comparison is defined for the plain series only")
    out = []
    for r in recs:
        pose = r.pose(version)
        other = r.pose("raw" if version == "sg" else "sg") if frames == "common" else None
        window = r.start_mask(start)
        for i, j in ordered_pairs(pair_type):
            pj = pose[:, j]
            if partner_shift is not None:
                lo = round(60.0 / r.dt)
                pj = np.roll(pj, int(partner_shift.integers(lo, r.n - lo)), axis=0)
            s = grid.index(pair_variables(pose[:, i], pj), d_limit_mm)
            if other is not None:
                s_other = grid.index(pair_variables(other[:, i], other[:, j]), d_limit_mm)
                s = np.where(s_other >= 0, s, -1)
            out.append(np.where(window, s, -1))
    return out


def state6_series(recs: list[Recording], pair_type: str, start: str = "300s") -> list[np.ndarray]:
    """Six-variable state sequences (see bc_detect.state6_index) per ordered pair."""
    import bc_detect as bd

    out = []
    for r in recs:
        pose = r.pose("sg")
        speed = np.linalg.norm(r["velocity_sg"].astype(np.float64), axis=-1)
        window = r.start_mask(start)
        for i, j in ordered_pairs(pair_type):
            v = pair_variables(pose[:, i], pose[:, j])
            v["v_i"], v["v_j"] = speed[:, i], speed[:, j]
            out.append(np.where(window, bd.state6_index(v), -1))
    return out


def transition_counts(series: list[np.ndarray], tau: int, n_states: int) -> sparse.csr_matrix:
    """Counts of s(t) -> s(t+tau) over every frame t with both ends usable."""
    rows, cols = [], []
    for s in series:
        a, b = s[:-tau], s[tau:]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok])
        cols.append(b[ok])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sparse.coo_matrix(
        (np.ones(rows.size, np.float64), (rows, cols)), shape=(n_states, n_states)
    ).tocsr()


def permute_in_time(series: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Null N1: usable states of each sequence permuted in time (occupancy kept)."""
    out = []
    for s in series:
        t = s.copy()
        ok = np.flatnonzero(t >= 0)
        t[ok] = t[rng.permutation(ok)]
        out.append(t)
    return out


def thin(series: list[np.ndarray], fraction: float, block: int, rng) -> list[np.ndarray]:
    """Keep a random fraction of contiguous blocks (data-amount axis); the rest become -1."""
    if fraction >= 1.0:
        return series
    out = []
    for s in series:
        n_blocks = int(np.ceil(s.size / block))
        keep = rng.random(n_blocks) < fraction
        mask = np.repeat(keep, block)[: s.size]
        out.append(np.where(mask, s, -1))
    return out


def run_infomap(counts: sparse.csr_matrix, trials: int, seed: int) -> dict:
    """Infomap (igraph) on the row-normalised transition matrix, as in the paper.

    States without outgoing transitions are removed (rows and columns), the
    rest is row-normalised, and the directed weighted graph is clustered with
    ``Graph.community_infomap(edge_weights, trials)``. igraph draws from
    Python's ``random``; it is seeded here on every call.
    """
    import igraph

    out_deg = np.asarray(counts.sum(axis=1)).ravel()
    keep = np.flatnonzero(out_deg > 0)
    c = counts[keep][:, keep].tocsr()
    row = np.asarray(c.sum(axis=1)).ravel()
    # A kept state may only ever lead to removed states; drop until closed.
    while (row == 0).any():
        sub = np.flatnonzero(row > 0)
        keep, c = keep[sub], c[sub][:, sub].tocsr()
        row = np.asarray(c.sum(axis=1)).ravel()
    t = sparse.diags(1.0 / row) @ c
    coo = t.tocoo()
    g = igraph.Graph(n=len(keep), edges=list(zip(coo.row.tolist(), coo.col.tolist(), strict=True)),
                     directed=True)
    g.es["weight"] = coo.data.tolist()
    random.seed(seed)
    t0 = time.time()
    comm = g.community_infomap(edge_weights="weight", trials=trials)
    seconds = time.time() - t0
    return {
        "states": keep,
        "membership": np.asarray(comm.membership, np.int32),
        "codelength": float(comm.codelength),
        "seconds": seconds,
        "trials": int(trials),
        "seed": int(seed),
        "igraph": igraph.__version__,
        "n_edges": int(coo.nnz),
        "counts_kept": c,
    }


def partition_metrics(result: dict, tau_s: float) -> dict:
    """Partition summaries that do not depend on Infomap's internal code."""
    c = result["counts_kept"]
    m = result["membership"]
    occ = np.asarray(c.sum(axis=1)).ravel()
    occ = occ / occ.sum()
    k = int(m.max()) + 1
    mass = np.bincount(m, weights=occ, minlength=k)
    order = np.argsort(-mass)
    cum = np.cumsum(mass[order])
    coo = c.tocoo()
    stay = float(coo.data[m[coo.row] == m[coo.col]].sum() / coo.data.sum())
    stay_chance = float((mass**2).sum())
    nz = mass[mass > 0]
    sizes = np.bincount(m, minlength=k)
    return {
        "n_states_visited": len(m),
        "n_clusters": k,
        "n_clusters_95pct_time": int(np.searchsorted(cum, 0.95) + 1),
        "effective_clusters": float(np.exp(-(nz * np.log(nz)).sum())),
        "largest_cluster_time_fraction": float(mass.max()),
        "largest_cluster_state_fraction": float(sizes.max() / len(m)),
        "n_singleton_clusters": int((sizes == 1).sum()),
        "retention": stay,
        "retention_chance": stay_chance,
        "retention_excess": stay - stay_chance,
        "codelength_bits": result["codelength"],
        "tau_s": tau_s,
        "n_transitions": float(coo.data.sum()),
        "n_edges": result["n_edges"],
        "median_transitions_per_state": float(np.median(np.asarray(c.sum(axis=1)).ravel())),
    }


def implied_timescales(counts_kept: sparse.csr_matrix, tau_s: float, k: int = 8) -> list[float]:
    """-tau / ln|lambda_k| for the leading non-trivial eigenvalues of T (seconds)."""
    from scipy.sparse.linalg import eigs

    row = np.asarray(counts_kept.sum(axis=1)).ravel()
    t = (sparse.diags(1.0 / row) @ counts_kept).T.tocsc()
    try:
        vals = eigs(t, k=min(k + 1, t.shape[0] - 2), which="LM", return_eigenvectors=False,
                    maxiter=5000)
    except Exception:
        return []
    mags = np.sort(np.abs(vals))[::-1][1:]
    mags = mags[(mags > 0) & (mags < 1)]
    return [float(-tau_s / np.log(x)) for x in mags]


def load_recordings(cfg: dict, names: list[str]) -> list[Recording]:
    return [Recording(cfg, n) for n in names]


def names_with_role(cfg: dict, *roles: str) -> list[str]:
    return [n for n, rc in cfg["recordings"].items() if rc["role"] in roles]


def short(name: str) -> str:
    """'20251225_K_1_1_FCMC' -> 'K_1_1'."""
    return "_".join(map(str, bc.ExperimentId.parse(name).trial_key)) + f"_{name.split('_')[3]}"


def trial_name(name: str) -> str:
    """'20251225_K_1_1_FCMC' -> 'K_1' (the independent unit)."""
    return "_".join(map(str, bc.trial_of(name)))


def partition_key(names: list[str]) -> str:
    """Key of the Infomap partition fitted on a set of recordings (job id suffix)."""
    return "-".join(sorted(short(n) for n in names))


__all__ = [
    "Grid",
    "Recording",
    "bc",
    "implied_timescales",
    "load_recordings",
    "names_with_role",
    "ordered_pairs",
    "pair_variables",
    "partition_key",
    "partition_metrics",
    "permute_in_time",
    "run_infomap",
    "short",
    "state6_series",
    "state_series",
    "thin",
    "transition_counts",
    "trial_name",
    "wrap",
]
