"""Detection features, detectors and the fixed evaluation rules.

Units. A recording holds three unordered pairs: (F, M1), (F, M2), (M1, M2).
Models score *directed* pairs with a male actor (M -> F once per female-male
pair, both orders for the male-male pair). The score of an unordered pair is
the maximum over its directed scores, so a male-male bout is never counted
twice. A frame of a pair is *usable* when both fish have a complete smoothed
pose and the frame lies in the analysis window; the third fish and all
window features are allowed to be missing (flagged, imputed), so every model
is evaluated on exactly the same frames.

Evaluation rules (fixed by the request):

* average precision per recording over the usable frames of the evaluated
  pairs, with the chance level = fraction of positive frames;
* a false-detection interval is a maximal run of consecutive usable frames
  with score >= threshold that contains no annotated frame of the behaviour;
* the threshold is the lowest one giving at most 0.5 false-detection intervals
  per pair and minute on the training side (out-of-fold scores; the folds are
  trials wherever the training set has more than one, see s05_detection.py);
* a detector is the per-frame score averaged over a centred window; the window
  is chosen per behaviour group and model from ``SMOOTH_GRID_S`` on the
  training side only (most out-of-fold bouts detected at that threshold), and
  the result of every window, including none, is written next to it;
* an annotated bout is evaluable if it has at least one usable frame and is
  detected if at least half of its usable frames reach the threshold.
"""

from __future__ import annotations

from pathlib import Path

import bc_common as bc
import bc_states as bs
import numpy as np
import pandas as pd

UNORDERED = [(0, 1), (0, 2), (1, 2)]
PAIR_NAME = {(0, 1): "F-M1", (0, 2): "F-M2", (1, 2): "M1-M2"}
W_HALF_S = 0.5  # half-window of the closest-approach and peak-speed features
H_S = 0.2  # lag of the reaction features


def directed_of(pair: tuple[int, int]) -> list[tuple[int, int]]:
    """Directed (actor, target) pairs with a male actor inside an unordered pair."""
    a, b = pair
    return [(b, a)] if a == 0 else [(a, b), (b, a)]


def third(i: int, j: int) -> int:
    return 3 - i - j


def shift(x: np.ndarray, k: int) -> np.ndarray:
    """x(t + k), NaN outside the recording."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    if k == 0:
        out[:] = x
    elif k > 0:
        out[:-k] = x[k:]
    else:
        out[-k:] = x[:k]
    return out


def window_extreme(x: np.ndarray, half: int, mode: str):
    """Extreme of x over [t-half, t+half] and its offset in frames (NaN-aware)."""
    sign = 1.0 if mode == "max" else -1.0
    best = np.full(x.shape, -np.inf)
    arg = np.zeros(x.shape, np.float64)
    for k in range(-half, half + 1):
        y = sign * shift(x, k)
        better = np.nan_to_num(y, nan=-np.inf) > best
        best = np.where(better, y, best)
        arg = np.where(better, k, arg)
    none = ~np.isfinite(best)
    best, arg = sign * best, arg
    best[none], arg[none] = np.nan, np.nan
    return best, arg


def cumulative_angle(p_actor: np.ndarray, p_centre: np.ndarray, spans: dict[str, tuple[int, int]]):
    """Signed horizontal angle swept by the actor around the centre over frame spans.

    Returns {name: (angle, coverage)} for spans given as (lo, hi) frame offsets.
    """
    d = (p_actor - p_centre).astype(np.float64)
    beta = np.arctan2(d[:, 1], d[:, 0])
    step = bs.wrap(np.diff(beta, prepend=np.nan))
    ok = np.isfinite(step)
    c = np.concatenate([[0.0], np.cumsum(np.where(ok, step, 0.0))])
    cv = np.concatenate([[0.0], np.cumsum(ok.astype(np.float64))])
    n = len(beta)
    t = np.arange(n)
    out = {}
    for name, (lo, hi) in spans.items():
        a = np.clip(t + lo, 0, n)
        b = np.clip(t + hi + 1, 0, n)
        out[name] = (c[b] - c[a], (cv[b] - cv[a]) / (hi - lo + 1))
    return out


STATE6_EDGES = {
    "dxy": [0, 8, 16, 24, 32, 48, 80, 130, np.inf],
    "dz": [-np.inf, -30, -10, 10, 30, np.inf],
    "speed": [0, 15, 50, 120, np.inf],
}
STATE6_N_THETA = 8
STATE6_SHAPE = (8, 5, 8, 8, 4, 4)
STATE6_N = int(np.prod(STATE6_SHAPE))


def state6_index(v: dict[str, np.ndarray]) -> np.ndarray:
    """Six-variable state (dxy, dz, theta_i, theta_j, speed_i, speed_j); -1 if missing.

    Theta bins are 45 degrees wide and centred on 0 (facing), +-45, ..., 180.
    """

    def digit(x, edges):
        return np.clip(np.digitize(np.nan_to_num(x), edges) - 1, 0, len(edges) - 2)

    def theta_bin(t):
        return np.floor(((np.nan_to_num(t) + np.pi + np.pi / 8) % bs.TWO_PI) / (np.pi / 4)).astype(
            np.int64
        ) % 8

    parts = [
        digit(v["dxy"], STATE6_EDGES["dxy"]),
        digit(v["dz"], STATE6_EDGES["dz"]),
        theta_bin(v["theta_i"]),
        theta_bin(v["theta_j"]),
        digit(v["v_i"], STATE6_EDGES["speed"]),
        digit(v["v_j"], STATE6_EDGES["speed"]),
    ]
    ok = np.ones(len(parts[0]), bool)
    for key in ("dxy", "dz", "theta_i", "theta_j", "v_i", "v_j"):
        ok &= np.isfinite(v[key])
    s = np.ravel_multi_index(parts, STATE6_SHAPE)
    return np.where(ok, s, -1)


BLOCKS = {
    "dist": ["logD"],
    "six": ["log_dxy", "dz", "sin_ti", "cos_ti", "sin_tj", "cos_tj", "log_vi", "log_vj"],
    "third": [
        "log_Dik", "log_Djk", "dz_ik", "dz_jk", "sin_tki", "cos_tki", "sin_tkj", "cos_tkj",
        "sin_tik", "cos_tik", "sin_tjk", "cos_tjk", "log_vk", "k_missing",
    ],
    "order": [
        "log_minD", "t_minD", "log_peak_vi", "log_peak_vj", "lag_peak_ij", "closing_speed",
        "vi_towards_j", "dvj_reaction", "abs_dtheta_j", "dD_after", "circ_ij_past1",
        "circ_ij_past2", "circ_ij_centre", "circ_ij_cov",
    ],
    "order_third": [
        "circ_ik_past1", "circ_ik_past2", "circ_jk_past1", "circ_jk_past2", "log_minDik",
        "log_minDjk", "log_peak_vk", "lag_peak_ik", "circ_k_cov",
    ],
}


def directed_table(
    r: bs.Recording, i: int, j: int, start: str = "300s", version: str = "sg"
) -> dict[str, np.ndarray]:
    """All variables of the directed pair (i -> j) of one recording.

    ``version``: pose version, 'sg' (primary) or 'raw' (nothing filled or
    smoothed; speed from a +-1 frame central difference).
    """
    pose = r.pose(version)
    vel = r.velocity(version)
    k = third(i, j)
    speed = np.linalg.norm(vel, axis=-1)
    v = bs.pair_variables(pose[:, i], pose[:, j])
    v["v_i"], v["v_j"] = speed[:, i], speed[:, j]
    usable = (
        np.isfinite(v["D"]) & np.isfinite(v["theta_i"]) & np.isfinite(v["theta_j"])
        & np.isfinite(v["v_i"]) & np.isfinite(v["v_j"]) & r.start_mask(start)
    )
    half, h = round(W_HALF_S / r.dt), round(H_S / r.dt)
    one, two = round(1.0 / r.dt), round(2.0 / r.dt)
    f: dict[str, np.ndarray] = {}
    f["logD"] = np.log1p(v["D"])
    f["log_dxy"], f["dz"] = np.log1p(v["dxy"]), v["dz"] / 10.0
    f["sin_ti"], f["cos_ti"] = np.sin(v["theta_i"]), np.cos(v["theta_i"])
    f["sin_tj"], f["cos_tj"] = np.sin(v["theta_j"]), np.cos(v["theta_j"])
    f["log_vi"], f["log_vj"] = np.log1p(v["v_i"]), np.log1p(v["v_j"])
    # Third fish, instantaneous.
    vik = bs.pair_variables(pose[:, i], pose[:, k])
    vjk = bs.pair_variables(pose[:, j], pose[:, k])
    f["log_Dik"], f["log_Djk"] = np.log1p(vik["D"]), np.log1p(vjk["D"])
    f["dz_ik"], f["dz_jk"] = vik["dz"] / 10.0, vjk["dz"] / 10.0
    f["sin_tki"], f["cos_tki"] = np.sin(vik["theta_j"]), np.cos(vik["theta_j"])
    f["sin_tkj"], f["cos_tkj"] = np.sin(vjk["theta_j"]), np.cos(vjk["theta_j"])
    f["sin_tik"], f["cos_tik"] = np.sin(vik["theta_i"]), np.cos(vik["theta_i"])
    f["sin_tjk"], f["cos_tjk"] = np.sin(vjk["theta_i"]), np.cos(vjk["theta_i"])
    f["log_vk"] = np.log1p(speed[:, k])
    f["k_missing"] = (~np.isfinite(vik["D"])).astype(np.float64)
    # Temporal order inside the pair.
    min_d, t_min = window_extreme(v["D"], half, "min")
    peak_i, t_pi = window_extreme(v["v_i"], half, "max")
    peak_j, t_pj = window_extreme(v["v_j"], half, "max")
    f["log_minD"], f["t_minD"] = np.log1p(min_d), t_min * r.dt
    f["log_peak_vi"], f["log_peak_vj"] = np.log1p(peak_i), np.log1p(peak_j)
    f["lag_peak_ij"] = (t_pi - t_pj) * r.dt
    q = max(h // 2, 1)
    f["closing_speed"] = -(shift(v["D"], q) - shift(v["D"], -q)) / (2 * q * r.dt) / 100.0
    d = (pose[:, j, 1] - pose[:, i, 1]).astype(np.float64)
    unit = d / np.linalg.norm(d, axis=1, keepdims=True)
    f["vi_towards_j"] = (vel[:, i] * unit).sum(axis=1) / 100.0
    f["dvj_reaction"] = (shift(v["v_j"], h) - shift(v["v_j"], -h)) / 100.0
    f["abs_dtheta_j"] = np.abs(bs.wrap(shift(v["theta_j"], h) - shift(v["theta_j"], -h)))
    f["dD_after"] = (shift(v["D"], 2 * h) - v["D"]) / 10.0
    spans = {"past1": (-one, 0), "past2": (-two, 0), "centre": (-one, one)}
    c = cumulative_angle(pose[:, i, 1], pose[:, j, 1], spans)
    f["circ_ij_past1"], f["circ_ij_past2"] = np.abs(c["past1"][0]), np.abs(c["past2"][0])
    f["circ_ij_centre"], f["circ_ij_cov"] = np.abs(c["centre"][0]), c["past2"][1]
    # Temporal order involving the third fish.
    ck_i = cumulative_angle(pose[:, i, 1], pose[:, k, 1], spans)
    ck_j = cumulative_angle(pose[:, j, 1], pose[:, k, 1], spans)
    f["circ_ik_past1"], f["circ_ik_past2"] = np.abs(ck_i["past1"][0]), np.abs(ck_i["past2"][0])
    f["circ_jk_past1"], f["circ_jk_past2"] = np.abs(ck_j["past1"][0]), np.abs(ck_j["past2"][0])
    f["log_minDik"] = np.log1p(window_extreme(vik["D"], half, "min")[0])
    f["log_minDjk"] = np.log1p(window_extreme(vjk["D"], half, "min")[0])
    peak_k, t_pk = window_extreme(speed[:, k], half, "max")
    f["log_peak_vk"], f["lag_peak_ik"] = np.log1p(peak_k), (t_pi - t_pk) * r.dt
    f["circ_k_cov"] = ck_i["past2"][1]
    names = [n for block in BLOCKS.values() for n in block]
    x = np.stack([f[n] for n in names], axis=1).astype(np.float32)
    return {
        "X": x,
        "usable": usable,
        "state3": bs.Grid().index(v),
        "state6": state6_index(v),
        "D": v["D"].astype(np.float32),
    }


def feature_names() -> list[str]:
    return [n for block in BLOCKS.values() for n in block]


def block_columns(blocks: list[str]) -> list[int]:
    names = feature_names()
    return [names.index(n) for b in blocks for n in BLOCKS[b]]


def load_bouts(cfg: dict, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["local_stage"]) / "derived" / "dataset" / f"{name}_bouts.csv")


def group_bouts(bouts: pd.DataFrame, group: str, narrow: bool) -> pd.DataFrame:
    members = (bc.NARROW_GROUPS if narrow else bc.BEHAVIOUR_GROUPS)[group]
    b = bouts[bouts.behaviour.isin(members) & bouts.actor.notna() & (bouts.actor != "")]
    return b.reset_index(drop=True)


def frame_mask(b: pd.DataFrame, n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    for x in b.itertuples():
        m[int(x.start_frame) : int(x.stop_frame) + 1] = True
    return m


def other_behaviour_mask(every: pd.DataFrame, evaluated: pd.DataFrame, pair: tuple[int, int],
                         n: int, labels=("F", "M1", "M2")) -> np.ndarray:
    """Frames of an unordered pair to leave out of an evaluation (amendment 1).

    True where a bout of a behaviour outside the three groups (``group ==
    'other'``: follow, chase, approach, ...) is annotated between the two fish
    in either direction, unless a bout of the evaluated group between them
    covers the frame as well.
    """
    a, b = labels[pair[0]], labels[pair[1]]

    def between(frame: pd.DataFrame) -> pd.DataFrame:
        sel = ((frame.actor == a) & (frame.target == b)) | (
            (frame.actor == b) & (frame.target == a)
        )
        return frame[sel]

    drop = frame_mask(between(every[every.group == "other"]), n)
    return drop & ~frame_mask(between(evaluated), n)


def average_precision(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the precision-recall step curve; tied scores share one threshold."""
    if label.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    s, y = score[order], label[order].astype(np.float64)
    tp = np.cumsum(y)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp_l = tp[last]
    precision = tp_l / (last + 1)
    recall = tp_l / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


#: Candidate smoothing windows of a detector's score, in seconds (0 = none).
SMOOTH_GRID_S = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def smooth_score(score: np.ndarray, usable: np.ndarray, window_s: float, dt: float) -> np.ndarray:
    """Centred moving average of the score over the usable frames in the window."""
    w = round(window_s / dt)
    if w <= 1:
        return score
    half = w // 2
    val = np.concatenate([[0.0], np.cumsum(np.where(usable, score, 0.0))])
    cnt = np.concatenate([[0.0], np.cumsum(usable.astype(np.float64))])
    n = len(score)
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + half + 1, 0, n)
    return (val[hi] - val[lo]) / np.maximum(cnt[hi] - cnt[lo], 1.0)


def smooth_units(units: list[dict], window_s: float) -> list[dict]:
    return [
        u | {"score": smooth_score(u["score"], u["usable"], window_s, u["dt"])} for u in units
    ]


def false_intervals(score, usable, annotated, thr) -> int:
    above = usable & (np.nan_to_num(score, nan=-np.inf) >= thr)
    m = np.concatenate([[False], above, [False]])
    d = np.diff(m.astype(np.int8))
    lo, hi = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    cum = np.concatenate([[0], np.cumsum(annotated)])
    return int(((cum[hi] - cum[lo]) == 0).sum())


def _false_intervals_sparse(idx: np.ndarray, score: np.ndarray, cum: np.ndarray, thr: float) -> int:
    """False intervals among pre-selected frames ``idx`` (sorted) with their scores."""
    ii = idx[score >= thr]
    if ii.size == 0:
        return 0
    cut = np.flatnonzero(np.diff(ii) > 1)
    lo = ii[np.r_[0, cut + 1]]
    hi = ii[np.r_[cut, ii.size - 1]] + 1
    return int(((cum[hi] - cum[lo]) == 0).sum())


def choose_threshold(units: list[dict], rate: float = 0.5) -> float:
    """Lowest threshold whose false-interval rate on these units is <= rate per pair-minute.

    ``units``: dicts with score, usable, annotated, dt (one per recording and pair).
    Thresholds are the score quantiles 1 - q for 250 values of q spaced
    geometrically from 1e-6 to 0.05, scanned from high to low; the scan stops at
    the first threshold exceeding the rate and the previous one is returned.
    If the rate is never exceeded the lowest scanned threshold is returned.
    """
    pooled = np.concatenate([u["score"][u["usable"]] for u in units])
    minutes = sum(u["usable"].sum() * u["dt"] for u in units) / 60.0
    qs = np.unique(np.quantile(pooled, 1.0 - np.geomspace(1e-6, 0.05, 250)))[::-1]
    floor = qs[-1]
    sparse_units = []
    for u in units:
        idx = np.flatnonzero(u["usable"] & (np.nan_to_num(u["score"], nan=-np.inf) >= floor))
        cum = np.concatenate([[0], np.cumsum(u["annotated"])])
        sparse_units.append((idx, u["score"][idx], cum))
    chosen = np.inf
    for thr in qs:
        n_false = sum(_false_intervals_sparse(i, sc, cum, thr) for i, sc, cum in sparse_units)
        if n_false / minutes > rate:
            break
        chosen = float(thr)
    return chosen


def evaluate_units(units: list[dict], thr: float) -> dict:
    """Metrics of one recording (its evaluated pairs pooled) at a fixed threshold."""
    score = np.concatenate([u["score"][u["usable"]] for u in units])
    label = np.concatenate([u["label"][u["usable"]] for u in units])
    minutes = sum(u["usable"].sum() * u["dt"] for u in units) / 60.0
    n_false = sum(false_intervals(u["score"], u["usable"], u["annotated"], thr) for u in units)
    n_bouts = n_eval = n_det = 0
    for u in units:
        for x in u["bouts"].itertuples():
            n_bouts += 1
            fr = np.arange(int(x.start_frame), int(x.stop_frame) + 1)
            fr = fr[fr < len(u["usable"])]
            ok = u["usable"][fr]
            if not ok.any():
                continue
            n_eval += 1
            n_det += int((u["score"][fr][ok] >= thr).mean() >= 0.5)
    return {
        "ap": average_precision(score, label),
        "chance": float(label.mean()) if label.size else float("nan"),
        "n_positive_frames": int(label.sum()),
        "n_usable_frames": int(label.size),
        "pair_minutes": float(minutes),
        "n_bouts_annotated": n_bouts,
        "n_bouts_evaluable": n_eval,
        "n_bouts_detected": n_det,
        "n_false_intervals": n_false,
        "false_per_pair_minute": float(n_false / minutes) if minutes else float("nan"),
        "threshold": float(thr),
    }


class Lookup:
    """P(behaviour | state) with shrinkage to the base rate (pseudo-count alpha).

    With ``mapping`` (state -> cluster, -1 for a state absent from the
    partition) the table is per cluster. A frame without a state scores 0; a
    frame whose state is absent from the partition scores the base rate, which
    is also what the state table gives a state never seen in training.
    """

    def __init__(self, n_states: int, alpha: float = 50.0, mapping: np.ndarray | None = None):
        self.n_states, self.alpha, self.mapping = n_states, alpha, mapping

    def _key(self, s: np.ndarray) -> np.ndarray:
        if self.mapping is None:
            return np.where(s >= 0, s, -2)
        return np.where(s >= 0, self.mapping[np.clip(s, 0, None)], -2)

    def fit(self, s: np.ndarray, y: np.ndarray):
        k = self._key(s)
        ok = k >= 0
        size = self.n_states if self.mapping is None else int(self.mapping.max()) + 1
        tot = np.bincount(k[ok], minlength=size).astype(np.float64)
        pos = np.bincount(k[ok], weights=y[ok].astype(np.float64), minlength=size)
        self.p0 = float(y.mean())
        self.table = (pos + self.alpha * self.p0) / (tot + self.alpha)
        return self

    def predict(self, s: np.ndarray) -> np.ndarray:
        k = self._key(s)
        return np.where(k >= 0, self.table[np.clip(k, 0, None)], np.where(k == -1, self.p0, 0.0))


MAX_NEGATIVES = 1_000_000
MLP_STEPS = 3000


def fit_mlp(x: np.ndarray, y: np.ndarray, seed: int, *, steps: int | None = None, hidden: int = 64,
            batch: int = 4096, weight_decay: float = 1e-4, dropout: float = 0.2):
    """Small MLP on standardised features with balanced mini-batches; returns a scorer."""
    import torch

    steps = MLP_STEPS if steps is None else steps
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=dev).manual_seed(seed)
    torch.manual_seed(seed)
    # All positives and at most MAX_NEGATIVES negatives (seeded draw) enter the fit.
    rng = np.random.default_rng(seed)
    neg_idx = np.flatnonzero(~y)
    if len(neg_idx) > MAX_NEGATIVES:
        neg_idx = rng.choice(neg_idx, MAX_NEGATIVES, replace=False)
    keep = np.sort(np.concatenate([np.flatnonzero(y), neg_idx]))
    x, y = x[keep], y[keep]
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    sd[~(sd > 1e-6)] = 1.0

    def prep(a):
        z = (a - mu) / sd
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.from_numpy(z.astype(np.float32))

    xt = prep(x).to(dev)
    pos = torch.from_numpy(np.flatnonzero(y)).to(dev)
    neg = torch.from_numpy(np.flatnonzero(~y)).to(dev)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden, 1),
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    half = batch // 2
    target = torch.cat([torch.ones(half), torch.zeros(half)]).to(dev)
    for _ in range(steps):
        ip = pos[torch.randint(len(pos), (half,), generator=g, device=dev)]
        ineg = neg[torch.randint(len(neg), (half,), generator=g, device=dev)]
        opt.zero_grad()
        loss = loss_fn(net(xt[torch.cat([ip, ineg])]).squeeze(1), target)
        loss.backward()
        opt.step()
    net.eval()

    def score(a: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for lo in range(0, len(a), 1 << 18):
                out.append(net(prep(a[lo : lo + (1 << 18)]).to(dev)).squeeze(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    return score
