"""Native-frame model features and annotation masks, with explicit pair exposure."""

from functools import lru_cache

from geometry import angle_to, wrap
from inputs import PAIRS, bouts, load
from runtime import CFG, OUT, np, runs

TARGETS = ("quick_circle", "attack", "wrap")


def build_extra(short):
    path = OUT / "derived" / f"{short}_extra.npz"
    if path.exists():
        return
    data = load(short)
    nodes, times = data["raw"], data["times"]
    with np.load(OUT / "derived" / f"{short}_features.npz") as source:
        six, values, velocity = source["six"], source["values"], source["velocities"]
        valid, _segments = source["valid"], source["segment"]
    n = len(times)
    third = np.full((n, 4, 10), np.nan, np.float32)
    history = np.full((n, 4, 10), np.nan, np.float32)
    retro = np.full((n, 4, 4), np.nan, np.float32)
    orbit = np.full((n, 4, 1), np.nan, np.float32)
    context = np.zeros((n, 4), bool)
    speeds = np.linalg.norm(velocity, axis=2)
    three_valid = (data["identity_ok"] & data["pose_ok"]).all(axis=1)
    three_valid &= np.isfinite(nodes[:, :, :2]).all(axis=(1, 2, 3)) & np.isfinite(speeds).all(
        axis=1
    )
    three_segment = np.cumsum(np.r_[True, np.any(np.diff(data["segment"], axis=0) != 0, axis=1)])
    width = round(0.1 / np.median(np.diff(times))) + 1
    orbit_width = round(0.5 / np.median(np.diff(times))) + 1
    for p, (a, b) in enumerate(PAIRS):
        c = 3 - a - b
        da = nodes[:, c, 1] - nodes[:, a, 1]
        db = nodes[:, c, 1] - nodes[:, b, 1]
        angle_a = angle_to(nodes[:, a, 0] - nodes[:, a, 1], da)
        angle_b = angle_to(nodes[:, b, 0] - nodes[:, b, 1], db)
        third[:, p] = np.column_stack(
            [
                np.linalg.norm(da, axis=1),
                np.linalg.norm(db, axis=1),
                da[:, 2],
                db[:, 2],
                np.sin(angle_a),
                np.cos(angle_a),
                np.sin(angle_b),
                np.cos(angle_b),
                speeds[:, c],
                np.linalg.norm(da, axis=1) - np.linalg.norm(db, axis=1),
            ]
        )
        # Common support for the factorial comparison requires all three fish throughout.
        good = three_valid & valid[:, p] & np.isfinite(six[:, p]).all(axis=1)
        for lo, hi in runs(good, three_segment):
            length = hi - lo
            if length < orbit_width:
                continue
            dist = values[lo:hi, p, 0]
            windows = np.lib.stride_tricks.sliding_window_view(dist, width)
            s1 = np.lib.stride_tricks.sliding_window_view(speeds[lo:hi, a], width)
            s2 = np.lib.stride_tricks.sliding_window_view(speeds[lo:hi, b], width)
            index = np.arange(lo + width - 1, hi)
            min_index = windows.argmin(axis=1)
            dt = times[index] - times[index - width + 1]
            closing = -(dist[width - 1 :] - dist[: -width + 1]) / dt
            peak1, peak2 = s1.argmax(axis=1), s2.argmax(axis=1)
            history[index, p] = np.column_stack(
                [
                    windows.min(axis=1),
                    (width - 1 - min_index) * np.median(np.diff(times)),
                    closing,
                    s1.max(axis=1),
                    s2.max(axis=1),
                    (peak1 - peak2) * np.median(np.diff(times)),
                    speeds[index, b] - speeds[index - width + 1, b],
                    wrap(values[index, p, 3] - values[index - width + 1, p, 3]),
                    wrap(values[index, p, 4] - values[index - width + 1, p, 4]),
                    (s1.max(axis=1) - s1.min(axis=1)) + (s2.max(axis=1) - s2.min(axis=1)),
                ]
            )
            flat = (s1.max(axis=1) - s1.min(axis=1) < 1e-6) | (
                s2.max(axis=1) - s2.min(axis=1) < 1e-6
            )
            history[index[flat], p, 5] = np.nan
            relative = nodes[lo:hi, a, 1] - nodes[lo:hi, 0, 1]
            polar = np.unwrap(np.arctan2(relative[:, 1], relative[:, 0]))
            index_orbit = np.arange(lo + orbit_width - 1, hi)
            orbit[index_orbit, p, 0] = polar[orbit_width - 1 :] - polar[: -orbit_width + 1]
            context[index_orbit, p] = True
            if length >= 2 * width - 1:
                wide = np.lib.stride_tricks.sliding_window_view(dist, 2 * width - 1)
                center = np.arange(lo + width - 1, hi - width + 1)
                retro[center, p] = np.column_stack(
                    [
                        wide.min(axis=1),
                        (wide.argmin(axis=1) - (width - 1)) * np.median(np.diff(times)),
                        speeds[center + width - 1, b] - speeds[center - width + 1, b],
                        wrap(values[center + width - 1, p, 4] - values[center - width + 1, p, 4]),
                    ]
                )
    np.savez_compressed(
        path, third=third, history=history, orbit=orbit, retro=retro, context=context
    )
    print(short, "third-fish and temporal features cached", flush=True)


@lru_cache(maxsize=3)
def record(short):
    with np.load(OUT / "derived" / f"{short}_features.npz") as source:
        features = {
            key: source[key]
            for key in ("values", "six", "valid", "segment", "state3", "state6", "times")
        }
    with np.load(OUT / "derived" / f"{short}_nodes.npz") as source:
        features.update(
            {
                key: source[key]
                for key in (
                    "identity_ok",
                    "pose_ok",
                    "danger",
                    "review_covered",
                    "review_start",
                    "annotation_end_frame",
                    "interpolated",
                )
            }
        )
    if (OUT / "derived" / f"{short}_extra.npz").exists():
        with np.load(OUT / "derived" / f"{short}_extra.npz") as source:
            features.update(dict(source))
    paper_file = OUT / "derived" / f"{short}_paper_native.npz"
    if paper_file.exists():
        with np.load(paper_file) as source:
            features.update(dict(source))
    times = features["times"]
    features["weights"] = np.r_[np.diff(times), 0]
    features["bouts"] = bouts(short)
    return features


def label_masks(short, target, vocabulary="broad"):
    data = record(short)
    n = len(data["times"])
    positive = np.zeros((n, 4), bool)
    excluded = np.zeros((n, 4), bool)
    for event in data["bouts"].itertuples():
        if event.actor >= 0:
            candidates = [
                i for i, pair in enumerate(PAIRS) if set(pair) == {event.actor, event.target}
            ]
        else:
            fish = {"f": 0, "m1": 1, "m2": 2}.get(event.subject)
            candidates = [i for i, pair in enumerate(PAIRS) if fish is None or fish in pair]
        lo, hi = max(0, event.start), min(n, event.stop)
        if event.actor < 0 and event.family == target:
            excluded[lo:hi, candidates] = True
            continue
        broad = event.family == target
        narrow = broad and (
            target == "wrap" or event.label in CFG["evaluation"]["narrow_" + target]
        )
        if broad and (vocabulary == "broad" or narrow):
            positive[lo:hi, candidates] = True
        elif event.family == "excluded" or (vocabulary == "narrow" and broad and not narrow):
            excluded[lo:hi, candidates] = True
    return positive, excluded


def support(
    short,
    target,
    vocabulary="broad",
    family="categorical",
    start="300",
    fraction=1.0,
    seed=20261114,
):
    data = record(short)
    y, excluded = label_masks(short, target, vocabulary)
    if start == "target_priority":
        # A4 exploratory policy: explicit target labels override generic overlap.
        excluded = excluded & ~y
    post = (
        np.arange(len(y)) >= int(data["review_start"])
        if start == "reviewer"
        else data["times"] >= 300
    )
    valid = data["valid"] & (data["state6"] >= 0) & (data["state3"] >= 0)
    valid &= post[:, None] & ~excluded
    valid &= (np.arange(len(y)) < int(data["annotation_end_frame"]))[:, None]
    if family == "factorial":
        valid &= data["context"]
    if start == "paper_common":
        valid &= (data["paper_state6"] >= 0) & (data["paper_state3"] >= 0)
    if start == "p12_excluded" and short == "P_1_2":
        valid[235246:251093] = False
    if start == "review_padded":
        for p in range(4):
            boundaries = np.flatnonzero(np.r_[True, np.diff(data["segment"][:, p]) != 0])
            for boundary in boundaries:
                valid[max(0, boundary - 6) : boundary + 7, p] = False
    if fraction < 1:
        rng = np.random.default_rng(seed)
        block = (data["times"] // 30).astype(int)
        eligible = np.unique(block[valid.any(axis=1)])
        take = max(1, round(len(eligible) * fraction))
        keep = rng.choice(eligible, take, replace=False)
        valid &= np.isin(block, keep)[:, None]
    return y, valid


def matrix(short, p, arm):
    data = record(short)
    six = data["six"][:, p]
    base = np.column_stack([six[:, :2], np.sin(six[:, 2:4]), np.cos(six[:, 2:4]), six[:, 4:]])
    if arm == "pair":
        return base
    add = [base]
    if arm in ("third", "both", "retrospective"):
        add.append(data["third"][:, p])
    if arm in ("time", "both", "retrospective"):
        history = data["history"][:, p]
        add.extend([history, np.isnan(history).astype(np.float32)])
        if p < 2 or arm in ("both", "retrospective"):
            add.append(data["orbit"][:, p])
    if arm == "retrospective":
        add.append(data["retro"][:, p])
    return np.column_stack(add).astype(np.float32)


def category(short, p, method):
    data = record(short)
    if method == "state6_paper":
        return data["paper_state6"][:, p]
    if method in ("state3", "cluster3"):
        return data["state3"][:, p]
    if method in ("state6", "cluster6"):
        return data["state6"][:, p]
    column = 1 if method == "distance" else 0
    distance = data["paper_values_native" if method == "distance_paper" else "values"][:, p, column]
    out = np.searchsorted(CFG["state6"]["horizontal_distance_edges_mm"], distance, side="right") - 1
    return np.where(np.isfinite(distance), out, -1).astype(np.int32)
