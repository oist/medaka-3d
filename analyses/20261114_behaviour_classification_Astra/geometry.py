"""Independent pair geometry, segmented preprocessing and discrete states."""

from inputs import PAIRS
from runtime import CFG, np, runs
from scipy.signal import savgol_filter


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def angle_to(heading, relative):
    angle = np.arctan2(
        heading[..., 0] * relative[..., 1] - heading[..., 1] * relative[..., 0],
        (heading[..., :2] * relative[..., :2]).sum(axis=-1),
    )
    return np.where(
        (np.linalg.norm(heading[..., :2], axis=-1) > 1e-6)
        & (np.linalg.norm(relative[..., :2], axis=-1) > 1e-6),
        wrap(angle),
        np.nan,
    )


def pair_values(nodes, a, b):
    first, second = nodes[:, a, 1], nodes[:, b, 1]
    delta = second - first
    dxy = np.linalg.norm(delta[:, :2], axis=1)
    d3 = np.linalg.norm(delta, axis=1)
    theta1 = angle_to(nodes[:, a, 0] - first, delta)
    theta2 = angle_to(nodes[:, b, 0] - second, -delta)
    return np.column_stack([d3, dxy, delta[:, 2], theta1, theta2])


def pair_segment(data, a, b):
    seg = data["segment"]
    return np.cumsum(np.r_[True, (np.diff(seg[:, a]) != 0) | (np.diff(seg[:, b]) != 0)])


def paper_state(values, bins=20):
    valid = np.isfinite(values[:, [0, 3, 4]]).all(axis=1)
    valid &= (values[:, 0] >= 0) & (values[:, 0] <= 200)
    state = np.full(len(values), -1, np.int32)
    selected = values[valid]
    d = np.minimum((selected[:, 0] * bins / 200).astype(int), bins - 1)
    a = np.minimum(((wrap(selected[:, 3]) + np.pi) * bins / (2 * np.pi)).astype(int), bins - 1)
    b = np.minimum(((wrap(selected[:, 4]) + np.pi) * bins / (2 * np.pi)).astype(int), bins - 1)
    state[valid] = (d * bins + a) * bins + b
    return state


def six_state(values):
    # Input: horizontal distance, signed height, two headings, two speeds.
    valid = np.isfinite(values).all(axis=1)
    state = np.full(len(values), -1, np.int32)
    x = values[valid]
    bins = [
        np.searchsorted(CFG["state6"]["horizontal_distance_edges_mm"], x[:, 0], side="right") - 1,
        np.searchsorted(CFG["state6"]["signed_height_edges_mm"], x[:, 1], side="right") - 1,
    ]
    bins.extend(np.floor((wrap(x[:, i]) + np.pi) * 8 / (2 * np.pi)).astype(int) for i in (2, 3))
    bins.extend(
        np.searchsorted(CFG["state6"]["speed_edges_mm_s"], x[:, i], side="right") - 1
        for i in (4, 5)
    )
    state[valid] = np.ravel_multi_index(bins, (10, 5, 8, 8, 3, 3))
    return state


def derivative(position, times, valid, segment, radius=2):
    result = np.full_like(position, np.nan, dtype=float)
    for lo, hi in runs(valid, segment):
        if hi - lo <= 2 * radius:
            continue
        result[lo + radius : hi - radius] = (
            position[lo + 2 * radius : hi] - position[lo : hi - 2 * radius]
        ) / (times[lo + 2 * radius : hi] - times[lo : hi - 2 * radius])[:, None]
    return result


def fill_short(nodes, times, allowed, segment):
    out = nodes.copy()
    changed = np.zeros(nodes.shape[:2], bool)
    for lo, hi in runs(allowed, segment):
        for node in range(nodes.shape[1]):
            valid = np.isfinite(nodes[lo:hi, node]).all(axis=1)
            for x, y in runs(~valid):
                if x == 0 or y == hi - lo:
                    continue
                left, right = lo + x - 1, lo + y
                # Missing-sample duration excludes the normal endpoint interval.
                if (
                    times[right] - times[left] - np.median(np.diff(times[left : right + 1]))
                    > 0.05001
                ):
                    continue
                alpha = (times[left + 1 : right] - times[left]) / (times[right] - times[left])
                out[left + 1 : right, node] = (
                    out[left, node][None] * (1 - alpha[:, None])
                    + out[right, node][None] * alpha[:, None]
                )
                changed[left + 1 : right, node] = True
    return out, changed


def paper_nodes(data, filtered=True):
    times = data["times"]
    grid = np.arange(0, times[-1], 0.01)
    result = np.full((len(grid), 3, 3, 3), np.nan, np.float32)
    segments = np.full((len(grid), 3), -1, np.int32)
    added = np.zeros((len(grid), 3, 3), bool)
    raw = data["raw"].copy()
    for fish in range(3):
        allowed = data["identity_ok"][:, fish] & data["pose_ok"][:, fish]
        allowed &= times >= 300
        nodes = raw[:, fish]
        if filtered:
            bad_head = np.linalg.norm(nodes[:, 0] - nodes[:, 1], axis=1) > 12
            bad_tail = np.linalg.norm(nodes[:, 2] - nodes[:, 1], axis=1) > 25
            nodes[bad_head, 0] = np.nan
            nodes[bad_tail, 2] = np.nan
            nodes, filled = fill_short(nodes, times, allowed, data["segment"][:, fish])
        else:
            filled = np.zeros(nodes.shape[:2], bool)
        valid = allowed & np.isfinite(nodes).all(axis=(1, 2))
        for run_id, (lo, hi) in enumerate(runs(valid, data["segment"][:, fish])):
            start, stop = np.searchsorted(grid, [times[lo], times[hi - 1]], side="left")
            if stop - start < (9 if filtered else 2):
                continue
            q = grid[start:stop]
            temp = np.column_stack(
                [np.interp(q, times[lo:hi], nodes[lo:hi].reshape(-1, 9)[:, k]) for k in range(9)]
            ).reshape(-1, 3, 3)
            if filtered:
                temp = savgol_filter(temp, 9, 2, axis=0)
                temp[:4] = np.nan
                temp[-4:] = np.nan
            result[start:stop, fish] = temp
            segments[start:stop, fish] = run_id
            nearest = np.clip(np.searchsorted(times, q), lo, hi - 1)
            added[start:stop, fish] = filled[nearest]
    return {"times": grid, "nodes": result, "segment": segments, "extra_filled": added}


def corotating(nodes, a, b, redundant=False):
    # Midpoint and a horizontal axis pointing from the second to the first fish.
    pair = nodes[:, [a, b]].astype(float)
    midpoint = (pair[:, 0, 1] + pair[:, 1, 1]) / 2
    centered = pair - midpoint[:, None, None]
    delta = pair[:, 0, 1] - pair[:, 1, 1]
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    c, s = np.cos(angle), np.sin(angle)
    x = centered[..., 0] * c[:, None, None] + centered[..., 1] * s[:, None, None]
    y = -centered[..., 0] * s[:, None, None] + centered[..., 1] * c[:, None, None]
    transformed = np.stack([x, y, centered[..., 2]], axis=-1)
    if redundant:
        return transformed.reshape(-1, 18)
    return np.column_stack(
        [transformed[:, 0, 1, [0, 2]], transformed[:, :, [0, 2]].reshape(-1, 12)]
    )


def bend_angles(nodes, a, b):
    result = []
    for fish in (a, b):
        head = nodes[:, fish, 0] - nodes[:, fish, 1]
        tail = nodes[:, fish, 2] - nodes[:, fish, 1]
        denominator = np.linalg.norm(head, axis=1) * np.linalg.norm(tail, axis=1)
        cosine = np.divide(
            (head * tail).sum(axis=1),
            denominator,
            out=np.full(len(head), np.nan),
            where=denominator > 1e-9,
        )
        result.append(np.pi - np.arccos(np.clip(cosine, -1, 1)))
    return np.column_stack(result)


def native_features(data):
    nodes, times = data["raw"], data["times"]
    valid = data["identity_ok"] & data["pose_ok"] & np.isfinite(nodes[:, :, :2]).all(axis=(2, 3))
    velocities = np.stack(
        [derivative(nodes[:, f, 1], times, valid[:, f], data["segment"][:, f]) for f in range(3)],
        axis=1,
    )
    speed = np.linalg.norm(velocities, axis=2)
    values = np.stack([pair_values(nodes, a, b) for a, b in PAIRS], axis=1)
    six = np.stack(
        [
            np.column_stack([values[:, p, 1:5], speed[:, a], speed[:, b]])
            for p, (a, b) in enumerate(PAIRS)
        ],
        axis=1,
    )
    pair_valid = np.stack([valid[:, a] & valid[:, b] for a, b in PAIRS], axis=1)
    segments = np.stack([pair_segment(data, a, b) for a, b in PAIRS], axis=1)
    return {
        "values": values.astype(np.float32),
        "six": six.astype(np.float32),
        "valid": pair_valid,
        "segment": segments,
        "velocities": velocities.astype(np.float32),
    }
