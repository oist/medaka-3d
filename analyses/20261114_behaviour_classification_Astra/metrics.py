"""Gap-aware AP, interval-rate calibration and original-bout evaluation."""

import itertools

from runtime import np, runs


def average_precision(y, score):
    y, score = np.asarray(y, bool), np.asarray(score, float)
    if not len(y) or not y.any():
        return np.nan
    order = np.argsort(-score, kind="stable")
    sorted_y = y[order]
    ends = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(y) - 1]
    true = np.cumsum(sorted_y)[ends]
    recall = true / true[-1]
    precision = true / (ends + 1)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def interval_stats(score, y, valid, segment, threshold):
    score = np.asarray(score, dtype=np.float64)
    alarm = valid & np.isfinite(score) & (score > threshold)
    total = false = 0
    for lo, hi in runs(alarm, segment):
        total += 1
        false += not np.any(y[lo:hi])
    return int(false), int(total), int(alarm.sum())


def choose_threshold(score, y, valid, segment, minutes, target=0.5):
    """Activate tied scores together; stop at the first interval-rate exceedance."""
    score, y = np.asarray(score, dtype=np.float64), np.asarray(y, bool)
    valid = np.asarray(valid, bool) & np.isfinite(score)
    order = np.flatnonzero(valid)
    order = order[np.argsort(-score[order], kind="stable")]
    if not len(order) or minutes <= 0:
        return np.inf, {"false_intervals": 0, "rate": 0.0, "status": "no_evaluable_training"}
    n = len(score)
    parent = np.full(n, -1, np.int64)
    size = np.zeros(n, np.int32)
    positive = np.zeros(n, np.int32)
    false = 0

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != i:
            following = parent[i]
            parent[i] = root
            i = following
        return root

    def unite(a, b):
        nonlocal false
        a, b = find(a), find(b)
        if a == b:
            return
        false -= int(positive[a] == 0) + int(positive[b] == 0)
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]
        positive[a] += positive[b]
        false += int(positive[a] == 0)

    boundaries = np.r_[0, np.flatnonzero(np.diff(score[order]) != 0) + 1, len(order)]
    previous_threshold, previous_false, previous_alarm = np.inf, 0, 0
    for start, stop in itertools.pairwise(boundaries):
        activate = order[start:stop]
        for i in activate:
            parent[i], size[i], positive[i] = i, 1, int(y[i])
            false += int(not y[i])
            if i > 0 and parent[i - 1] >= 0 and segment[i - 1] == segment[i]:
                unite(i, i - 1)
            if i + 1 < n and parent[i + 1] >= 0 and segment[i + 1] == segment[i]:
                unite(i, i + 1)
        if false / minutes > target:
            return previous_threshold, {
                "false_intervals": previous_false,
                "rate": previous_false / minutes,
                "alarm_frames": previous_alarm,
                "status": "first_exceedance",
                "first_excess_rate": false / minutes,
            }
        previous_threshold = float(np.nextafter(float(score[order[start]]), -np.inf))
        previous_false, previous_alarm = false, int(stop)
    return previous_threshold, {
        "false_intervals": false,
        "rate": false / minutes,
        "alarm_frames": len(order),
        "status": "no_exceedance",
    }


def combine_calibration(sequences):
    scores, labels, masks, segments = [], [], [], []
    offset, minutes = 0, 0.0
    for item in sequences:
        score, y, valid, segment, weights = item
        scores.append(score)
        labels.append(y)
        masks.append(valid)
        ids = np.cumsum(np.r_[True, np.diff(segment) != 0]) + offset
        offset = int(ids[-1]) + 1
        segments.append(ids)
        minutes += float(weights[valid].sum() / 60)
    return choose_threshold(
        np.concatenate(scores),
        np.concatenate(labels),
        np.concatenate(masks),
        np.concatenate(segments),
        minutes,
    )


def moving_score(score, valid, segment, width=17):
    out = np.full(len(score), np.nan)
    radius = width // 2
    for lo, hi in runs(valid & np.isfinite(score), segment):
        if hi - lo < width:
            continue
        average = np.convolve(score[lo:hi], np.ones(width) / width, mode="valid")
        out[lo + radius : hi - radius] = average
    return out
