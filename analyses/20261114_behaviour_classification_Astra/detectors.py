"""Training-only categorical lookups and fixed factorial gradient-boosted models."""
# isort: skip_file
# Import runtime before sklearn to select the approved isolated dependency.

import hashlib
import json
import pickle

from runtime import CFG, OUT, json_write, np
from graphs import fit_graph
from model_data import category, matrix, record, support
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

METHODS = (
    "distance",
    "distance3d",
    "state3",
    "state6",
    "cluster3",
    "cluster6",
    "state6_paper",
    "distance_paper",
)
ARMS = ("pair", "third", "time", "both", "retrospective")


def model_key(train, target, pair_type, method, vocabulary, fraction, start):
    content = json.dumps([sorted(train), target, pair_type, method, vocabulary, fraction, start])
    return f"{target}_{pair_type}_{method}_{hashlib.sha256(content.encode()).hexdigest()[:14]}"


def partition(train, pair_type, method):
    seq = []
    field = "state3" if method == "cluster3" else "state6"
    nstates = 8000 if method == "cluster3" else 28800
    for short in train:
        data = record(short)
        for p in range(2) if pair_type == "FM" else range(2, 4):
            states = data[field][:, p].copy()
            states[data["times"] < 300] = -1
            seq.append(
                {
                    "state": states,
                    "segment": data["segment"][:, p],
                    "weight": 1 if pair_type == "FM" else 0.5,
                }
            )
    signature = hashlib.sha256("|".join(sorted(train)).encode()).hexdigest()[:12]
    mapping, _ = fit_graph(f"detection_{pair_type}_{method}_{signature}", seq, nstates, lag=17)
    return mapping


def fit(train, target, pair_type, method, vocabulary="broad", fraction=1.0, start="300"):
    key = model_key(train, target, pair_type, method, vocabulary, fraction, start)
    path = OUT / "models" / f"{key}.pkl"
    if path.exists():
        with path.open("rb") as handle:
            return pickle.load(handle)
    family = "categorical" if method in METHODS else "factorial"
    mapping = partition(train, pair_type, method) if method.startswith("cluster") else None
    x, y, weights = [], [], []
    training_counts = []
    prepared = {}
    eligible_bouts = {}
    for short in train:
        labels, valid = support(short, target, vocabulary, family, start, fraction)
        prepared[short] = (labels, valid)
        trial = short.rsplit("_", 1)[0]
        eligible_bouts.setdefault(trial, [])
        for event in record(short)["bouts"].itertuples():
            if event.family != target or event.actor < 0:
                continue
            kind = "FM" if 0 in (event.actor, event.target) else "MM"
            if kind != pair_type:
                continue
            p = (0 if 1 in (event.actor, event.target) else 1) if kind == "FM" else 2
            lo, hi = max(0, event.start), min(len(valid), event.stop)
            if (valid[lo:hi, p] & labels[lo:hi, p]).any():
                eligible_bouts[trial].append((short, event.start, event.stop, p))
    if start == "matched_bouts":
        budget = min(map(len, eligible_bouts.values()))
        if budget == 0:
            raise ValueError(
                "Matched positive-bout budget is infeasible: one trial has no usable bouts"
            )
        selected_bouts = []
        rng = np.random.default_rng(20261114)
        for candidates in eligible_bouts.values():
            selected_bouts.extend(
                candidates[i] for i in rng.choice(len(candidates), budget, replace=False)
            )
        for short in train:
            labels, valid = prepared[short]
            positive_keep = np.zeros_like(valid)
            for name, lo, hi, p in selected_bouts:
                if name == short:
                    positive_keep[lo:hi, p] = True
                    if p == 2:
                        positive_keep[lo:hi, 3] = True
            prepared[short] = (labels, valid & (~labels | positive_keep))
    negative_counts = {}
    for short in train:
        labels, valid = prepared[short]
        columns = [0, 1] if pair_type == "FM" else [2]
        trial = short.rsplit("_", 1)[0]
        negative_counts[trial] = negative_counts.get(trial, 0) + int(
            (valid[:, columns] & ~labels[:, columns]).sum()
        )
    for short in train:
        labels, valid = prepared[short]
        for p in range(2) if pair_type == "FM" else range(2, 4):
            keep = valid[:, p]
            features = (
                category(short, p, method) if family == "categorical" else matrix(short, p, method)
            )
            if mapping is not None:
                features = np.where(features >= 0, mapping[np.maximum(0, features)], -1)
            x.append(features[keep])
            y.append(labels[keep, p])
            factor = 1 if pair_type == "FM" else 0.5
            if start == "matched_exposure":
                trial = short.rsplit("_", 1)[0]
                factor *= min(negative_counts.values()) / max(1, negative_counts[trial])
            weights.append(np.full(keep.sum(), factor, np.float32))
            training_counts.append(
                {
                    "recording": short,
                    "pair": p,
                    "frames": int(keep.sum()),
                    "positive_frames": int(labels[keep, p].sum()),
                }
            )
    x, y, weights = np.concatenate(x), np.concatenate(y), np.concatenate(weights)
    prevalence = float(np.average(y, weights=weights)) if len(y) else 0.0
    model = {
        "key": key,
        "method": method,
        "mapping": mapping,
        "prevalence": prevalence,
        "family": family,
        "training": list(train),
        "counts": training_counts,
        "fraction": fraction,
        "vocabulary": vocabulary,
        "start": start,
    }
    if family == "categorical":
        size = int(x.max() + 1) if len(x) else 1
        valid_x = x >= 0
        totals = np.bincount(x[valid_x], weights=weights[valid_x], minlength=size)
        positive = np.bincount(x[valid_x], weights=weights[valid_x] * y[valid_x], minlength=size)
        model.update(
            scores=(positive + 20 * prevalence) / (totals + 20),
            seen=totals > 0,
            category_positive=positive,
            category_frames=totals,
        )
    elif len(np.unique(y)) < 2:
        model["classifier"] = None
    else:
        settings = CFG["trio_temporal"]
        classifier = HistGradientBoostingClassifier(
            learning_rate=settings["learning_rate"],
            max_iter=settings["max_iter"],
            max_leaf_nodes=settings["max_leaf_nodes"],
            min_samples_leaf=settings["min_samples_leaf"],
            l2_regularization=settings["l2_regularization"],
            early_stopping=False,
            random_state=settings["random_seed"],
        )
        with threadpool_limits(limits=2):
            classifier.fit(x, y, sample_weight=weights)
        model["classifier"] = classifier
    with path.open("wb") as handle:
        pickle.dump(model, handle, protocol=5)
    json_write(
        path.with_suffix(".json"),
        {
            k: v
            for k, v in model.items()
            if k
            not in (
                "classifier",
                "mapping",
                "scores",
                "seen",
                "category_positive",
                "category_frames",
            )
        },
    )
    print(key, "fit", len(y), "frames", int(y.sum()), "positive", flush=True)
    return model


def predict(model, short, p):
    if model["family"] == "categorical":
        values = category(short, p, model["method"])
        if model["mapping"] is not None:
            values = np.where(values >= 0, model["mapping"][np.maximum(0, values)], -1)
        supported = (values >= 0) & (values < len(model["scores"]))
        seen = np.zeros(len(values), bool)
        seen[supported] = model["seen"][values[supported]]
        score = np.full(len(values), model["prevalence"], np.float32)
        score[supported] = model["scores"][values[supported]]
        return score, seen
    features = matrix(short, p, model["method"])
    if model["classifier"] is None:
        score = np.full(len(features), model["prevalence"], np.float32)
    else:
        with threadpool_limits(limits=2):
            score = model["classifier"].predict_proba(features)[:, 1].astype(np.float32)
    return score, np.ones(len(score), bool)
