"""Registered per-label evaluation of the broad, frozen primary detectors."""

import pickle

from detectors import model_key
from evaluation import predictions
from inputs import PAIRS
from metrics import average_precision
from model_data import record
from runtime import OUT, TEST, TRAIN, np, table


def main():
    rows = []
    for target, pair in (("quick_circle", "FM"), ("attack", "MM")):
        methods = ["distance", "state6", "cluster6"]
        if target == "attack":
            methods += ["pair", "third", "time", "both", "retrospective"]
        for method in methods:
            key = model_key(TRAIN, target, pair, method, "broad", 1.0, "300")
            path = OUT / "models" / f"{key}.pkl"
            if (
                not path.exists()
                or not (OUT / "results/evaluations" / f"primary_{key}_metrics.csv").exists()
            ):
                continue
            with path.open("rb") as source:
                model = pickle.load(source)
            for short in TEST:
                data = record(short)
                pred = predictions(model, short, pair, target)
                events = data["bouts"].loc[data["bouts"].family == target]
                for label in sorted(events.label.unique()):
                    specific = np.zeros((len(data["times"]), 4), bool)
                    for event in events.loc[events.label == label].itertuples():
                        if event.actor < 0:
                            continue
                        for p, members in enumerate(PAIRS):
                            if set(members) == {event.actor, event.target}:
                                specific[
                                    max(0, event.start) : min(len(specific), event.stop), p
                                ] = True
                    scores, labels = [], []
                    for item in pred:
                        y = specific[:, item["pair"]]
                        keep = item["valid"] & (~item["y"] | y)
                        scores.append(item["score"][keep])
                        labels.append(y[keep])
                    score, y = np.concatenate(scores), np.concatenate(labels)
                    rows.append(
                        {
                            "recording": short,
                            "trial": short.rsplit("_", 1)[0],
                            "target": target,
                            "pair_type": pair,
                            "method": method,
                            "label": label,
                            "average_precision": average_precision(y, score),
                            "chance_prevalence": float(y.mean()) if len(y) else np.nan,
                            "positive_frames": int(y.sum()),
                            "usable_frames": len(y),
                            "training_vocabulary": "broad",
                            "other_synonym_policy": "exclude other broad-positive synonyms "
                            "from this label-specific evaluation",
                            "split": "primary",
                        }
                    )
    table("primary_per_label_ap", rows)


if __name__ == "__main__":
    main()
