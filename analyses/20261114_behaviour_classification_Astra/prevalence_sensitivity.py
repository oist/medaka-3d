"""A8 post-test prior-standardization diagnostic; predictions remain frozen."""

import pickle

from detectors import model_key
from evaluation import predictions
from metrics import average_precision
from runtime import HERE, OUT, TEST, TRAIN, json_write, now, np, sha, table


def standardized_ap(labels, scores, prevalence):
    y, score = np.asarray(labels, bool), np.asarray(scores, float)
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives or not 0 < prevalence < 1:
        return np.nan
    order = np.argsort(-score, kind="stable")
    y, score = y[order], score[order]
    endpoint = np.r_[score[:-1] != score[1:], True]
    true_rate = np.cumsum(y)[endpoint] / positives
    false_rate = np.cumsum(~y)[endpoint] / negatives
    precision = prevalence * true_rate / (prevalence * true_rate + (1 - prevalence) * false_rate)
    return float(np.sum(np.diff(np.r_[0, true_rate]) * precision))


def main():
    path = OUT / "registration/v1/amendment_A8.json"
    if not path.exists():
        json_write(
            path,
            {
                "recorded_at_utc": now(),
                "status": "post_test_exploratory",
                "amendment_sha256": sha(HERE / "AMENDMENTS.md"),
                "jingyi_numbers_opened": False,
                "primary_results_unchanged": True,
            },
        )
    rows, pending = [], []
    for target, pair in (("quick_circle", "FM"), ("attack", "MM")):
        methods = ["distance", "state3", "state6", "cluster3", "cluster6", "both"]
        if target == "attack":
            methods += ["pair", "third", "time", "retrospective"]
        for method in methods:
            key = model_key(TRAIN, target, pair, method, "broad", 1.0, "300")
            path = OUT / "models" / f"{key}.pkl"
            if (
                not path.exists()
                or not (OUT / "results/evaluations" / f"primary_{key}_metrics.csv").exists()
            ):
                pending.append(key)
                continue
            with path.open("rb") as source:
                model = pickle.load(source)
            for short in TEST:
                items = predictions(model, short, pair, target)
                y = np.concatenate([item["y"][item["valid"]] for item in items])
                score = np.concatenate([item["score"][item["valid"]] for item in items])
                actual = float(y.mean()) if len(y) else np.nan
                rows.append(
                    {
                        "recording": short,
                        "trial": short.rsplit("_", 1)[0],
                        "target": target,
                        "pair_type": pair,
                        "method": method,
                        "primary_ap": average_precision(y, score),
                        "actual_prevalence": actual,
                        "training_reference_prevalence": model["prevalence"],
                        "standardized_ap": standardized_ap(y, score, model["prevalence"]),
                        "ap_at_actual_prevalence_check": standardized_ap(y, score, actual),
                        "status": "post_test_exploratory; unchanged scores and thresholds",
                    }
                )
        print(target, "prevalence standardization complete", flush=True)
    table("prevalence_standardized_ap", rows)
    json_write(
        OUT / "results/prevalence_diagnostic_status.json",
        {"complete": not pending, "pending_models": pending},
    )


if __name__ == "__main__":
    main()
