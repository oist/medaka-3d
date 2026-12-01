"""A4 registered post-test sensitivity to overlapping annotation precedence."""

import argparse

from evaluation import evaluate
from runtime import ALL, HERE, OUT, TEST, TRAIN, json_write, now, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["categorical", "factorial", "clusters"], required=True)
    args = parser.parse_args()
    path = OUT / "registration/v1/amendment_A4.json"
    if not path.exists():
        json_write(
            path,
            {
                "recorded_at_utc": now(),
                "status": "post_test_exploratory",
                "amendment_sha256": sha(HERE / "AMENDMENTS.md"),
                "jingyi_numbers_opened": False,
                "primary_results_retained": True,
            },
        )
    splits = [(TRAIN, TEST, "primary")]
    if args.suite == "categorical":
        for trial in ("K_1", "P_1", "E_1"):
            splits.append(
                (
                    [s for s in ALL if not s.startswith(trial + "_")],
                    [s for s in ALL if s.startswith(trial + "_")],
                    "LOTO_" + trial,
                )
            )
    for train, test, split in splits:
        targets = (
            [("attack", "MM")]
            if args.suite == "factorial"
            else [("quick_circle", "FM"), ("attack", "MM")]
        )
        methods = (
            ["pair", "third", "time", "both"]
            if args.suite == "factorial"
            else ["cluster3", "cluster6"]
            if args.suite == "clusters"
            else ["distance", "state3", "state6"]
            if split == "primary"
            else ["distance", "state6"]
        )
        for target, pair in targets:
            for method in methods:
                evaluate(
                    train,
                    test,
                    "exploratory_overlap_" + split,
                    target,
                    pair,
                    method,
                    start="target_priority",
                )
                if args.suite == "categorical" and split == "primary" and method == "state6":
                    evaluate(
                        train,
                        test,
                        "exploratory_overlap_" + split,
                        target,
                        pair,
                        method,
                        start="target_priority",
                        vocabulary="narrow",
                    )
    json_write(OUT / "results" / f"overlap_{args.suite}_complete.json", {"complete": True})


if __name__ == "__main__":
    main()
