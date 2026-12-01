"""Execute registered fixed evaluation suites; no result-dependent model selection."""

import argparse

from evaluation import calibrate, evaluate
from runtime import ALL, OUT, TEST, TRAIN, json_write, require_registered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite", choices=["categorical", "clusters", "factorial", "sensitivity", "supplementary"]
    )
    parser.add_argument("--phase", choices=["train", "test"], default="train")
    args = parser.parse_args()
    require_registered(test=args.phase == "test")
    primary = [("quick_circle", "FM"), ("attack", "MM")]
    methods = {
        "categorical": ["distance", "distance3d", "state3", "state6"],
        "clusters": ["cluster3", "cluster6"],
        "factorial": ["pair", "third", "time", "both", "retrospective"],
        "sensitivity": ["distance", "state6", "both"],
        "supplementary": ["distance", "state6"],
    }[args.suite]
    targets = [("attack", "MM")] if args.suite == "factorial" else primary
    if args.suite == "supplementary":
        targets = [("attack", "FM"), ("quick_circle", "MM"), ("wrap", "FM"), ("wrap", "MM")]
    splits = [(TRAIN, TEST, "primary")]
    if args.suite in ("categorical", "clusters", "factorial"):
        for trial in ("K_1", "P_1", "E_1"):
            splits.append(
                (
                    [s for s in ALL if not s.startswith(trial + "_")],
                    [s for s in ALL if s.startswith(trial + "_")],
                    "LOTO_" + trial,
                )
            )
    for train, test, split in splits:
        if args.phase == "train" and split != "primary":
            continue
        for target, pair_type in targets:
            for method in methods:
                if args.suite == "sensitivity":
                    conditions = [
                        dict(vocabulary="narrow"),
                        dict(start="reviewer"),
                        dict(start="p12_excluded"),
                        dict(start="review_padded"),
                        dict(smoothing=True),
                        dict(fraction=0.25),
                        dict(fraction=0.5),
                    ]
                else:
                    conditions = [{}]
                for settings in conditions:
                    if args.phase == "train":
                        calibrate(train, target, pair_type, method, **settings)
                    else:
                        evaluated_split = split + "_wrap_schema_v2" if target == "wrap" else split
                        evaluate(
                            train, test, evaluated_split, target, pair_type, method, **settings
                        )
    json_write(
        OUT / "results" / f"evaluation_{args.suite}_{args.phase}_complete.json", {"complete": True}
    )


if __name__ == "__main__":
    main()
