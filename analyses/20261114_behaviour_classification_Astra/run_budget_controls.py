"""Registered Q6 matched training exposure and positive-bout budget controls."""

from evaluation import evaluate
from runtime import OUT, TEST, TRAIN, json_write

if __name__ == "__main__":
    for target, pair in (("quick_circle", "FM"), ("attack", "MM")):
        for method in ("state6", "both"):
            for condition in ("matched_exposure", "matched_bouts"):
                evaluate(TRAIN, TEST, "primary", target, pair, method, start=condition)
    json_write(OUT / "results/budget_controls_complete.json", {"complete": True})
