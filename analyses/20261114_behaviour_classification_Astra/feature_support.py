"""Frozen-grid feature-distribution distances for the registered Q6 support audit."""

from model_data import record, support
from runtime import ALL, CFG, TRAIN, np, table
from scipy.spatial.distance import jensenshannon

FEATURES = [
    "horizontal_distance_mm",
    "signed_height_mm",
    "heading_first_rad",
    "heading_second_rad",
    "speed_first_mm_s",
    "speed_second_mm_s",
]


def main():
    edges = [
        CFG["state6"]["horizontal_distance_edges_mm"],
        CFG["state6"]["signed_height_edges_mm"],
        np.linspace(-np.pi, np.pi, 9),
        np.linspace(-np.pi, np.pi, 9),
        CFG["state6"]["speed_edges_mm_s"],
        CFG["state6"]["speed_edges_mm_s"],
    ]
    rows = []
    for target, pair in (("quick_circle", "FM"), ("attack", "MM")):
        distributions, summaries = {}, {}
        for short in ALL:
            data = record(short)
            _, valid = support(short, target)
            columns = (0, 1) if pair == "FM" else (2, 3)
            values = np.concatenate([data["six"][:, p][valid[:, p]] for p in columns])
            distributions[short] = [
                np.histogram(values[:, c], edges[c])[0].astype(float) for c in range(6)
            ]
            summaries[short] = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
        for c, feature in enumerate(FEATURES):
            training_hist = sum(distributions[short][c] for short in TRAIN)
            for short in ALL:
                hist = distributions[short][c]
                rows.append(
                    {
                        "recording": short,
                        "trial": short.rsplit("_", 1)[0],
                        "split": "training" if short in TRAIN else "primary_test",
                        "target_support": target,
                        "pair_type": pair,
                        "feature": feature,
                        "q25": summaries[short][0, c],
                        "median": summaries[short][1, c],
                        "q75": summaries[short][2, c],
                        "frames_ordered": int(hist.sum()),
                        "js_distance_to_training": float(jensenshannon(hist, training_hist)),
                        "histogram_counts": "|".join(str(int(v)) for v in hist),
                        "bin_edges": "|".join(str(v) for v in edges[c]),
                        "note": "Frozen state6 marginal bins; frame-weighted pooled training; "
                        "JS uses natural logarithm",
                    }
                )
    table("feature_distribution_support", rows)


if __name__ == "__main__":
    main()
