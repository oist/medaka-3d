"""Account for species-size gates, added coordinate filling and paper-frame support."""

from geometry import fill_short
from inputs import load
from runtime import ALL, OUT, np, table


def main():
    rows = []
    for short in ALL:
        data = load(short)
        with np.load(OUT / "derived" / f"{short}_features.npz") as source:
            paper_times = source["paper_times"]
            paper_nodes = source["paper_nodes"]
            added = source["paper_extra_filled"]
        for fish in range(3):
            post = data["times"] >= 300
            allowed = post & data["identity_ok"][:, fish] & data["pose_ok"][:, fish]
            nodes = data["raw"][:, fish].copy()
            complete = np.isfinite(nodes).all(axis=(1, 2))
            head = np.linalg.norm(nodes[:, 0] - nodes[:, 1], axis=1) > 12
            tail = np.linalg.norm(nodes[:, 2] - nodes[:, 1], axis=1) > 25
            nodes[head, 0] = np.nan
            nodes[tail, 2] = np.nan
            after_size = np.isfinite(nodes).all(axis=(1, 2))
            filled, changed = fill_short(nodes, data["times"], allowed, data["segment"][:, fish])
            after_fill = np.isfinite(filled).all(axis=(1, 2))
            paper_good = np.isfinite(paper_nodes[:, fish]).all(axis=(1, 2)) & (paper_times >= 300)
            rows.append(
                {
                    "recording": short,
                    "fish_slot_name": ["F", "M1", "M2"][fish],
                    "native_declared_post300_frames": int(post.sum()),
                    "native_identity_pose_accepted_frames": int(allowed.sum()),
                    "native_complete_before_size_gate": int((allowed & complete).sum()),
                    "native_head_length_rejected_nodes": int((allowed & head).sum()),
                    "native_tail_length_rejected_nodes": int((allowed & tail).sum()),
                    "native_complete_after_size_gate": int((allowed & after_size).sum()),
                    "native_added_node_samples": int(changed[allowed].sum()),
                    "native_complete_after_short_fill": int((allowed & after_fill).sum()),
                    "paper100_declared_post300_samples": int((paper_times >= 300).sum()),
                    "paper100_complete_filtered_samples": int(paper_good.sum()),
                    "paper100_valid_added_node_samples": int(added[paper_good, fish].sum()),
                    "note": "Size-rejected coordinates can be refilled only under the declared "
                    "<=0.05-second position-gap rule; identity gaps remain barriers",
                }
            )
        print(short, "paper processing audited", flush=True)
    table("paper_processing_coverage", rows)
    linkage_rows = []
    for pair in ("FM", "MM"):
        with np.load(OUT / "models" / f"{pair}_regimes.npz") as source:
            tree = source["linkage"]
        for i, row in enumerate(tree):
            linkage_rows.append(
                {
                    "pair_type": pair,
                    "merge": i,
                    "left": row[0],
                    "right": row[1],
                    "js_linkage_height": row[2],
                    "window_count": row[3],
                }
            )
    table("regime_linkage", linkage_rows)


if __name__ == "__main__":
    main()
