"""Model-free sequential exposure and original-bout exclusion accounting."""

import json

from inputs import PAIRS, load
from model_data import TARGETS, record, support
from runtime import ALL, OUT, np, pd, table


def main():
    exposures, event_rows, source_rows, discrepancies, vocabulary = [], [], [], [], []
    for short in ALL:
        data, nodes = record(short), load(short)
        n = len(data["times"])
        post = data["times"] >= 300
        weights = data["weights"]
        for fish in range(3):
            valid = post & nodes["identity_ok"][:, fish] & nodes["pose_ok"][:, fish]
            for node in range(3):
                for code in np.unique(nodes["node_source"][:, fish, node]):
                    selected = valid & (nodes["node_source"][:, fish, node] == code)
                    before = np.isfinite(nodes["raw"][:, fish, node]).all(axis=1)
                    after = np.isfinite(nodes["filled"][:, fish, node]).all(axis=1)
                    source_rows.append(
                        {
                            "recording": short,
                            "fish": fish,
                            "node": node,
                            "source_code": code,
                            "supported_frames": int(selected.sum()),
                            "present_before_final_fill": int((selected & before).sum()),
                            "present_after_final_fill": int((selected & after).sum()),
                            "anchor_interpolation_flag": int(
                                (selected & nodes["interpolated"][:, fish]).sum()
                            ),
                        }
                    )
        for p, (a, b) in enumerate(PAIRS[:3]):
            stages = {"declared_post300": post.copy()}
            stages["supported_identity"] = post & data["identity_ok"][:, [a, b]].all(axis=1)
            stages["acceptable_pose"] = stages["supported_identity"] & data["pose_ok"][
                :, [a, b]
            ].all(axis=1)
            stages["required_nodes"] = stages["acceptable_pose"] & data["valid"][:, p]
            stages["speed_context"] = stages["required_nodes"] & (data["state6"][:, p] >= 0)
            stages["paper_state_range"] = stages["speed_context"] & (data["state3"][:, p] >= 0)
            stages["three_fish_temporal_context"] = (
                stages["paper_state_range"] & data["context"][:, p]
            )
            for name, keep in stages.items():
                exposures.append(
                    {
                        "recording": short,
                        "pair": p,
                        "pair_type": "FM" if p < 2 else "MM",
                        "stage": name,
                        "frames": int(keep.sum()),
                        "seconds": float(weights[keep].sum()),
                        "expected_seconds": float(weights[post].sum()),
                        "coverage_fraction": float(weights[keep].sum() / weights[post].sum()),
                    }
                )
        for target in TARGETS:
            _, categorical = support(short, target)
            _, factorial = support(short, target, family="factorial")
            for event in data["bouts"].loc[data["bouts"].family == target].itertuples():
                if event.actor < 0:
                    original = event.stop - event.start
                    event_rows.append(
                        {
                            "recording": short,
                            "trial": short.rsplit("_", 1)[0],
                            "bout_id": event.bout_id,
                            "family": target,
                            "label": event.label,
                            "subject": event.subject,
                            "pair_type": "unresolved",
                            "start_frame": event.start,
                            "stop_frame_exclusive": event.stop,
                            "original_frames": original,
                            "annotated_frame_exposure_s": original / 166,
                            "categorical_usable_frames": 0,
                            "factorial_usable_frames": 0,
                            "lost_additional_temporal_context": 0,
                            "evaluable_categorical": False,
                            "evaluable_factorial": False,
                            "fraction_usable": 0.0,
                            "primary_reason": "unresolved_annotation_partner",
                            "unresolved_annotation_partner": original,
                        }
                    )
                    continue
                p = next(
                    i for i, pair in enumerate(PAIRS) if set(pair) == {event.actor, event.target}
                )
                a, b = PAIRS[p]
                lo, hi = max(0, event.start), min(n, event.stop)
                index = np.arange(lo, hi)
                original = event.stop - event.start
                gates = {
                    "before_300_seconds": data["times"][index] >= 300,
                    "outside_media_bounds": index < int(data["annotation_end_frame"]),
                    "unresolved_or_unusable_identity": data["identity_ok"][index][:, [a, b]].all(
                        axis=1
                    ),
                    "human_bad_pose": data["pose_ok"][index][:, [a, b]].all(axis=1),
                    "missing_required_nodes": data["valid"][index, p],
                    "missing_speed_context": data["state6"][index, p] >= 0,
                    "outside_paper_state_range": data["state3"][index, p] >= 0,
                    "excluded_other_annotation": categorical[index, p],
                }
                retained = np.ones(len(index), bool)
                losses = {"outside_recording": original - len(index)}
                for reason, gate in gates.items():
                    losses[reason] = int((retained & ~gate).sum())
                    retained &= gate
                usable = int(retained.sum())
                assert sum(losses.values()) + usable == original
                row = {
                    "recording": short,
                    "trial": short.rsplit("_", 1)[0],
                    "bout_id": event.bout_id,
                    "family": target,
                    "label": event.label,
                    "subject": event.subject,
                    "pair_type": "FM" if p < 2 else "MM",
                    "start_frame": event.start,
                    "stop_frame_exclusive": event.stop,
                    "original_frames": original,
                    "annotated_frame_exposure_s": original / 166,
                    "categorical_usable_frames": usable,
                    "factorial_usable_frames": int(factorial[index, p].sum()),
                    "lost_additional_temporal_context": int(
                        (categorical[index, p] & ~factorial[index, p]).sum()
                    ),
                    "evaluable_categorical": usable > 0,
                    "evaluable_factorial": bool(factorial[index, p].any()),
                    "fraction_usable": usable / original,
                    "primary_reason": "evaluable"
                    if usable == original
                    else "partially_usable"
                    if usable
                    else max(losses, key=losses.get),
                    **losses,
                }
                event_rows.append(row)
        contracts = json.loads((OUT / "derived" / f"{short}_contracts.json").read_text())
        discrepancies += contracts["annotation_image_discrepancies"]
        vocabulary.extend(
            {
                "recording": short,
                "label": label,
                "family": family,
                "subject": subject,
                "n_bouts_or_points": int(count),
            }
            for (label, family, subject), count in data["bouts"]
            .groupby(["label", "family", "subject"])
            .size()
            .items()
        )
        print(short, "coverage audited", flush=True)
    table("coverage_waterfall", exposures)
    events = table("bout_exclusion_audit", event_rows)
    assert not events.bout_id.duplicated().any()
    table(
        "bout_exclusion_totals",
        events.groupby(["recording", "family", "pair_type"], as_index=False).agg(
            annotated_bouts=("bout_id", "size"),
            evaluable_categorical=("evaluable_categorical", "sum"),
            evaluable_factorial=("evaluable_factorial", "sum"),
            annotated_frames=("original_frames", "sum"),
            usable_frames=("categorical_usable_frames", "sum"),
        ),
    )
    table("node_source_audit", source_rows)
    table("boris_frame_discrepancies", pd.DataFrame(discrepancies))
    table("annotation_vocabulary", vocabulary)


if __name__ == "__main__":
    main()
