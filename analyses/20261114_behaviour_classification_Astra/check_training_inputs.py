"""Validate training input contracts with the repository's existing ID adapter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from preflight import CACHE, HERE, TRAIN, digest, write_csv

from medaka3d.eval.review_identity import interval_weights
from medaka3d.provenance import provenance


def main() -> None:
    adapter_path = HERE.parent / "20261108_six_recording_identity" / "build_references.py"
    spec = importlib.util.spec_from_file_location("existing_id_reference_adapter", adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    import csv

    inventory = list(csv.DictReader((HERE / "_outputs/preflight/input_inventory.csv").open()))
    out = HERE / "_outputs" / "training_input_checks"
    reports = []
    with provenance("astra_training_input_checks", out) as prov:
        prov.input("existing_adapter", adapter_path, sha256=digest(adapter_path))
        prov.input("source", Path(__file__), sha256=digest(Path(__file__)))
        for row in inventory:
            if row["short_id"] not in TRAIN:
                continue
            name = row["recording"]
            base = CACHE / name
            chain = CACHE / "chain" / Path(row["chain_source"]).name
            with np.load(chain) as z:
                xyz, slot_track = z["xyz"], z["slot_track"]
            n = len(xyz)
            chain_valid = np.isfinite(xyz).all(axis=2) & (slot_track >= 0)
            table = base / f"{row['package']}_3d.csv"
            manifest = json.loads((base / "review_manifest.json").read_text())
            assert digest(table) == manifest["sources"]["csv_3d"]["sha256"]
            pos, _interpolated = adapter.load_package_positions(table, n)
            slot_of_id, facts = adapter.package_to_slots(pos, xyz, chain_valid, 1.0)
            if facts["matched_fraction"] < 0.995:
                raise ValueError(f"Insufficient package-to-chain match: {name}: {facts}")
            names, _covered, _danger, _bad_pose, review = adapter.id_pass_codes(
                base / "id_pass", n, ["F", "M1", "M2"]
            )
            name_code = adapter.to_slots(names, slot_of_id, np.int8(-1))
            assert name_code.shape == xyz.shape[:2]
            times_by_view = {
                view: np.load(base / view / "frametimes.npy")
                for view in ("top_cam", "side1_cam", "side2_cam")
            }
            for values in times_by_view.values():
                assert values.shape == (2, n)
                assert np.array_equal(values[0], np.arange(1, n + 1))
                assert np.isfinite(values[1]).all() and np.all(np.diff(values[1]) > 0)
            times = times_by_view["top_cam"][1]
            _weights, expected = interval_weights(times, 300.0)
            with np.load(base / "review_data.npz", allow_pickle=False) as z:
                assert np.array_equal(z["frames"], np.arange(n))
                assert z["fish_ids"].tolist() == ["ID_1", "ID_2", "ID_3"]
                assert z["node_names"].tolist() == ["mouth", "pectoral", "tail"]
                assert z["nodes3d"].shape == z["nodes3d_filled"].shape == (n, 3, 3, 3)
                assert np.allclose(z["xyz"], pos, equal_nan=True, atol=1e-3)
                source_codes = np.unique(z["node_source"]).tolist()
            reports.append(
                {
                    "recording": name,
                    "split": "training_contract_check",
                    "frames": n,
                    "first_frame_at_or_after_300s": int(np.searchsorted(times, 300)),
                    "first_acquisition_time_s": float(times[0]),
                    "last_acquisition_time_s": float(times[-1]),
                    "max_abs_acquisition_minus_frame_over_166_s": float(
                        np.max(np.abs(times - np.arange(n) / 166))
                    ),
                    "max_cross_camera_clock_difference_s": max(
                        float(np.max(np.abs(v[1] - times))) for v in times_by_view.values()
                    ),
                    "expected_post_300_seconds": expected,
                    "package_match_fraction": facts["matched_fraction"],
                    "package_same_index_fraction": facts["same_index_fraction"],
                    "swap_replay_matches_segments": review["swap_replay_matches_segments"],
                    "node_source_codes": json.dumps(source_codes),
                    "no_identity_method_scored": True,
                }
            )
            print(name, "contract checks passed", flush=True)
            for f in [chain, table, base / "review_data.npz", base / "review_manifest.json"]:
                prov.input(f"{name}:{f.name}", f, sha256=digest(f))
        write_csv(out / "training_contract_checks.csv", reports)
        prov.output(
            "training_contract_checks",
            out / "training_contract_checks.csv",
            sha256=digest(out / "training_contract_checks.csv"),
        )


if __name__ == "__main__":
    main()
