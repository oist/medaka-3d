"""Select set contact2 with the contact1 score, unchanged, on recordings without marks.

contact2 covers the 41 recordings (15 trials) that had no review package when contact1
was selected. None of them has an ID-pass, so there is nothing to refit the score on:
the score model written by the contact1 run (``[score_from]`` in
``config_contact2.toml``) is read, its SHA-256 checked, and applied as it is. The run
also checks that the scene window and the features are the ones the score was fitted
on. Everything after the score (guard, episodes, allocation, picks, holdout, batches)
is the code of ``select_moments.py`` with the numbers of ``config_contact2.toml``.

    .venv\\Scripts\\python.exe analyses/20261127_sleap_contact_frame_selection/select_contact2.py
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import fs_common as fs
import numpy as np
import select_moments as sm

from medaka3d import load_paths
from medaka3d.provenance import provenance

CONFIG = "config_contact2.toml"


def frozen_score(cfg: dict) -> tuple[fs.Scaler, fs.Logistic, float, dict, Path, Path]:
    """The contact1 score: (scaler, model, reviewed base rate, model dict, its paths)."""
    run = cfg["score_from"]["run"]
    run_dir = load_paths().work_dir / "analyses" / cfg["analysis"]["slug"] / run
    record_path = run_dir / "select_moments.provenance.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record["status"] != "ok":
        raise SystemExit(f"{run} did not finish: {record['status']}")
    model_path = run_dir / "score_model.json"
    digest = fs.sha256(model_path)
    if digest != cfg["score_from"]["score_model_sha256"]:
        raise SystemExit(f"{model_path} has SHA-256 {digest}, not the configured one")
    source = record["params"]["config"]
    for section, keys in (
        ("window", ("start_s", "expected_fps", "scene_seconds")),
        ("score", ("min_mm_clip",)),
    ):
        for key in keys:
            if cfg[section][key] != source[section][key]:
                raise SystemExit(
                    f"[{section}] {key} = {cfg[section][key]} here but "
                    f"{source[section][key]} in {run}; the score would read other features"
                )
    model_dict = json.loads(model_path.read_text(encoding="utf-8"))
    scaler = fs.Scaler()
    scaler.mean, scaler.std = np.array(model_dict["mean"]), np.array(model_dict["std"])
    model = fs.Logistic(l2=float("nan"))
    model.coef_, model.intercept_ = np.array(model_dict["coef"]), float(model_dict["intercept"])
    base_rate = float(record["params"]["reviewed_base_rate"])
    return scaler, model, base_rate, model_dict, model_path, record_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Do not hash the inputs. For a trial run only; the record says so.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Write the run here instead of work_dir/analyses/<slug> (trial runs only).",
    )
    args = parser.parse_args()

    cfg = fs.load_config(CONFIG)
    scaler, model, base_rate, model_dict, model_path, record_path = frozen_score(cfg)
    recordings = sm.load_recordings(cfg)
    features = sm.names_of(recordings)
    if features != model_dict["features"]:
        raise SystemExit(f"features differ from the score's:\n{features}\n{model_dict['features']}")
    reviewed = sorted(e for e, d in recordings.items() if d["rec"].reviewed)
    quota, trial_of, excluded_counts = sm.score_and_allocate(
        cfg, recordings, scaler, model, base_rate
    )
    rows, allocation = sm.pick_rows(cfg, recordings, quota)
    fields = sm.finish_rows(cfg, rows, trial_of)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"selection_{cfg['package']['set_name']}_{stamp}"
    out_dir = sm.output_dir(cfg, run_id, args.out_root)
    with provenance("select_contact2", out_dir) as record:
        record.params_from(args)
        record.param("run_id", run_id)
        record.param("config", cfg)
        record.param("n_trials", len(set(trial_of.values())))
        record.param("reviewed_recordings", reviewed)
        record.param("excluded_frames", excluded_counts)
        record.param("reviewed_base_rate_of_score", base_rate)
        record.input("score_model", model_path, sha256=cfg["score_from"]["score_model_sha256"])
        record.input("score_run_record", record_path, sha256=fs.sha256(record_path))
        summary = sm.write_run(
            record,
            out_dir,
            cfg,
            recordings,
            rows,
            fields,
            allocation,
            {**model_dict, "applied_unchanged_from": cfg["score_from"]["run"]},
            args.skip_hash,
        )

    print(f"\nwrote {out_dir}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
