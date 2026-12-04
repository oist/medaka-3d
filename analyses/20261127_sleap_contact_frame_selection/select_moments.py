"""Select the moments to label next, from every recording that has a review package.

A moment is one frame index of one recording, labelled in all three views.

1. Score every 0.5 s scene after 300 s with a logistic score fitted on the reviewer's
   marks of the fully reviewed recordings (tested by ``validate_ranking.py``).
2. Drop scenes within the guard distance of a benchmark frame or an existing label.
3. Join scenes above the threshold into episodes, so one event cannot fill the list.
4. Give every trial a floor, share the rest in proportion to the number of scenes the
   score expects a reviewer to mark (capped), and split a trial's share over its
   recordings the same way.
5. In a recording take episode peaks first, then second moments of long episodes, then
   the best remaining scenes outside episodes.
6. Set a fixed number of moments per trial aside for evaluation, by episode.

The table is written under ``work_dir/analyses/<slug>/<run id>/`` with a provenance
record that carries the SHA-256 of every input file. This is set ``contact1``
(``config.toml``); ``select_contact2.py`` applies the score fitted here, unchanged, to
recordings without reviewer marks.

    .venv\\Scripts\\python.exe analyses/20261127_sleap_contact_frame_selection/select_moments.py
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import fs_common as fs
import numpy as np

from medaka3d import load_paths
from medaka3d.provenance import provenance


def read_excluded(cfg: dict) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Frames that must stay unlabelled or are labelled already, by experiment."""
    frames: dict[str, set[int]] = defaultdict(set)
    counts = {}
    for key in ("benchmark_manifest", "labelled_ledger"):
        path = fs.data_parent() / cfg["input"][key]
        seen = set()
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                frames[row["experiment"]].add(int(row["frame_idx"]))
                seen.add((row["experiment"], int(row["frame_idx"])))
        counts[key] = len(seen)
    return {k: np.array(sorted(v)) for k, v in frames.items()}, counts


def blocked_scenes(
    excluded: np.ndarray | None, n_scenes: int, start: int, size: int, guard: int
) -> np.ndarray:
    out = np.zeros(n_scenes, bool)
    if excluded is None:
        return out
    for frame in excluded:
        first = (frame - guard - start) // size
        last = (frame + guard - start) // size
        if last >= 0 and first <= n_scenes - 1:
            out[max(first, 0) : min(last, n_scenes - 1) + 1] = True
    return out


def find_episodes(score: np.ndarray, usable: np.ndarray, threshold: float, gap: int) -> list[dict]:
    above = np.flatnonzero((score > threshold) & usable)
    if above.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(above) > gap + 1)
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [above.size - 1]])
    episodes = []
    for s, e in zip(starts, ends, strict=True):
        members = above[s : e + 1]
        peak = int(members[np.argmax(score[members])])
        episodes.append(
            {
                "first": int(members[0]),
                "last": int(members[-1]),
                "members": members,
                "peak": peak,
                "peak_score": float(score[peak]),
            }
        )
    return episodes


def largest_remainder(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Split ``total`` in proportion to ``weights``; equal shares if all weights are 0."""
    keys = sorted(weights)
    if total <= 0 or not keys:
        return dict.fromkeys(keys, 0)
    w = np.array([weights[k] for k in keys], dtype=float)
    w = np.ones(len(keys)) if w.sum() <= 0 else w
    exact = total * w / w.sum()
    base = np.floor(exact).astype(int)
    order = np.argsort(-(exact - base), kind="stable")
    for i in order[: total - int(base.sum())]:
        base[i] += 1
    return {k: int(b) for k, b in zip(keys, base, strict=True)}


def allocate(
    cfg: dict, weight_by_recording: dict[str, float], trial_of: dict[str, str]
) -> dict[str, int]:
    """Moments per recording: a floor per trial, the rest in proportion to the weights."""
    sel = cfg["selection"]
    trials = sorted(set(trial_of.values()))
    mass = {t: sum(n for r, n in weight_by_recording.items() if trial_of[r] == t) for t in trials}
    quota = dict.fromkeys(trials, sel["floor_per_trial"])
    left = sel["total_moments"] - sum(quota.values())
    open_trials = set(trials)
    while left > 0 and open_trials:
        share = largest_remainder(left, {t: mass[t] for t in open_trials})
        left = 0
        for t, extra in share.items():
            room = sel["cap_per_trial"] - quota[t]
            quota[t] += min(extra, room)
            if extra >= room:
                left += extra - room
                open_trials.discard(t)
    if left:
        raise ValueError(f"{left} moments could not be placed under the per-trial cap")
    per_recording = {}
    for t in trials:
        members = {r: weight_by_recording[r] for r in weight_by_recording if trial_of[r] == t}
        floor = min(sel["min_per_recording"], quota[t] // len(members))
        share = largest_remainder(quota[t] - floor * len(members), members)
        for r in members:
            per_recording[r] = floor + share[r]
    return per_recording


def pick_in_recording(
    cfg: dict, score: np.ndarray, usable: np.ndarray, episodes: list[dict], quota: int
) -> list[dict]:
    sel = cfg["selection"]
    spacing = sel["spacing_scenes"]
    taken: list[dict] = []
    near = np.zeros(len(score), bool)

    def take(scene: int, kind: str, episode: int | None) -> None:
        taken.append({"scene": scene, "kind": kind, "episode": episode})
        near[max(scene - spacing + 1, 0) : scene + spacing] = True

    ranked = sorted(range(len(episodes)), key=lambda i: -episodes[i]["peak_score"])
    for i in ranked:
        if len(taken) == quota:
            return taken
        if not near[episodes[i]["peak"]]:
            take(episodes[i]["peak"], "episode_peak", i)
    if sel["max_per_episode"] >= 2:
        have = {t["episode"] for t in taken}
        for i in ranked:
            if len(taken) == quota:
                return taken
            ep = episodes[i]
            if i not in have or ep["last"] - ep["first"] + 1 < sel["second_pick_min_scenes"]:
                continue
            free = [m for m in ep["members"] if not near[m]]
            if free:
                take(int(max(free, key=lambda m: score[m])), "episode_second", i)
    inside = np.zeros(len(score), bool)
    for ep in episodes:
        inside[ep["first"] : ep["last"] + 1] = True
    rest = np.where(usable & ~inside, score, -np.inf)
    for scene in np.argsort(-rest, kind="stable"):
        if len(taken) == quota or not np.isfinite(rest[scene]):
            break
        if not near[scene]:
            take(int(scene), "outside_episodes", None)
    return taken


def load_recordings(cfg: dict) -> dict[str, dict]:
    """Signals and scene features of every configured recording, in configuration order."""
    recordings = {}
    for experiment in cfg["input"]["recordings"]:
        rec = fs.load_recording(cfg, experiment)
        X, y, _names, start, size = fs.scene_table(cfg, rec)
        recordings[experiment] = {"rec": rec, "X": X, "y": y, "start": start, "size": size}
        print(
            f"loaded {experiment}  reviewed={rec.reviewed}  scenes={len(y)}  at mark={int(y.sum())}"
        )
    return recordings


def score_and_allocate(
    cfg: dict, recordings: dict[str, dict], scaler: fs.Scaler, model: fs.Logistic, base_rate: float
) -> tuple[dict[str, int], dict[str, str], dict[str, int]]:
    """Score, guard and episodes per recording; returns (quota, trial of, excluded counts)."""
    sel = cfg["selection"]
    excluded, excluded_counts = read_excluded(cfg)
    trial_of = {e: d["rec"].trial for e, d in recordings.items()}
    # The fit weights both classes equally; undo that to read the score as a probability.
    prior_shift = float(np.log((1 - base_rate) / base_rate))
    for experiment, d in recordings.items():
        d["score"] = model.decision_function(scaler.transform(d["X"]))
        d["blocked"] = blocked_scenes(
            excluded.get(experiment), len(d["score"]), d["start"], d["size"], sel["guard_frames"]
        )
        d["episodes"] = find_episodes(
            d["score"], ~d["blocked"], sel["episode_threshold"], sel["episode_gap_scenes"]
        )
        probability = 1 / (1 + np.exp(-(d["score"] - prior_shift)))
        d["expected_marked_scenes"] = float(probability[~d["blocked"]].sum())
    quota = allocate(cfg, {e: d["expected_marked_scenes"] for e, d in recordings.items()}, trial_of)
    return quota, trial_of, excluded_counts


def pick_rows(
    cfg: dict, recordings: dict[str, dict], quota: dict[str, int]
) -> tuple[list[dict], list[dict]]:
    """The chosen moments (one row each) and the allocation table."""
    rows, allocation = [], []
    for experiment, d in recordings.items():
        rec, start, size = d["rec"], d["start"], d["size"]
        picks = pick_in_recording(cfg, d["score"], ~d["blocked"], d["episodes"], quota[experiment])
        if len(picks) != quota[experiment]:
            raise ValueError(
                f"{experiment}: {len(picks)} moments found for a quota of {quota[experiment]}"
            )
        marked = np.zeros(rec.n_frames, bool)
        for kind in cfg["score"]["positive_kinds"]:
            for a, b in rec.marks.get(kind, []):
                marked[a : b + 1] = True
        for p in picks:
            a = start + p["scene"] * size
            seen = rec.present[a : a + size].sum(axis=(1, 2))
            frame = a + int(np.argmin(seen))
            ep = d["episodes"][p["episode"]] if p["episode"] is not None else None
            closest = rec.min_mm[a : a + size]
            rows.append(
                {
                    "experiment": experiment,
                    "trial": rec.trial,
                    "package": rec.package.name,
                    "frame": frame,
                    "time_s": round(frame / rec.fps, 3),
                    "scene": p["scene"],
                    "score": round(float(d["score"][p["scene"]]), 3),
                    "pick_kind": p["kind"],
                    "episode_id": f"{experiment}:e{p['episode']:04d}"
                    if ep
                    else f"{experiment}:s{p['scene']:05d}",
                    "episode_first_frame": start + ep["first"] * size if ep else a,
                    "episode_last_frame": start + (ep["last"] + 1) * size - 1
                    if ep
                    else a + size - 1,
                    "closest_pair_mm": round(float(np.nanmin(closest)), 1)
                    if np.isfinite(closest).any()
                    else "",
                    **{f"n_det_{v}": int(rec.ndet[frame, i]) for i, v in enumerate(fs.SHORT)},
                    "fish_view_pairs_seen_of_9": int(seen.min()),
                    "reviewed": rec.reviewed,
                    "at_reviewer_mark": bool(marked[max(a - size, 0) : a + 2 * size].any())
                    if rec.reviewed
                    else "",
                }
            )
        allocation.append(
            {
                "experiment": experiment,
                "trial": rec.trial,
                "reviewed": rec.reviewed,
                "scenes": len(d["score"]),
                "scenes_blocked_by_guard": int(d["blocked"].sum()),
                "episodes": len(d["episodes"]),
                "expected_marked_scenes": round(d["expected_marked_scenes"], 1),
                "quota": quota[experiment],
                **{
                    k: sum(p["kind"] == k for p in picks)
                    for k in ("episode_peak", "episode_second", "outside_episodes")
                },
            }
        )
    return rows, allocation


def finish_rows(cfg: dict, rows: list[dict], trial_of: dict[str, str]) -> list[str]:
    """Holdout by whole episode, batches, moment ids; sorts ``rows`` and returns the columns."""
    rng = np.random.default_rng(cfg["holdout"]["seed"])
    held: set[str] = set()
    for trial in sorted(set(trial_of.values())):
        by_episode = Counter(r["episode_id"] for r in rows if r["trial"] == trial)
        ids = sorted(by_episode)
        rng.shuffle(ids)
        n = 0
        for episode_id in ids:
            if n >= cfg["holdout"]["per_trial"]:
                break
            held.add(episode_id)
            n += by_episode[episode_id]

    rows.sort(key=lambda r: (r["experiment"], r["frame"]))
    n_batches = -(-len(rows) // cfg["package"]["batch_size"])
    set_name = cfg["package"]["set_name"]
    for i, r in enumerate(rows):
        r["planned_use"] = "holdout_evaluation" if r["episode_id"] in held else "train"
        r["batch"] = i % n_batches + 1
        r["moment_id"] = f"{set_name}_{i + 1:04d}"
    order = Counter()
    for r in rows:
        order[r["batch"]] += 1
        r["order_in_batch"] = order[r["batch"]]
    return ["moment_id", "batch", "order_in_batch", "planned_use"] + [
        k for k in rows[0] if k not in ("moment_id", "batch", "order_in_batch", "planned_use")
    ]


def output_dir(cfg: dict, run_id: str, out_root: Path | None) -> Path:
    root = out_root or load_paths().work_dir / "analyses" / cfg["analysis"]["slug"]
    return root / run_id


def write_run(
    record,
    out_dir: Path,
    cfg: dict,
    recordings: dict[str, dict],
    rows: list[dict],
    fields: list[str],
    allocation: list[dict],
    score_model: dict,
    skip_hash: bool,
) -> dict:
    """Hash the inputs into ``record`` and write the tables; returns the summary."""
    for key in ("benchmark_manifest", "labelled_ledger"):
        path = fs.data_parent() / cfg["input"][key]
        record.input(key, path, sha256=fs.sha256(path))
    for experiment, d in recordings.items():
        names = list(cfg["input"]["package_files"])
        names += cfg["input"]["id_pass_files"] if d["rec"].reviewed else []
        for name in names:
            path = d["rec"].package / name
            digest = None if skip_hash else fs.sha256(path)
            record.input(f"{experiment}/{name}", path, sha256=digest)
        print(f"recorded inputs of {experiment}")

    table = out_dir / "candidates.csv"
    with open(table, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    record.output("candidates", table, sha256=fs.sha256(table))
    alloc = out_dir / "allocation.csv"
    with open(alloc, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(allocation[0]))
        writer.writeheader()
        writer.writerows(allocation)
    record.output("allocation", alloc)
    model_path = out_dir / "score_model.json"
    model_path.write_text(json.dumps(score_model, indent=1), encoding="utf-8")
    record.output("score_model", model_path)
    summary = summarise(rows, allocation)
    record.param("summary", summary)
    return summary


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

    cfg = fs.load_config()
    recordings = load_recordings(cfg)
    reviewed = [d for d in recordings.values() if d["rec"].reviewed]
    scaler = fs.Scaler().fit(np.vstack([d["X"] for d in reviewed]))
    model = fs.Logistic(cfg["score"]["l2"]).fit(
        scaler.transform(np.vstack([d["X"] for d in reviewed])),
        np.concatenate([d["y"] for d in reviewed]),
    )
    base_rate = float(np.concatenate([d["y"] for d in reviewed]).mean())
    quota, trial_of, excluded_counts = score_and_allocate(cfg, recordings, scaler, model, base_rate)
    rows, allocation = pick_rows(cfg, recordings, quota)
    fields = finish_rows(cfg, rows, trial_of)

    run_id = f"selection_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = output_dir(cfg, run_id, args.out_root)
    with provenance("select_moments", out_dir) as record:
        record.params_from(args)
        record.param("run_id", run_id)
        record.param("config", cfg)
        record.param("n_trials", len(set(trial_of.values())))
        record.param(
            "reviewed_recordings", sorted(e for e, d in recordings.items() if d["rec"].reviewed)
        )
        record.param("excluded_frames", excluded_counts)
        record.param("reviewed_base_rate", base_rate)
        score_model = {
            "features": names_of(recordings),
            "mean": scaler.mean.tolist(),
            "std": scaler.std.tolist(),
            "coef": model.coef_.tolist(),
            "intercept": model.intercept_,
            "fitted_on": sorted(e for e, d in recordings.items() if d["rec"].reviewed),
        }
        summary = write_run(
            record, out_dir, cfg, recordings, rows, fields, allocation, score_model, args.skip_hash
        )

    print(f"\nwrote {out_dir}")
    print(json.dumps(summary, indent=1))


def names_of(recordings: dict) -> list[str]:
    rec = next(iter(recordings.values()))["rec"]
    return [*rec.signals, "closest pair (clipped)"]


def summarise(rows: list[dict], allocation: list[dict]) -> dict:
    per_trial = {}
    for trial in sorted({r["trial"] for r in rows}):
        mine = [r for r in rows if r["trial"] == trial]
        per_trial[trial] = {
            "moments": len(mine),
            "holdout": sum(r["planned_use"] != "train" for r in mine),
            "episodes_available": sum(a["episodes"] for a in allocation if a["trial"] == trial),
            "episode_peak": sum(r["pick_kind"] == "episode_peak" for r in mine),
            "episode_second": sum(r["pick_kind"] == "episode_second" for r in mine),
            "outside_episodes": sum(r["pick_kind"] == "outside_episodes" for r in mine),
        }
    reviewed = [r for r in rows if r["reviewed"]]
    return {
        "moments": len(rows),
        "batches": dict(Counter(r["batch"] for r in rows)),
        "holdout": sum(r["planned_use"] != "train" for r in rows),
        "distinct_episodes": len({r["episode_id"] for r in rows}),
        "per_trial": per_trial,
        "in_reviewed_recordings": len(reviewed),
        "of_those_at_a_reviewer_mark": sum(r["at_reviewer_mark"] is True for r in reviewed),
        "frames_with_fewer_than_3_detections": {
            v: sum(r[f"n_det_{v}"] < 3 for r in rows) for v in fs.SHORT
        },
        "frames_with_more_than_3_detections": {
            v: sum(r[f"n_det_{v}"] > 3 for r in rows) for v in fs.SHORT
        },
        "scenes_blocked_by_guard": sum(a["scenes_blocked_by_guard"] for a in allocation),
    }


if __name__ == "__main__":
    main()
