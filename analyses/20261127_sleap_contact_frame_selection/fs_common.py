"""Shared pieces of the frame-selection analysis: inputs, per-frame signals, scene features.

A *scene* is a fixed-length window of one recording. Signals are label-free: they come
from the per-view detections and the 3D export of a review package. Reviewer marks from
the ID-pass are read only to fit and to test the scene score.
"""

from __future__ import annotations

import csv
import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medaka3d import load_paths

HERE = Path(__file__).resolve().parent
VIEWS = ("top_cam", "side1_cam", "side2_cam")  # order of the view axis in the packages
SHORT = ("top", "side1", "side2")


def load_config(name: str = "config.toml") -> dict:
    """A configuration file of this folder: ``config.toml`` (set contact1) or another set's."""
    return tomllib.loads((HERE / name).read_text(encoding="utf-8"))


def data_parent() -> Path:
    return load_paths().raw_data_dir.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trial_of(experiment: str) -> str:
    """Trial label ``<group>_<trial>`` from a folder name ``YYYYMMDD_G_T_D_FCMC``."""
    from medaka3d.cohort import ExperimentId

    parsed = ExperimentId.parse(experiment)
    return f"{parsed.group}_{parsed.trial}"


def package_dir(cfg: dict, experiment: str) -> Path:
    path = (
        data_parent()
        / cfg["input"]["review_packages"]
        / experiment
        / cfg["input"]["recordings"][experiment]
    )
    if not path.is_dir():
        raise FileNotFoundError(f"review package missing: {path}")
    return path


def scene_frames(cfg: dict, fps: float) -> tuple[int, int]:
    """(first analysed frame, frames per scene) for a recording sampled at ``fps``."""
    expected = cfg["window"]["expected_fps"]
    if abs(fps - expected) > 1e-6:
        raise ValueError(f"recording fps {fps} differs from the configured {expected}")
    return round(cfg["window"]["start_s"] * fps), round(cfg["window"]["scene_seconds"] * fps)


@dataclass
class Recording:
    experiment: str
    trial: str
    package: Path
    fps: float
    n_frames: int
    signals: dict[str, np.ndarray]  # name -> bool per frame
    ndet: np.ndarray  # (frames, views) detected instances
    present: np.ndarray  # (frames, fish, views) fish assigned in a view
    min_mm: np.ndarray  # (frames,) distance of the closest pair, NaN if unknown
    reviewed: bool
    marks: dict[str, list[tuple[int, int]]]  # kind -> inclusive frame ranges


def load_recording(cfg: dict, experiment: str) -> Recording:
    pkg = package_dir(cfg, experiment)
    manifest = json.loads((pkg / "review_manifest.json").read_text(encoding="utf-8"))
    if manifest["experiment"] != experiment:
        raise ValueError(f"{pkg} is a package of {manifest['experiment']}")
    if list(manifest["node_names"]) != ["mouth", "pectoral", "tail"]:
        raise ValueError(f"{pkg}: unexpected node order {manifest['node_names']}")
    fps = float(manifest["fps"])

    with np.load(pkg / "detections.npz") as d:
        det, none = d["det"], int(d["none"])
    node_valid = (det != none).any(axis=4)  # (F, V, instances, nodes)
    inst_valid = node_valid.any(axis=3)
    ndet = inst_valid.sum(axis=2).astype(np.int8)
    partial = (inst_valid & ~node_valid.all(axis=3)).any(axis=2)
    n = det.shape[0]
    if n != cfg["window"]["expected_frames"]:
        raise ValueError(f"{experiment}: {n} frames, expected {cfg['window']['expected_frames']}")

    with np.load(pkg / "review_data.npz") as r:
        present = r["view_present"]
        xyz = r["xyz"]
        interpolated = r["is_interpolated"]
    pair = np.stack(
        [np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1) for a, b in ((0, 1), (0, 2), (1, 2))], axis=1
    )
    min_mm = np.where(np.isfinite(pair), pair, np.inf).min(axis=1)
    min_mm[~np.isfinite(min_mm)] = np.nan

    with np.load(pkg / "trajectory_flags.npz") as t:
        flags, flag_names = t["flags"], [str(x) for x in t["type_names"]]

    s: dict[str, np.ndarray] = {}
    for v, name in enumerate(SHORT):
        s[f"det<3 {name}"] = ndet[:, v] < 3
        s[f"det>3 {name}"] = ndet[:, v] > 3
        s[f"unassigned {name}"] = (~present[:, :, v]).any(axis=1) & (ndet[:, v] >= 3)
    s["det<3 any view"] = (ndet < 3).any(axis=1)
    s["det<3 a side view"] = (ndet[:, 1:] < 3).any(axis=1)
    s["det<3 two+ views"] = (ndet < 3).sum(axis=1) >= 2
    s["det>3 any view"] = (ndet > 3).any(axis=1)
    s["instance lacks a node"] = partial.any(axis=1)
    s["fish in <3 views"] = (present.sum(axis=2) < 3).any(axis=1)
    s["fish in <2 views"] = (present.sum(axis=2) < 2).any(axis=1)
    s["3D interpolated"] = interpolated.any(axis=1)
    with np.errstate(invalid="ignore"):
        s["closest pair <15 mm"] = min_mm < 15
        s["closest pair <8 mm"] = min_mm < 8
    for bit, name in enumerate(flag_names):
        s[f"qc {name}"] = ((flags >> bit) & 1).any(axis=1)

    reviewed, marks = False, {}
    summary_path = pkg / "id_pass" / "id_pass_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        reviewed = float(summary.get("watched_pct", 0)) >= cfg["score"]["min_watched_pct"]
    if reviewed:
        marks = read_marks(pkg / "id_pass" / "human_events.csv")
    return Recording(
        experiment, trial_of(experiment), pkg, fps, n, s, ndet, present, min_mm, reviewed, marks
    )


def read_marks(path: Path) -> dict[str, list[tuple[int, int]]]:
    """Reviewer ranges by ``human_events.csv`` kind; a point event is a one-frame range."""
    out: dict[str, set] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row["frame"]:
                continue
            start = int(float(row["frame"]))
            end = int(float(row["frame_end"])) if row["frame_end"] else start
            out.setdefault(row["kind"], set()).add((start, max(end, start)))
    return {kind: sorted(ranges) for kind, ranges in out.items()}


def scene_table(cfg: dict, rec: Recording) -> tuple[np.ndarray, np.ndarray, list[str], int, int]:
    """Scene features and labels of one recording.

    Returns ``(X, y, feature names, first frame, frames per scene)``. ``y`` marks scenes
    that overlap a reviewer range of a positive kind (all False if not reviewed).
    """
    start, size = scene_frames(cfg, rec.fps)
    n_scenes = (rec.n_frames - start) // size
    stop = start + n_scenes * size
    names = list(rec.signals)
    X = np.stack(
        [rec.signals[k][start:stop].reshape(n_scenes, size).mean(axis=1) for k in names], axis=1
    )
    clip = cfg["score"]["min_mm_clip"]
    closest = (
        np.where(np.isfinite(rec.min_mm), rec.min_mm, 1e3)[start:stop]
        .reshape(n_scenes, size)
        .min(axis=1)
    )
    X = np.column_stack([X, np.clip(closest, 0, clip) / clip])
    y = np.zeros(n_scenes, bool)
    for kind in cfg["score"]["positive_kinds"]:
        for a, b in rec.marks.get(kind, []):
            first, last = (a - start) // size, (b - start) // size
            if last < 0 or first > n_scenes - 1:
                continue
            y[max(first, 0) : min(last, n_scenes - 1) + 1] = True
    return X, y, [*names, "closest pair (clipped)"], start, size


class Scaler:
    def fit(self, X: np.ndarray) -> Scaler:
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-9
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


class Logistic:
    """L2-regularised logistic regression with balanced class weights (Newton steps)."""

    def __init__(self, l2: float, steps: int = 50):
        self.l2, self.steps = l2, steps

    def fit(self, X: np.ndarray, y: np.ndarray) -> Logistic:
        A = np.column_stack([X, np.ones(len(X))])
        rate = float(y.mean())
        w = np.where(y, 0.5 / max(rate, 1e-9), 0.5 / max(1 - rate, 1e-9))
        beta = np.zeros(A.shape[1])
        reg = np.eye(A.shape[1]) * self.l2
        reg[-1, -1] = 0.0
        for _ in range(self.steps):
            p = 1 / (1 + np.exp(-np.clip(A @ beta, -30, 30)))
            grad = A.T @ (w * (p - y)) + reg @ beta
            hess = (A * (w * p * (1 - p))[:, None]).T @ A + reg
            step = np.linalg.solve(hess, grad)
            beta -= step
            if np.abs(step).max() < 1e-7:
                break
        self.coef_, self.intercept_ = beta[:-1], float(beta[-1])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef_ + self.intercept_


def pick_spaced(
    score: np.ndarray, k: int, spacing: int, blocked: np.ndarray | None = None
) -> list[int]:
    """Indices of the ``k`` highest scores such that any two are at least ``spacing`` apart."""
    blocked = np.zeros(len(score), bool) if blocked is None else blocked.copy()
    taken: list[int] = []
    for i in np.argsort(-score, kind="stable"):
        if len(taken) == k:
            break
        if blocked[i]:
            continue
        taken.append(int(i))
        blocked[max(i - spacing + 1, 0) : i + spacing] = True
    return taken
