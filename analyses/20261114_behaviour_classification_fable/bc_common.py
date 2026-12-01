"""Shared helpers of the behaviour-classification re-analysis (RUN_LABEL fable).

Input reading reuses what the repository already has:

* chain slots and three-node poses: ``medaka3d.aquarium.reconstruct_pose``
  (mouth and tail triangulated from the chain's stored detection rows; the
  chain's pectoral anchor is kept; nothing is interpolated);
* human identity (ID-pass): the adapter functions of
  ``analyses/20261108_six_recording_identity/build_references.py``;
* experiment structure: ``medaka3d.cohort``.

Everything else here (BORIS parsing, pair states, evaluation) is written for
this analysis from the paper's Methods and the raw inputs.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tomllib
from pathlib import Path

import pandas as pd

from medaka3d import load_paths
from medaka3d.cohort import ExperimentId

HERE = Path(__file__).resolve().parent
SIX = HERE.parent / "20261108_six_recording_identity"


def load_config() -> dict:
    return tomllib.loads((HERE / "config.toml").read_text(encoding="utf-8"))


def data_parent() -> Path:
    return load_paths().raw_data_dir.parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=float) + "\n", encoding="utf-8")


def chain_label_source(cfg: dict, root: Path, name: str) -> Path:
    chain_dir = root / cfg["chain"]["dir_template"].format(rec=name)
    return chain_dir / cfg["chain"]["label_template"].format(rec=name, lam=cfg["lambda_mm"])


def frametimes_source(root: Path, name: str) -> Path:
    return root / load_paths().raw_data_dir.name / name / "top_cam" / "frametimes.npy"


class Stage:
    """Staged, hash-checked copies of the fixed inputs."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = Path(cfg["local_stage"]) / "inputs"
        self.manifest = json.loads((self.root / "stage_manifest.json").read_text())
        self._checked: set[str] = set()

    def path(self, key: str, *, verify: bool = True) -> Path:
        entry = self.manifest[key]
        if key.endswith(":boris"):
            path = Path(self.cfg["local_stage"]) / self.cfg["boris"]["local_dir"]
            path = path / self.cfg["recordings"][key.split(":")[0]]["boris"]
        else:
            path = self.root / entry["relative"]
        if verify and key not in self._checked:
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Staged input differs from the manifest: {key}")
            self._checked.add(key)
        return path

    def record(self, rec, key: str) -> Path:
        """Register a staged input in a provenance record under its source path."""
        entry = self.manifest[key]
        path = self.path(key)
        rec.inputs[key] = {
            "path": entry["source"],
            "staged": str(path),
            "size": entry["size"],
            "sha256": entry["sha256"],
        }
        return path


def trial_of(name: str) -> tuple[str, int]:
    """(group, trial) of a recording folder: the independent unit, never the folder."""
    return ExperimentId.parse(name).trial_key


def six_adapter():
    """The existing ID-pass adapter module (read-only reuse)."""
    if str(SIX) not in sys.path:
        sys.path.insert(0, str(SIX))
    import build_references

    return build_references


# --------------------------------------------------------------------------
# BORIS
# --------------------------------------------------------------------------

#: Behaviour groups fixed by the request. Keys are lower-cased BORIS behaviours.
BEHAVIOUR_GROUPS = {
    "qc": ("quick circle", "incomplete qc", "courtship"),
    "attack": ("attack", "attempted att", "dash"),
    "wrap": ("wrap",),
}
NARROW_GROUPS = {"qc": ("quick circle",), "attack": ("attack",), "wrap": ("wrap",)}


def load_boris_bouts(path: Path, fps: float = 166.0) -> pd.DataFrame:
    """START/STOP state events of one BORIS export as one row per bout.

    Frames are ``round(Time * fps)``; the bout covers [start_frame, stop_frame]
    inclusive. START and STOP are paired in time order within (subject,
    behaviour); an unpaired or out-of-order event raises.
    """
    df = pd.read_csv(path)
    df = df[df["Behavior type"].isin(["START", "STOP"])].copy()
    df["subject"] = df["Subject"].astype(str).str.strip().str.lower()
    df["behaviour"] = df["Behavior"].astype(str).str.strip().str.lower()
    rows = []
    for (subject, behaviour), g in df.groupby(["subject", "behaviour"], sort=False):
        g = g.sort_values("Time", kind="stable")
        kinds = g["Behavior type"].to_list()
        times = g["Time"].to_numpy(float)
        if len(kinds) % 2 or kinds[0::2] != ["START"] * (len(kinds) // 2):
            raise ValueError(f"{path.name}: unpaired START/STOP for {subject} {behaviour}")
        if kinds[1::2] != ["STOP"] * (len(kinds) // 2):
            raise ValueError(f"{path.name}: unpaired START/STOP for {subject} {behaviour}")
        for t0, t1 in zip(times[0::2], times[1::2], strict=True):
            if t1 < t0:
                raise ValueError(f"{path.name}: STOP before START for {subject} {behaviour}")
            rows.append(
                {
                    "subject": subject,
                    "behaviour": behaviour,
                    "start_s": float(t0),
                    "stop_s": float(t1),
                    "start_frame": round(t0 * fps),
                    "stop_frame": round(t1 * fps),
                }
            )
    columns = ["subject", "behaviour", "start_s", "stop_s", "start_frame", "stop_frame"]
    out = pd.DataFrame(rows, columns=columns)
    out = out.sort_values(["start_frame", "subject"]).reset_index(drop=True)
    out["duration_s"] = out.stop_s - out.start_s
    return out


def subject_pair(subject: str) -> tuple[str, str] | None:
    """BORIS subject code -> (actor, target) fish names, or None if not a pair.

    'm1tf' = M1 towards F; 'm2tm1' = M2 towards M1; 'm1m2' = undirected M1-M2.
    Single-fish subjects ('f', 'm1', 'm2') are not pair behaviours.
    """
    names = {"f": "F", "m1": "M1", "m2": "M2"}
    s = subject.lower()
    if "t" in s and s not in names:
        a, _, b = s.partition("t")
        if a in names and b in names and a != b:
            return names[a], names[b]
    if s == "m1m2":
        return "M1", "M2"
    return None
