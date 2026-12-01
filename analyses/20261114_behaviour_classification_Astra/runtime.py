"""Astra-local runtime, output locations and provenance helpers."""
# isort: skip_file
# ruff: noqa: E402
# Environment and isolated dependency paths must precede numerical imports.

import os
import sys
from pathlib import Path

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    # Yield CPU priority to unrelated training and interactive sessions.
    # Explicit HANDLE types are essential on 64-bit Windows: default ctypes
    # integer conversion can truncate the pseudo-handle and silently fail.
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel.SetPriorityClass.restype = wintypes.BOOL
    if not _kernel.SetPriorityClass(_kernel.GetCurrentProcess(), 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())

HERE = Path(__file__).resolve().parent
OUT = HERE / "_outputs"
sys.path.insert(0, str(OUT / "deps"))
sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["MPLCONFIGDIR"] = str(OUT / "mpl")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import json
import tomllib
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

_thread_limit = threadpool_limits(limits=2)

from medaka3d.provenance import provenance

CFG = tomllib.loads((HERE / "config.toml").read_text())
TRAIN = tuple(CFG["splits"]["train"])
TEST = tuple(CFG["splits"]["same_trio_test"] + CFG["splits"]["new_trio_test"])
ALL = TRAIN + TEST
TABLES = OUT / "results" / "tables"
FIGURES = OUT / "results" / "figures"
for directory in (TABLES, FIGURES, OUT / "derived", OUT / "models"):
    directory.mkdir(parents=True, exist_ok=True)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def json_write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def table(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = TABLES / f"{name}.csv"
    with provenance(f"astra_table_{name}", TABLES) as record:
        record.input("registered_design", OUT / "registration/v1/registration.json")
        record.input("config", HERE / "config.toml", sha256=sha(HERE / "config.toml"))
        frame.to_csv(path, index=False)
        record.output(name, path, sha256=sha(path))
    return frame


def require_registered(test=False):
    registration = OUT / "registration/v1/registration.json"
    if not registration.exists():
        raise RuntimeError("User-approved design must be registered before calculations")
    if test and not (OUT / "registration/v1/test_opening.json").exists():
        raise RuntimeError("Training validation must be saved before opening test data")


def inventory():
    return pd.read_csv(OUT / "preflight/input_inventory.csv").set_index("short_id")


def runs(mask, segment=None):
    """Half-open continuous true runs, split at every supplied segment boundary."""
    mask = np.asarray(mask, bool)
    starts = mask & ~np.r_[False, mask[:-1]]
    stops = mask & ~np.r_[mask[1:], False]
    if segment is not None:
        changes = np.asarray(segment)[1:] != np.asarray(segment)[:-1]
        starts[1:] |= mask[1:] & changes
        stops[:-1] |= mask[:-1] & changes
    return zip(np.flatnonzero(starts), np.flatnonzero(stops) + 1, strict=True)
