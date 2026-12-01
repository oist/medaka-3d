"""`c28` solves its lambdas in separate processes; an arm must not depend on that.

What is checked here is the hand-over, not the correspondence (see
`test_variable_cardinality.py` for that): an arm solved in a pool worker, from
inputs that were passed to the worker, is the arm solved in this process, array
for array. The fixture is small and synthetic. It says nothing about a real
recording; the control runs in
`docs/decisions/2026-12-01-c28-parallel-lambdas.md` do.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from conftest import project

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

c25 = pytest.importorskip("c25_variable_cardinality")
c28 = pytest.importorskip("c28_lambda_grid_transfer")

TRIO = np.array([[40.0, 60.0, 30.0], [120.0, 90.0, 100.0], [70.0, 150.0, 160.0]])
N_FRAMES = 60
NODES = ("pectoral", "mouth")
EXTRA_FRAMES = np.arange(20, 26)


def shared_inputs(rig, out_dir: Path) -> dict:
    """What `c28.main` hands every arm, built without a detector.

    Three fish drift through the tank. One view carries a fourth detection on a
    few frames, where no pair of rays meets, so the arm has frames of two
    cardinalities and a detection that must stay in no slot.
    """
    xyz = np.repeat(TRIO[None], N_FRAMES, axis=0)
    xyz = xyz + np.linspace(0, 6, N_FRAMES)[:, None, None]
    k_max = 4
    uv, label_at, row_at, k, starts, counts = {}, {}, {}, {}, {}, {}
    for index, view in enumerate(rig.views):
        camera = rig.camera(view)
        values = np.full((N_FRAMES, k_max, 2), np.nan)
        values[:, :3] = project(camera, xyz)
        labels = np.tile(np.array([0, 1, 2, c25.EMPTY]), (N_FRAMES, 1)).astype(np.int32)
        rows = np.tile(np.array([0, 1, 2, -1]), (N_FRAMES, 1)).astype(np.int8)
        count = np.full(N_FRAMES, 3, np.int8)
        if index == 1:
            values[EXTRA_FRAMES, 3] = project(camera, np.array([[300.0, -250.0, 400.0]]))[0]
            labels[EXTRA_FRAMES, 3] = 3
            rows[EXTRA_FRAMES, 3] = 3
            count[EXTRA_FRAMES] = 4
        uv[view] = {node: values.copy() for node in NODES}
        label_at[view], row_at[view], k[view] = labels, rows, count
        starts[view] = np.r_[0, np.cumsum(count.astype(np.int64))[:-1]]
        counts[view] = int(count.sum())
    out_dir.mkdir(parents=True, exist_ok=True)
    return {"experiment": "synthetic", "out_dir": out_dir,
            "rays": c25.compact_rays(rig, uv, NODES), "nodes": NODES,
            "label_at": label_at, "row_at": row_at, "k": k,
            "frames": np.arange(N_FRAMES), "mu": 4.0, "base": 6,
            "starts": starts, "counts": counts}


@pytest.fixture
def clean_share():
    yield
    c28.share({})


def test_an_arm_solved_in_a_worker_is_the_arm_solved_here(rig, tmp_path, clean_share):
    lambdas = [0.0, 0.767, 8.0]
    inputs = shared_inputs(rig, tmp_path / "here")
    c28.share(inputs)
    here = [c28.solve_arm(penalty) for penalty in lambdas]

    away = {**inputs, "out_dir": tmp_path / "workers"}
    away["out_dir"].mkdir()
    with ProcessPoolExecutor(max_workers=2, initializer=c28.share,
                             initargs=(away,)) as pool:
        there = list(pool.map(c28.solve_arm, lambdas))

    assert [arm["lambda_mm"] for arm in there] == lambdas, "map lost the grid order"
    for mine, theirs in zip(here, there, strict=True):
        skip = {"path", "seconds"}
        assert ({key: value for key, value in mine.items() if key not in skip}
                == {key: value for key, value in theirs.items() if key not in skip})
        assert Path(mine["path"]).name == Path(theirs["path"]).name
        with np.load(mine["path"]) as a, np.load(theirs["path"]) as b:
            assert sorted(a.files) == sorted(b.files)
            for key in a.files:
                assert a[key].dtype == b[key].dtype, key
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    # The fixture exercised what it claims to: resolved frames at every lambda,
    # and the fourth detection present in the layout.
    assert all(arm["resolved"] > 0.9 for arm in here)
    assert here[0]["states_per_frame_max"] > 6 ** 3


def test_worker_count_is_capped_by_arms_cpus_and_request(monkeypatch):
    assert c28.arm_workers(3, 7) == 3
    assert c28.arm_workers(10, 7) == 7
    assert 1 <= c28.arm_workers(None, 7) <= 7
    with pytest.raises(SystemExit):
        c28.arm_workers(0, 7)

    if hasattr(c28.os, "sched_getaffinity"):
        monkeypatch.setattr(c28.os, "sched_getaffinity", lambda _pid: {0, 1})
    else:
        monkeypatch.setattr(c28.os, "cpu_count", lambda: 2)
    assert c28.arm_workers(None, 7) == 2
    assert c28.arm_workers(None, 1) == 1
