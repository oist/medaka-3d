"""Open a labelling package in the real annotator window, offscreen, and save it.

Run with the annotator's own interpreter (its pinned sleap-io differs from this
repository's), from a local copy of the annotator bundle::

    <bundle>\\.venv\\Scripts\\python.exe gui_smoke.py <bundle> <package.pkg.slp> <scratch dir>

Checks what a labeller's session depends on: the package loads, every moment has three
panes with an image, every moment can be visited (including views with more than three
seeds), a fish can be added in a view that arrived without a seed, and both the quick
save and the full save reload with every labelled view and every instance. Nothing is
written next to the package.
"""

import contextlib
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

BUNDLE, PACKAGE, SCRATCH = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(BUNDLE))

import numpy as np  # noqa: E402
import pyqt_multiview_annotator as A  # noqa: E402
import sleap_io as sio  # noqa: E402
from annotator_helpers import Calibration  # noqa: E402

failures = []


def check(name, condition, detail=""):
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{('  - ' + detail) if detail else ''}")
    if not condition:
        failures.append(name)


print(f"sleap-io {sio.__version__}; package {PACKAGE.name}")
labels = sio.load_slp(str(PACKAGE))
A.set_node_names([n.name for n in labels.skeletons[0].nodes])
check(
    "skeleton is mouth, pectoral, tail",
    list(A.NODE_NAMES) == ["mouth", "pectoral", "tail"],
    str(A.NODE_NAMES),
)
cal = Calibration(str(BUNDLE / "calibration"), backend="auto")
groups = A.build_groups(labels)
keys = A.filter_groups(groups, min_views=1)
check(
    "every labelled frame belongs to a moment",
    sum(len(g) for g in groups.values()) == len(labels.labeled_frames),
)
check(
    "every moment has three views", all(len(groups[k]) == 3 for k in keys), f"{len(keys)} moments"
)

QtCore, QtGui, QtWidgets = A._qt()
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
SCRATCH.mkdir(parents=True, exist_ok=True)
out = SCRATCH / f"{PACKAGE.stem.removesuffix('.pkg')}_smoke.pkg.slp"
for stale in (out, A.full_save_path(out)):
    stale.unlink(missing_ok=True)
win = A.MultiviewWindow(
    labels=labels,
    cal=cal,
    group_keys=keys,
    groups_src=groups,
    medaka_data_dir=BUNDLE / "data" / "videos",
    out_path=out,
)
win.window.show()
app.processEvents()
check("window built", win.cur_group is not None)

visited, blank, fish_counts = 0, 0, []
for _ in range(len(keys)):
    grp = win.cur_group
    visited += 1
    fish_counts.append(len(grp.fish))
    for view in A.VIEWS:
        image = grp.images.get(view)
        if image is None or np.asarray(image).size == 0 or float(np.asarray(image).std()) == 0.0:
            blank += 1
    win.next_frame()
    app.processEvents()
check("visited every moment", visited == len(keys), f"{visited} of {len(keys)}")
check("no blank pane", blank == 0, f"{blank} blank")
print(
    f"  fish per moment after cross-view matching: min {min(fish_counts)}, "
    f"median {int(np.median(fish_counts))}, max {max(fish_counts)}"
)

# A view the model found nothing in arrives without an instance. The annotator leaves such a
# view out of a save until the labeller adds a fish there, so add one and expect it back.
with_seed = sum(1 for f in labels.labeled_frames if len(f.instances))
empty = [
    (
        A.experiment_from_video(A._video_source_path(f.video)),
        int(f.frame_idx),
        A.classify_view(A._video_source_path(f.video)),
    )
    for f in labels.labeled_frames
    if not len(f.instances)
]
print(f"  view-frames without a seed: {len(empty)} {empty}")
added_key = None
if empty:
    experiment, frame_idx, view = empty[0]
    win.cur_idx = keys.index((experiment, frame_idx))
    win._render_current()
    app.processEvents()
    # With two or more fish still unplaced in the view the annotator asks which one the
    # new instance is, in a modal dialog. Answer as a labeller picking the first offered.
    win._ask_user_for_id = lambda candidates, _view: candidates[0][0]
    win.toggle_add_mode(True)
    win.on_pane_click(view, 400.0, 500.0)
    win.on_pane_click(view, 460.0, 520.0)
    win.cancel_add()
    app.processEvents()
    added_key = (experiment, frame_idx, view)
expected = with_seed + (1 if added_key else 0)


def frame_keys(saved):
    return {
        (
            A.experiment_from_video(A._video_source_path(f.video)),
            int(f.frame_idx),
            A.classify_view(A._video_source_path(f.video)),
        ): f
        for f in saved.labeled_frames
    }


win._do_save(out_path=out, embed=False)
quick = sio.load_slp(str(out))
check(
    "quick save reloads with every labelled view",
    len(quick.labeled_frames) == expected,
    f"{len(quick.labeled_frames)} of {expected}",
)
full_path = A.full_save_path(out)
win._do_save(out_path=full_path, embed="all")
full = sio.load_slp(str(full_path))
saved = frame_keys(full)
check(
    "full save reloads with every labelled view",
    len(full.labeled_frames) == expected,
    f"{len(full.labeled_frames)} of {expected}",
)
check("full save has no duplicate view", len(saved) == len(full.labeled_frames))
if added_key:
    got = saved.get(added_key)
    check("instance added in an empty view is saved", got is not None and len(got.instances) == 1)
    check(
        "and its image is embedded",
        got is not None and np.shape(got.video[int(got.frame_idx)])[:2] == (1200, 1200),
    )
first = full.labeled_frames[0]
check(
    "full save carries its images", np.shape(first.video[int(first.frame_idx)])[:2] == (1200, 1200)
)
seed_instances = sum(len(f.instances) for f in labels.labeled_frames)
saved_instances = sum(len(f.instances) for f in full.labeled_frames)
check(
    "no seed instance lost by a save",
    saved_instances == seed_instances + (1 if added_key else 0),
    f"{seed_instances} in the seed, {saved_instances} saved",
)
for video in list(quick.videos) + list(full.videos):
    with contextlib.suppress(Exception):
        video.close()
for path in (out, full_path):
    path.unlink(missing_ok=True)

print()
print("OK" if not failures else "FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
