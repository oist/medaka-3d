"""Press F on every moment of one or more packages; no instance may be lost.

Run with the annotator's own interpreter, from a local copy of the bundle::

    <bundle>\\.venv\\Scripts\\python.exe f_sweep.py <bundle> <package.pkg.slp> [<package> ...]

Reproduces the check behind the 2026-12-08 annotator fix
(docs/decisions/2026-12-08-annotator-f-rematch.md): for each moment as it is in the
package, F's pairing and its proposals must leave every view with at least the
instances it had. Prints, per package, how often F kept or changed the pairing, how
often it would warn (complete moments only, as the window does), and how long it took.
Nothing is written.
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

BUNDLE = Path(sys.argv[1])
PACKAGES = [Path(p) for p in sys.argv[2:]]
sys.path.insert(0, str(BUNDLE))

import numpy as np  # noqa: E402
import pyqt_multiview_annotator as A  # noqa: E402
import sleap_io as sio  # noqa: E402
from annotator_helpers import Calibration  # noqa: E402

cal = Calibration(str(BUNDLE / "calibration"), backend="auto")
print(f"annotator {A.__file__}; calibration {cal.backend_name}; sleap-io {sio.__version__}")
lost = 0
for package in PACKAGES:
    labels = sio.load_slp(str(package))
    A.set_node_names([n.name for n in labels.skeletons[0].nodes])
    groups = A.build_groups(labels)
    keys = A.filter_groups(groups, min_views=1)
    kept = repaired = warned = refused = 0
    times, proposed = [], []
    for key in keys:
        fish = A.build_frame_group(
            key, groups[key], medaka_data_dir=BUNDLE / "data" / "videos", cal=cal
        ).fish
        before = A.instances_per_view(fish)
        t0 = time.perf_counter()
        try:
            result = A.match_fish_across_views(cal, fish)
        except ValueError as exc:
            refused += 1
            print(f"  refused {key}: {exc}")
            continue
        if result is None:
            continue
        keep = result.current_cost <= result.best_cost + A.MATCH_KEEP_MARGIN_MM2
        new = fish if keep else A.rebuild_fish_from_rows(fish, result.rows)
        paired = A.instances_per_view(new)
        proposed.append(A.fill_from_other_views(cal, new))
        times.append(time.perf_counter() - t0)
        if paired != before:
            lost += 1
            print(f"  LOST {key}: {before} -> {paired}")
        kept += keep
        repaired += not keep
        complete = all(all(s is not None for s in row.values()) for row in result.rows)
        if (
            complete
            and result.runner_up_cost is not None
            and result.runner_up_cost - result.best_cost < A.MATCH_AMBIGUOUS_MM2
        ):
            warned += 1
    print(
        f"{package.name}: {len(keys)} moments; pairing kept {kept}, changed {repaired}, "
        f"CHECK THE IDs {warned}, refused {refused}; points proposed per F median "
        f"{int(np.median(proposed))}, max {max(proposed)}; time per F median "
        f"{np.median(times) * 1000:.0f} ms, max {max(times) * 1000:.0f} ms"
    )
print(f"moments that lost an instance: {lost}")
sys.exit(1 if lost else 0)
