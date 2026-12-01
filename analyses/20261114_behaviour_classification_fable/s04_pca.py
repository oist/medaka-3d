"""Q2: principal components of the two-fish configuration and the role of filled points.

The 14-dimensional co-rotating representation follows the paper (SI Fig. S4 and
the authors' ``_convert_single_frame_tracks_into_14D_rep``): origin at the
midpoint of the two pectoral points, X' along the horizontal direction from
fish w to fish l, Z' = Z lab; coordinates are the X', Z' of w's pectoral point
and the X', Y', Z' of both heads and both tails. For a female-male pair w is
the male; a male-male pair enters with both role orders.

Two rigid directions in that space are used to read the components:
``u_h`` (the two fish moving apart horizontally) and ``u_v`` (moving apart
vertically). For each PCA we report the variance along both, and the squared
projection of the leading components onto them.

Pose versions compared:

* ``sg``       - this analysis' smoothed poses (triangulated, gaps <= 8 frames filled);
* ``raw``      - this analysis' triangulated poses, nothing filled;
* ``rd_tri``   - ``nodes3d`` of the review package (its cleaned triangulation,
                 before the body-model fill);
* ``rd_fill``  - ``nodes3d_filled`` of the review package (after the fill:
                 one-view fits at the median node distance, interpolated offsets).

``frame_set = own`` uses every frame a version has; ``common`` uses the frames
that all four versions have, which separates the coordinates from the frame
selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import bc_common as bc
import bc_states as bs
import numpy as np
import pandas as pd

from medaka3d.provenance import provenance

U_H = np.array([-1, 0, -1, 0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0], float) / np.sqrt(5)
U_V = np.array([0, -1, 0, 0, -1, 0, 0, -1, 0, 0, 1, 0, 0, 1], float) / np.sqrt(5)
SUBSETS = {"all": np.inf, "D<100mm": 100.0, "D<60mm": 60.0, "D<40mm": 40.0, "D<20mm": 20.0}
VERSIONS = ["sg", "raw", "rd_tri", "rd_fill"]


def rep14(pw: np.ndarray, pl: np.ndarray) -> np.ndarray:
    pw, pl = pw.astype(np.float64), pl.astype(np.float64)
    origin = 0.5 * (pw[:, 1] + pl[:, 1])
    d = (pl[:, 1] - pw[:, 1])[:, :2]
    x_hat = d / np.linalg.norm(d, axis=1, keepdims=True)
    y_hat = np.stack([-x_hat[:, 1], x_hat[:, 0]], axis=1)

    def local(p):
        q = p - origin
        return np.stack(
            [(q[:, :2] * x_hat).sum(1), (q[:, :2] * y_hat).sum(1), q[:, 2]], axis=1
        )

    w_pec = local(pw[:, 1])
    return np.column_stack(
        [w_pec[:, 0], w_pec[:, 2], local(pw[:, 0]), local(pw[:, 2]), local(pl[:, 0]),
         local(pl[:, 2])]
    )


def bend(p: np.ndarray):
    """Yaw bend angle (rad) and lateral tail offset (mm) of one fish, (n, 3 nodes, 3)."""
    a = (p[:, 0] - p[:, 1]).astype(np.float64)
    b = (p[:, 1] - p[:, 2]).astype(np.float64)
    phi = bs.wrap(np.arctan2(a[:, 1], a[:, 0]) - np.arctan2(b[:, 1], b[:, 0]))
    lateral = np.hypot(b[:, 0], b[:, 1]) * np.sin(phi)
    pitch = np.arctan2(a[:, 2], np.hypot(a[:, 0], a[:, 1])) - np.arctan2(
        b[:, 2], np.hypot(b[:, 0], b[:, 1])
    )
    vertical = np.linalg.norm(b, axis=1) * np.sin(pitch)
    return phi, lateral, vertical


def named_from_slots(arr: np.ndarray, slot_of_fish: np.ndarray) -> np.ndarray:
    """Re-index a per-slot array (n, 3, ...) to named fish; NaN where the name is unknown."""
    known = slot_of_fish >= 0
    rows = np.arange(len(arr))[:, None]
    out = arr[rows, np.where(known, slot_of_fish, 0)].astype(np.float32)
    out[~known] = np.nan
    return out


def versions_of(cfg, stage, r: bs.Recording, rec) -> dict[str, np.ndarray]:
    out = {"sg": r.pose("sg"), "raw": r.pose("raw")}
    path = stage.record(rec, f"{r.name}:review_data")
    with np.load(path, allow_pickle=False) as z:
        tri, fill, src = z["nodes3d"], z["nodes3d_filled"], z["node_source"]
    sof = r["slot_of_fish"]
    out["rd_tri"] = named_from_slots(tri, sof)
    out["rd_fill"] = named_from_slots(fill, sof)
    out["_source"] = named_from_slots(src.astype(np.float32), sof)
    return out


def pca_rows(x: np.ndarray, meta: dict) -> dict:
    c = np.cov(x, rowvar=False)
    vals, vecs = np.linalg.eigh(c)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    total = vals.sum()
    row = dict(meta)
    row["n_frames"] = len(x)
    row["total_variance_mm2"] = float(total)
    for k in range(14):
        row[f"pc{k + 1}_var_frac"] = float(vals[k] / total)
    for k in range(4):
        row[f"pc{k + 1}_on_horizontal"] = float((vecs[:, k] @ U_H) ** 2)
        row[f"pc{k + 1}_on_vertical"] = float((vecs[:, k] @ U_V) ** 2)
    row["var_along_horizontal_frac"] = float(U_H @ c @ U_H / total)
    row["var_along_vertical_frac"] = float(U_V @ c @ U_V / total)
    row["n_pcs_for_95pct"] = int(np.searchsorted(np.cumsum(vals) / total, 0.95) + 1)
    row["last6_var_frac"] = float(vals[8:].sum() / total)
    # Pectoral separation: columns 0 and 1 are -dxy/2 and -dz/2 of the pair.
    row["mean_dxy_mm"] = float(-2.0 * x[:, 0].mean())
    row["mean_dz_mm"] = float(-2.0 * x[:, 1].mean())
    row["var_dxy_mm2"] = float(4.0 * x[:, 0].var())
    row["var_dz_mm2"] = float(4.0 * x[:, 1].var())
    # Second moments per axis: E[dz^2] against E[dx^2 + dy^2] / 2.
    row["second_moment_dz_mm2"] = float(4.0 * (x[:, 1] ** 2).mean())
    row["second_moment_per_horizontal_axis_mm2"] = float(2.0 * (x[:, 0] ** 2).mean())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", default="pca")
    args = parser.parse_args()
    cfg = bc.load_config()
    stage = bc.Stage(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, bend_rows, dz_rows = [], [], []
    pooled: dict[tuple, list[np.ndarray]] = {}
    with provenance("bc_pca", args.out, name=f"bc_pca__{args.tag}") as rec:
        rec.params_from(args)
        rec.input("script", Path(__file__), sha256=bc.sha256(Path(__file__)))
        for name in args.recordings:
            print(name, flush=True)
            r = bs.Recording(cfg, name)
            ver = versions_of(cfg, stage, r, rec)
            src = ver.pop("_source")
            post = r.post
            fish_ok = {v: np.isfinite(ver[v]).all((2, 3)) & post[:, None] for v in VERSIONS}
            common_fish = np.logical_and.reduce([fish_ok[v] for v in VERSIONS])
            # Posture per fish and version.
            for v in VERSIONS:
                for k, lab in enumerate(r.labels):
                    phi, lat, vert = bend(ver[v][:, k])
                    filled_any = (src[:, k] != 0).any(axis=1) if v == "rd_fill" else None
                    for fs, ok in (("own", fish_ok[v][:, k]), ("common", common_fish[:, k])):
                        bend_rows.append(
                            {
                                "recording": name, "version": v, "frame_set": fs, "fish": lab,
                                "n_frames": int(ok.sum()),
                                "bend_sd_deg": float(np.degrees(np.std(phi[ok]))),
                                "lateral_tail_var_mm2": float(np.var(lat[ok])),
                                "vertical_tail_var_mm2": float(np.var(vert[ok])),
                            }
                        )
                    if filled_any is not None:
                        ok = fish_ok[v][:, k]
                        parts = (("filled", ok & filled_any), ("measured", ok & ~filled_any))
                        for label, sel in parts:
                            bend_rows.append(
                                {
                                    "recording": name, "version": "rd_fill", "fish": lab,
                                    "frame_set": f"own:{label}", "n_frames": int(sel.sum()),
                                    "bend_sd_deg": float(np.degrees(np.std(phi[sel])))
                                    if sel.any() else np.nan,
                                    "lateral_tail_var_mm2": float(np.var(lat[sel]))
                                    if sel.any() else np.nan,
                                    "vertical_tail_var_mm2": float(np.var(vert[sel]))
                                    if sel.any() else np.nan,
                                }
                            )
            for pt in ("FM", "MM"):
                for v in VERSIONS:
                    for fs in ("own", "common"):
                        reps, dist, filled = [], [], []
                        for i, j in bs.ordered_pairs(pt):
                            ok = (fish_ok[v] if fs == "own" else common_fish)[:, [i, j]].all(1)
                            x = rep14(ver[v][ok, i], ver[v][ok, j])
                            reps.append(x)
                            dist.append(np.linalg.norm(ver[v][ok, j, 1] - ver[v][ok, i, 1], axis=1))
                            filled.append((src[ok][:, [i, j]] != 0).any(axis=(1, 2)))
                        x, dist, filled = map(np.concatenate, (reps, dist, filled))
                        for sub, lim in SUBSETS.items():
                            sel = dist < lim
                            if sel.sum() < 500:
                                continue
                            meta = {"recording": name, "pair_type": pt, "version": v,
                                    "frame_set": fs, "subset": sub}
                            row = pca_rows(x[sel], meta)
                            row["filled_pair_frame_frac"] = float(filled[sel].mean())
                            rows.append(row)
                            pooled.setdefault((pt, v, fs, sub), []).append(x[sel])
                # Slow and fast parts of the height difference (sg, all frames).
                pose = ver["sg"]
                for i, j in bs.ordered_pairs(pt)[: 2 if pt == "FM" else 1]:
                    dz = (pose[:, j, 1, 2] - pose[:, i, 1, 2]).astype(np.float64)
                    dxy = np.hypot(*(pose[:, j, 1, :2] - pose[:, i, 1, :2]).T.astype(np.float64))
                    ok = np.isfinite(dz) & post
                    w = round(60.0 / r.dt)
                    csum = np.concatenate([[0.0], np.cumsum(np.where(ok, dz, 0.0))])
                    cnt = np.concatenate([[0.0], np.cumsum(ok.astype(float))])
                    lo = np.clip(np.arange(r.n) - w // 2, 0, r.n)
                    hi = np.clip(np.arange(r.n) + w // 2, 0, r.n)
                    slow = (csum[hi] - csum[lo]) / np.maximum(cnt[hi] - cnt[lo], 1)
                    dz_rows.append(
                        {
                            "recording": name, "pair_type": pt,
                            "pair": f"{r.labels[i]}-{r.labels[j]}",
                            "mean_dz_mm": float(dz[ok].mean()),
                            "var_dz_mm2": float(dz[ok].var()),
                            "var_dz_slow60s_mm2": float(slow[ok].var()),
                            "var_dz_fast_mm2": float((dz - slow)[ok].var()),
                            "var_dxy_mm2": float(dxy[ok].var()),
                            "mean_dxy_mm": float(dxy[ok].mean()),
                        }
                    )
        for (pt, v, fs, sub), parts in pooled.items():
            meta = {"recording": "pooled", "pair_type": pt, "version": v, "frame_set": fs,
                    "subset": sub}
            rows.append(pca_rows(np.concatenate(parts), meta))
        for stem, data in (("pca", rows), ("bend", bend_rows), ("dz_components", dz_rows)):
            path = args.out / f"{args.tag}__{stem}.csv"
            pd.DataFrame(data).to_csv(path, index=False)
            rec.output(stem, path)


if __name__ == "__main__":
    main()
