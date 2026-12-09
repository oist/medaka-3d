# Annotator: `F` re-pairs all three views jointly, never deletes

**Date:** 2026-12-08
**Reported by:** the contact-scene labeller, on contact1 batch 1 (moments 6 and 7)
**Status:** fixed in the annotator bundle on the bucket and in the Drive copy; the
labeller has not used the new version yet.

## What was reported

1. After labelling all three fish in all three views by hand, pressing `F` deleted some
   of the instances. The labeller suspected the fish were too close to tell apart.
2. Swap ID swaps all three views, so one view whose IDs disagree with the other two
   cannot be corrected. Work stopped there.
3. `F`'s pairing sometimes looked wrong, with no way to correct it for the same reason.

## What was found

Reproduced offscreen with the real window on the returned file
(`contact1_batch01_edits_full.pkg.slp`, SHA-256 `ca3151f2…313314b`) and on the seed
`contact1_batch01_n150.pkg.slp`, pressing `F` with each view as the last edited one.

The old `F` (bundle of 2026-08-10) took the most recently edited view as an anchor,
kept only the fish present there, and paired every other view to it separately: the
cost of a pair was the reprojection error of the mouth-tail midpoint after predicting the
third view, solved by the Hungarian method.

- **Deletion, moments 6 and 7.** Both contain fish at the water surface. Their two-view
  triangulations land at z = 185-200 mm, above the 186 mm water line of the calibration
  manifest, and the refractive model returns `NaN` for a top-camera projection above the
  surface (checked: z = 186 projects, z = 187 does not). Such a pair got no cost, was
  given the sentinel 1e6, and the Hungarian solver still assigned it; the assignment was
  then skipped and the other view's instance was not carried over. Moment 6 (seed) lost
  2, 2 or 4 of its 9 instances depending on the anchor; moment 7 (labeller's version)
  lost 4, 2 or 2. The labeller's guess (fish too close) was not the cause; the
  surface was.
- **Anchor-dependent pairing, moment 8.** Three fish in contact, all pair costs finite:
  anchored on top the labeller's pairing is kept, on side1 two side2 instances swap, on
  side2 two side1 instances swap. Each view was matched to the anchor without the third
  view, which is what disambiguates close fish.
- Fish absent from the anchor view were dropped from every view.
- Swap ID exchanged whole fish; there was no per-view operation.

Also found, not a bug: the saved file holds plain instances per view, with no track, so
which fish an instance is in the other views is not saved. The IDs only link the views
inside a session (for `F` and the error rings). The training labels are unaffected by
the IDs; only positions and visibility are saved.

## What was changed

In `pyqt_multiview_annotator.py`:

- `F` matches the three views jointly (`match_fish_across_views`). A candidate fish is
  one instance (or none) from each view; its cost is the calibration's own hypothesis
  score, the mean squared distance from the triangulated point to each observed water
  ray (mm²), summed over mouth, pectoral and tail, plus 100 mm² per missing view. No
  projection is involved. Each view's instances are padded to the largest view (plus one
  spare place when that is at most 4, so a 2+2+2 moment with a different fish missing
  in each view can come out as three fish), and every pair of orderings is scored. Every
  instance ends up in exactly one fish, and the window refuses to apply a result that
  would change the number of instances in any view.
- The current pairing is kept unless the best one is cheaper by more than 10 mm², so a
  pairing fixed by hand survives a later `F`. New IDs follow the old ones by majority of
  views, so colours change only for instances that move.
- When every fish has all three views and the next pairing is within 30 mm², the status
  bar says **CHECK THE IDs** and points to the per-view swap. Not shown for partial
  moments, where a fish seen once can join several others about equally and the warning
  would fire on about half the raw seeds.
- Proposals for a missing view: a two-view point on the camera side of that camera's
  port (above the surface for the top camera) is moved 0.5 mm into the water before it
  is projected (`move_into_water`).
- Ctrl + right-click → **Swap ID in this view only** (or a new ID for that instance).
- `Ctrl+Z` undoes the last edit on the moment (F, swaps, deletes, adds, drags,
  hidden/visible), 50 steps per moment, for the session.
- The add-instance dialog no longer claims calibration "can't auto-match yet"; it says
  any choice is fine because `F` re-pairs afterwards.
- Removed: the anchor (`last_edited_view`) and the pairwise helpers that only the old
  `F` used.

Constants are in the file (`MATCH_*`). The two thresholds were set from the data below,
not tuned against an outcome.

## Checks

| Check | Result |
| --- | --- |
| Bundle tests (`run_tests.bat` scripts, pectoral seed) | data model 26, window 27, zoom 6, quick-save safety 11: all pass |
| `tests/test_f_rematch.py` (new; synthetic fish projected through the real calibration) | 35 pass: surface fish, a scrambled view repaired whichever view it is, close fish, a fish missing in one view, 2+2+2, surface proposals, ambiguous case kept and flagged, per-view swap via the real menu handler, Ctrl+Z |
| `gui_smoke.py`, contact1 batch 1 | 13 pass |
| Replay on the returned file's first nine moments, i.e. the eight finished ones (package moments 1-5, 7-9) and moment 10 as seeded (F, F again, Ctrl+Z, each view scrambled then F) | 54 pass |
| `f_sweep.py`, all moments of contact1 batch 1, contact2 batch 1 and the returned file | 449 moments, no instance lost, median 22 ms per `F` (max 62 ms over three runs) |

On the labeller's eight finished moments the labels fit at a median of 0.6 mm² per node
(72 node triplets, max 5.6). Two of the eight are flagged CHECK THE IDs, with gaps of 5
and 7 mm² to the next pairing; both are close or overlapping fish.

Not checked: the window was not opened on a screen, and nobody has labelled with the new
version. The menu was driven through its handler with the menu choice stubbed.

## Where things are

| What | Where |
| --- | --- |
| Changed bundle | `/bucket/StephensU/medaka/annotations/multiview_annotator_3node/` (`SHA256SUMS` regenerated, 27 files verified) |
| Files as they were before | `annotations/multiview_annotator_source/prefix-20261208-f-rematch/*.orig` |
| Labeller's copy | Drive `medaka_3D_work/SLEAP_labelling_contact/multiview_annotator_3node/` (same 27 checksums) |
| Labeller instructions | `ANNOTATOR_README.md` of contact1 and contact2, bucket and Drive (identical); template in `analyses/20261127_sleap_contact_frame_selection/package_files/` |
| Analysis record | [`analyses/20261127_sleap_contact_frame_selection/README.md`](../../analyses/20261127_sleap_contact_frame_selection/README.md), section "First return and the annotator fix" |

## Reproducing the distributed fix

The standalone bundle follows the layout in the [three-node skeleton record](2026-08-04-three-node-skeleton.md).
The GUI code, regression test, test runner, bundle README and checksums are in
the [source patch](../../tools/annotator/2026-12-08-f-rematch.patch).
The original GUI script has SHA-256 `eb17cbdd00467288f78d7fe1de9a61a1fddb4ef613901fe340a4ef7ff9199a37`.

Run these commands from a local copy of the original bundle, replacing `<checkout>`
with the path to the repository.

```powershell
$patch = (Resolve-Path '<checkout>/tools/annotator/2026-12-08-f-rematch.patch').Path
git -c core.autocrlf=false -c core.whitespace=cr-at-eol apply --check "$patch"
git -c core.autocrlf=false -c core.whitespace=cr-at-eol apply "$patch"
Get-FileHash -Algorithm SHA256 -LiteralPath pyqt_multiview_annotator.py
```

The patched GUI script has SHA-256 `5942a6924062b5408e2b8d4cd41bdbfd0e80deab7187a7f02b25fafbf8613b8e`.
Applying the patch to the archived originals reproduced all five changed files
byte for byte on 2026-12-09. The reconstructed GUI passed all 35 rematch checks.
