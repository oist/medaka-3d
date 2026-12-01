# Moments to label for the next 3-node SLEAP model (contact scenes)

Status: **selection run and labelling packages built 2026-11-27; labelling not started.**
Nothing here measures a SLEAP model. The ranking test under "Method" is exploratory:
four reviewed trials (one trio of fish each), one reviewer.

## Question

Which 300 moments should be labelled next so that the bottom-up 3-node model improves
where the 3D tracking breaks, using every recording that has chain output rather than
the K_1 trio alone? A moment is one frame index of one recording, labelled in all
three views.

Owner: Machiroi (supervisor). Labeller: Jingyi Zou. PR: not opened.

Decisions by the supervisor on 2026-11-27: Jingyi labels; the evaluation should show
generalisation within the dataset in hand (all groups and trials) rather than on one
trio held out; first batch 300 moments, at most two per event.

## Inputs, fixed and read-only

Read from the data parent (the parent of `raw_data_dir`). The selection run records the
SHA-256 of every file it read in `select_moments.provenance.json`.

| Input | Location | Notes |
| --- | --- | --- |
| Review packages | `review_packages/<rec>/<package>/{detections.npz, review_data.npz, trajectory_flags.npz, review_manifest.json}` | per-view detections of the `s14` bottom-up 3-node model (`retrain_20260810_3node_reviewed`), the 3D export of the chain at lambda 0.767, and the chain's anomaly flags |
| ID-pass | `review_packages/<rec>/<package>/id_pass/{human_events.csv, id_pass_summary.json}` | reviewer marks; used only for recordings watched to at least 99% |
| Benchmark frames | `benchmarks/sleap_hitl_v2/phase1-hitl-v2-preserve-20260802T174200JST-60e13a7746d1/final/shared_benchmark_40_hitl_v2_evaluation_manifest.csv` | 40 frames of the K_1 days that must stay unlabelled |
| Existing labels | `annotations/sleap_pectoral_seed/pectoral-review-all-20260809T200125JST/pectoral_review_ledger.csv` | the 1,382 round-8 moments of K_1, a superset of the 543 moments the model was trained on |
| Video | `medaka_202512/<rec>/<view>/*.mp4` | frames decoded for the packages only |

26 recordings, 9 trials (`medaka3d.cohort`): every recording that had a review package
on 2026-11-27. `20260109_O_1_3_FCMC` has chain output but no review package and is not
included. Recordings of one trial are the same three fish on consecutive days.

| Recording | Trial | Detections | Package written | Data version | SHA-256 of the 3D export (first 12) | ID-pass watched % |
| --- | --- | --- | --- | --- | --- | --- |
| `20251220_E_1_1_FCMC` | E_1 | s14_reviewed | 2026-11-05 06:48:32 | v5 | `58abdb28c133` | 100.0 |
| `20251220_E_1_2_FCMC` | E_1 | s14_reviewed | 2026-11-05 16:01:37 | v5 | `77eff6c93d7d` | 100.0 |
| `20251220_E_1_3_FCMC` | E_1 | s14_reviewed | 2026-11-06 00:46:51 | v5 | `5cfd3e656797` | 100.0 |
| `20251223_G_1_1_FCMC` | G_1 | s14_reviewed | 2026-11-07 12:13:48 | v5 | `1fe5ea43420a` | 100.0 |
| `20251223_G_1_2_FCMC` | G_1 | s14_reviewed | 2026-11-08 00:39:33 | v5 | `6b9ec4836515` | 100.0 |
| `20251223_G_1_3_FCMC` | G_1 | s14_reviewed | 2026-11-08 09:21:09 | v5 | `3e56e7d4dd19` | 100.0 |
| `20251225_K_1_1_FCMC` | K_1 | s16_uncapped | 2026-11-01 11:32:01 | v5 | `4a3d9c492d8f` | 100.0 |
| `20251225_K_1_2_FCMC` | K_1 | s16_uncapped | 2026-11-01 11:32:20 | v5 | `9994541c45d8` | 100.0 |
| `20251225_K_1_3_FCMC` | K_1 | s16_uncapped | 2026-11-01 11:32:26 | v5 | `267406186823` | 100.0 |
| `20260106_E_2_1_FCMC` | E_2 | s14_reviewed | 2026-11-06 10:04:56 | v5 | `8b30e76f34e4` | - |
| `20260106_E_2_2_FCMC` | E_2 | s14_reviewed | 2026-11-06 19:00:26 | v5 | `c1a181a2af00` | - |
| `20260106_E_2_3_FCMC` | E_2 | s14_reviewed | 2026-11-07 03:40:07 | v5 | `424ae6f4f995` | - |
| `20260109_G_2_1_FCMC` | G_2 | s14_reviewed | 2026-11-08 19:02:24 | v5 | `bd307e7ff6df` | - |
| `20260109_G_2_2_FCMC` | G_2 | s14_reviewed | 2026-11-09 05:05:04 | v5 | `fa09925a0996` | - |
| `20260109_G_2_3_FCMC` | G_2 | s14_reviewed | 2026-11-09 13:38:39 | v5 | `e9fdb24ea60c` | - |
| `20260109_K_2_1_FCMC` | K_2 | s14_reviewed | 2026-11-01 11:37:07 | v5 | `447c74ca4e06` | 23.3 (not used) |
| `20260109_K_2_2_FCMC` | K_2 | s14_reviewed | 2026-11-01 11:37:50 | v5 | `9eaebcf138e6` | - |
| `20260109_K_2_3_FCMC` | K_2 | s14_reviewed | 2026-11-01 11:37:59 | v5 | `a07af12f53ac` | - |
| `20260109_O_1_1_FCMC` | O_1 | s14_reviewed | 2026-11-10 00:08:44 | v5 | `4929fa43cf58` | - |
| `20260109_O_1_2_FCMC` | O_1 | s14_reviewed | 2026-11-10 08:51:16 | v5 | `5f8a45c3edad` | - |
| `20260112_P_1_1_FCMC` | P_1 | s14_reviewed | 2026-11-01 11:22:06 | v5 | `bd0eeefff253` | 100.0 |
| `20260112_P_1_3_FCMC` | P_1 | s14_reviewed | 2026-11-01 11:22:06 | v5 | `cb319be5de08` | 100.0 |
| `20260113_P_1_2_FCMC` | P_1 | s14_reviewed | 2026-11-01 11:21:59 | v5 | `514e9d69d290` | 100.0 |
| `20260118_P_2_1_FCMC` | P_2 | s14_reviewed | 2026-11-01 11:26:44 | v5 | `a77fef863535` | - |
| `20260118_P_2_2_FCMC` | P_2 | s14_reviewed | 2026-11-01 11:27:04 | v5 | `f8a87db9d353` | - |
| `20260118_P_2_3_FCMC` | P_2 | s14_reviewed | 2026-11-01 11:26:52 | v5 | `c410d316c98a` | - |

The K_1 detections were inferred without an instance cap (`s16`), the others with
`--max_instances 6`; the model is the same. The chain outputs behind the packages were
not all written by the same repository revision (each chain run has its own provenance
record); the packages are used as they are and no comparison across revisions was made
here.

## Method

All settings are in [config.toml](config.toml).

**Scenes and signals** ([fs_common.py](fs_common.py)). Each recording after its first
300 s is cut into 0.5 s scenes (83 frames at 166 fps, checked against each package).
Thirty label-free signals are computed per frame: fewer or more than three detected
instances per view, a fish the chain could not assign in a view, an instance lacking a
node, a fish seen in fewer than three or two views, interpolated 3D, distance of the
closest pair, and the chain's eleven anomaly flags. A scene's features are the share of
its frames with each signal and its smallest pair distance.

**Does a ranking find what the reviewer marked?** ([validate_ranking.py](validate_ranking.py),
run `validation_20261127T091526Z`.) For each reviewed trial a logistic score was fitted
on the other three and used to rank the scenes of the held-out trial; the positive
class is a scene that overlaps an `unusable` (`danger`) or `pose_bad` range of the
ID-pass. Scenes taken per recording are at least 2 s apart. Share of taken scenes at a
reviewer mark / share of reviewer ranges reached (214 ranges, 12 recordings; 1.96% of
all scenes are at a mark):

| Ranking | 10 scenes | 25 scenes | 50 scenes | 100 scenes |
| --- | --- | --- | --- | --- |
| random | 3.3% / 3.7% | 4.0% / 8.4% | 3.3% / 11.2% | 2.8% / 16.4% |
| fewer than 3 detections in any view | 19.2% / 8.9% | 15.3% / 15.9% | 12.0% / 23.4% | 8.9% / 41.1% |
| fewer than 3 detections in two or more views | 31.7% / 13.1% | 23.3% / 27.6% | 17.8% / 45.3% | 12.2% / 58.4% |
| a fish in fewer than 2 views | 32.5% / 13.1% | 27.0% / 35.0% | 18.5% / 46.3% | 12.2% / 62.1% |
| chain jump + c30 refusal | 30.0% / 18.7% | 24.3% / 30.8% | 21.3% / 60.7% | 15.8% / 83.6% |
| closest pair, smallest first | 37.5% / 20.1% | 29.0% / 32.2% | 20.8% / 47.2% | 14.1% / 66.8% |
| fitted on the other trials | 44.2% / 24.8% | 30.0% / 41.6% | 24.0% / 61.2% | 15.8% / 78.0% |

By held-out trial at 25 scenes (at mark / ranges reached / ranges): fitted score E_1
32% / 39% / 57, G_1 3% / 100% / 2, K_1 57% / 45% / 94, P_1 28% / 38% / 61; closest pair
E_1 39% / 42%, G_1 1% / 50%, K_1 53% / 34%, P_1 23% / 20%. A missing detection by
itself is a poor selector; the fitted score is the one used.

**Selection** ([select_moments.py](select_moments.py)).

1. The score is fitted on all 12 reviewed recordings and applied to all 26.
2. A scene within 166 frames of a benchmark frame or of an existing K_1 label is
   dropped (the guard distance of the benchmark manifest).
3. Scenes with a score above 0 that are at most 2 s apart form an episode.
4. Each trial gets 15 moments; the other 165 are shared in proportion to the number of
   scenes the score expects a reviewer to mark (the score read as a probability at the
   reviewed base rate), with a cap of 54 per trial. A trial's share is split over its
   recordings in the same proportion, with at least 3 per recording.
5. In a recording, episode peaks are taken in descending score; a second moment of an
   episode of 3 s or longer and scenes outside episodes are used only if the quota is
   not reached. The frame within a scene is the one in which the chain saw the fewest
   fish-view pairs.
6. Five moments per trial (45) are set aside for evaluation before labelling, by whole
   episode, with a fixed seed (`planned_use = holdout_evaluation`).
7. Moments are dealt alternately into two batches of 150 in recording and frame order,
   so each batch covers every recording.

**Packages** ([build_packages.py](build_packages.py)). One `.pkg.slp` per batch in the
layout of `tools/s05_build_round2_seed.py`: frames embedded, one video per
(experiment, view) backed by the original mp4, skeleton `medaka_3node_v1`, and the
model's detections of that frame as editable seed instances. Each package is passed
through `verify_annotator_save`, and [gui_smoke.py](gui_smoke.py) opens it in the real
annotator window offscreen, visits every moment and reloads a quick and a full save.

## Findings

What the selection contains (run `selection_20261127T092714Z`); none of this is a
measurement of the model beyond the frames chosen.

| Trial | Moments (per day) | Holdout | Scenes the score expects marked |
| --- | --- | --- | --- |
| E_1 | 41 (20, 10, 11) | 5 | 345 |
| E_2 | 42 (19, 13, 10) | 5 | 354 |
| G_1 | 20 (7, 7, 6) | 5 | 66 |
| G_2 | 19 (5, 6, 8) | 5 | 58 |
| K_1 | 28 (11, 4, 13) | 5 | 167 after the guard |
| K_2 | 44 (26, 11, 7) | 5 | 379 |
| O_1 | 29 (15, 14) | 5 | 192 |
| P_1 | 30 (13, 8, 9) | 5 | 193 |
| P_2 | 47 (10, 18, 19) | 5 | 425 |

- 300 moments from 300 different episodes: every moment is an episode peak, and no
  second moment or scene outside an episode was needed. Scores range from 1.4 to 24.3
  (median 5.6).
- The closest pair is under 8 mm in 187 moments and under 15 mm in 257.
- The selected frame has fewer than three detections in the top view in 138 moments, in
  side 1 in 208 and in side 2 in 212; more than three in 8, 3 and 3. Ten moments have
  exactly three detections in all three views.
- In 103 moments the chain placed no fish in any view at that frame.
- Of the 119 moments in reviewed recordings, 43 lie at a reviewer mark (E_1 16 of 41,
  G_1 2 of 20, K_1 16 of 28, P_1 9 of 30). The score was fitted on these recordings.
- The packages carry 2,021 seed instances on 900 view-frames, against 2,700 if every
  view showed three fish; four view-frames have no seed at all.
- Nine of the 24 contact sheets were looked at (E_1, E_2, G_1, G_2, K_1, K_2, O_1, P_1,
  P_2, one each). All nine show a detection error in at least one view: a fish without
  an instance, an instance joined across two fish, several instances on one fish, or a
  fish in a corner or at the surface next to its reflection. This is a look at nine
  frames, not a rate.

## Runs

| Step | Run | Where |
| --- | --- | --- |
| Ranking test | `validation_20261127T091526Z` | `work/analyses/sleap_contact_frame_selection/` |
| Selection | `selection_20261127T092714Z` | same; `candidates.csv` SHA-256 `250a4a03b8e52d3fe54046ec29ecbbe0bb12105725ccd4e861825b0969766f86`, 130 input files hashed in the provenance record |
| Packages | `contact1-20261127T092714Z` | `annotations/sleap_contact_seed/` |

All three ran at repository revision `ad610fd` with this folder uncommitted.

| Package | Size | SHA-256 |
| --- | --- | --- |
| `final/contact1_batch01_n150.pkg.slp` | 695.8 MB | `04dbf5a237340d51e9e65f9a5174ceca03a08dc92cfe7ae89a1324e0dec5592e` |
| `final/contact1_batch02_n150.pkg.slp` | 675.5 MB | `c19ecd29dee3e8314f2f19d4871880bf0cf17f1c775795e1e44c19fdf92fb680` |

Checks on the packages:

- `verify_annotator_save` (the annotator's save path): both packages reload with 450
  frames and 78 videos, none collapsed.
- `gui_smoke.py` with the annotator bundle's own environment (sleap-io 0.7.0), window
  offscreen: both packages open, all 150 moments of each are visited with an image in
  every pane, the cross-view matching finds 2 to 5 fish per moment (median 3), and the
  quick and the full save reload with every labelled view and every instance. A view
  without a seed (two per package) is left out of a save until a fish is added there;
  the test adds one, and it comes back with its image. Adding a fish where two or more
  are unplaced opens a dialog asking for its ID; the test answers it in place of a
  person. No one has labelled a moment in the window yet.
- `ANNOTATOR_README.md` in the package folder was amended after the build with the two
  points above (the dialog and the views without a seed).
- `run_contact_batch.bat` was run in `check` mode from a folder with a space in its
  name: it resolves the package and the annotator, and reports a missing batch, a
  missing annotator and a missing argument. It was not used to open the window.

## What was tried and changed

- The first exploratory pass (scratch scripts, 2026-11-27) used each ID-pass's own
  analysis start instead of 300 s and gave 34% / 40% at 25 scenes and 75% of ranges at
  100 for the fitted score. The numbers above are the rerun with the 300 s rule.
- A draft list of the 12 best scenes per recording, 2 s apart, put 8 of the 12 scenes of
  `20251220_E_1_1_FCMC` into one 20 s event. Episodes were introduced for that reason.
- The first allocation shared the 165 moments by the number of episodes per trial. With
  the threshold at 0 that count barely separates trials (256 to 499) and gave the two G
  trials 57 moments, although G has 2 to 5 s of close contact per trial and 4 reviewer
  ranges. The share was changed to the expected number of marked scenes before any
  package was built (G_1 20, G_2 19).
- Not tried: stratifying picks over the score range instead of taking the highest
  peaks; a second reviewer; signals from a second model.

## Limitations

- The score is fitted on four trials reviewed by one person. The marks record whether
  identity could be assigned, and `pose_bad` was only marked at first, so a scene
  without a mark is not shown to be free of pose errors.
- For the 12 reviewed recordings the score is fitted on the same scenes it then ranks.
- Whether a selected frame shows a detection error was checked by eye on a sample of
  contact sheets only (see "Runs").
- `20251225_K_1_2_FCMC` keeps 638 of 3,600 scenes after the guard, because its existing
  labels are spread over the whole recording.
- `20260118_P_2_2_FCMC` has static false positives at the tank border in about 30% of
  frames; they raise its score and its share.
- The seeds are model output on the scenes where the model fails. A seed that the
  labeller does not correct becomes a wrong label; the instructions say so, and the seed
  ledger allows untouched instances to be counted when the labels return.
- Holdout moments come from the same recordings as training moments (other events of
  the same fish). They measure generalisation within these recordings, not to new fish.
- Frame times are nominal (`frame / 166`); no timestamp file was read.

## Evaluation plan (proposed, not executed)

1. Label-free, every trial: on fixed frames, the share of frames with a fish seen in
   fewer than two views and with fewer than three detections in two or more views,
   compared at equal distance of the closest pair, before and after retraining. Trials
   that contributed no labels (O_2, I, H, L, M, N, D, F, C, B once inferred) are read
   separately from those that did.
2. Reviewer marks: the ranges of days not used for selection, and the unusable share of
   new ID-passes.
3. Labelled: the 45 holdout moments (never trained on, not used to choose a model), and
   HITL-v2 as a check against regression on K_1.

## Next step

Send the packages to the labeller (supervisor's decision; not done here), retrain on
the returned labels together with the existing 543 moments, re-run inference on the
candidate scenes only, and select the next batch from the scenes that remain broken.

## Commands

```powershell
.venv\Scripts\python.exe analyses\20261127_sleap_contact_frame_selection\validate_ranking.py
.venv\Scripts\python.exe analyses\20261127_sleap_contact_frame_selection\select_moments.py
.venv\Scripts\python.exe analyses\20261127_sleap_contact_frame_selection\build_packages.py --selection <run id>
<annotator bundle>\.venv\Scripts\python.exe analyses\20261127_sleap_contact_frame_selection\gui_smoke.py <annotator bundle> <package> <scratch dir>
```
