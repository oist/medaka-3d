# `c28` solves its lambdas in parallel processes

Date: 2026-12-01. Status: implemented on branch `extraction/c28-parallel-lambdas`,
not merged. The check below was written before the control ran; all five
conditions held (see Result).

## Change

`tools/c28_lambda_grid_transfer.py` solved the seven lambdas of its inherited
grid one after another in one process. It now hands each lambda to its own
process (`concurrent.futures.ProcessPoolExecutor`), as many at a time as there
are lambdas and CPUs granted to the process. The parent builds the rays and the
label layout once, as before, gives them to each worker when it starts, and
writes the provenance record and `c28_summary.json` in grid order from what the
workers return. Each worker writes its own arm file.

New argument `--workers N`: a cap on how many lambdas are solved at once. It is
a memory control, not a method choice; the default uses every lambda the CPUs
allow. The provenance record gains `workers` (the argument), `arm_workers` (the
number used), `wall_seconds` and `core_seconds`. `c28_summary.json` keeps its
keys.

Nothing else in the chain changes: `c25.solve` and everything downstream of it
are called with the same arguments.

## Why this is not a different computation

No arm reads another arm's result. Each lambda is one Viterbi over the same
rays and the same 2D labels, so the unit given to a process is a whole
computation. This is the opposite of `c24`'s chunking (measured 2026-08-26,
[stage A vs correspondence](2026-08-26-stage-a-vs-correspondence.md)), which
split one computation along time and changed half the labelling.

That argument is a reason to expect identical output, not evidence of it. The
evidence is the check below.

## What prompted it

In the 2026-12-01 cluster run of 41 recordings (deigo, Xeon nodes) `c28` took
2.5 to 4 h of the 4 to 6 h per recording. A first measurement the same day ran
`c28` of `20260109_O_1_3_FCMC` as seven separate invocations, one lambda each
(`--lambdas <one>`), on the same nodes: all seven arm files identical to the lab
PC's, 28 to 33 min each against 190.8 min for the seven in one process. Seven
separate invocations leave a summary and a provenance record for one lambda
only, so that form cannot feed `c33`; the pool inside the tool writes one record.

## Check (registered before the control ran)

Controls: the full batch step (detection cache, `c27 -> c28 -> c33 -> c30 ->
c34`, export at lambda 0.767, review data, trajectory QC) on
`20260109_O_1_3_FCMC` and `20260109_O_1_2_FCMC`, plus a second run of O_1_3, on
deigo's Xeon nodes at this branch's commit, 7 CPUs per recording. With the
unchanged chain (`ad610fd`) that configuration reproduced the lab PC's output in
every data file present on both sides: 57 of 57 for O_1_3, 64 of 64 for O_1_2.

The change passes only if all of these hold:

1. Every data file present on both sides is identical to the lab PC's: 57 of 57
   for O_1_3 and 64 of 64 for O_1_2. One differing array is a failure.
2. The second run of O_1_3 is identical to the first in every data file.
3. The cluster run's gate passes for all three comparisons (lambda 0.767, after
   the first 300 s: one renaming of the identities in every unambiguous frame,
   the same placement, no fish farther than 0.01 mm from its counterpart).
   Condition 1 implies it; it is run because it is the gate production uses.
4. In `c28_summary.json` every leaf equals the lab PC's except the per-arm
   `seconds` and the paths.
5. On Windows (host AMD3995x), `c28` run through the pipeline's wrapper
   (`medaka3d_chain run c28`, which runs the tool with `runpy`) on a frame range
   of O_1_3 gives the same arm files at this commit as at `ad610fd`. Windows
   starts worker processes by spawning, so this is the path the lab PC would
   take. A frame range, because the whole recording takes hours there; it checks
   that the pool works in that setting, not the full-length result.

If any of these fails the change is not merged and the failure is recorded here.

Reported, not judged: wall time of `c28` and of the recording, peak memory.

## Limits

- Two recordings of one trio (`n_groups = 1`), on one CPU type. The claim is
  that files are identical, which either holds or does not on each; it is not a
  statement about tracking accuracy.
- The chain's intermediate files depend on the CPU family: on AMD CPUs (deigo's
  EPYC nodes, host AMD3995x) the unchanged chain already differs from the lab PC
  in intermediate arms while the exported files agree. This change does not
  touch that, and the check is made where the unchanged chain is known to
  reproduce the lab PC.
- Memory grows with the number of arms solved at once. One arm in a process of
  its own peaked at 3.4 to 6.8 GB on O_1_3; the recordings of the cluster run
  that used most memory in one process (15 GB) are not among the controls.

## Result

Run 2026-12-01 on deigo's Xeon nodes (`-C xeon`, 7 CPUs, 96G per recording) at
commit `a5e10ac`: chain job 54376394 (O_1_3, O_1_2), repeat 54376395 (O_1_3),
gate 54376396, comparisons 54376397 and 54376398. **All five conditions hold.**

| # | Condition | Result |
|---|---|---|
| 1 | Data files identical to the lab PC | O_1_3: 57 of 57 identical, 0 differ. O_1_2: 64 of 64 identical, 0 differ. The 9 O_1_3 files on one side only (review-package and trajectory-QC files: the bucket holds no review package for O_1_3) are the same 9 as in the unchanged chain's control. |
| 2 | Repeat of O_1_3 identical to the first run | 64 of 64 identical, 0 on one side only. |
| 3 | Production gate | PASS for all three comparisons: renaming (1, 2, 3), 0 relative identity switches, 0 fish-frames placed on one side only, largest distance 0 mm. |
| 4 | `c28_summary.json` leaves | For each of the three runs, 203 of 203 compared values equal the lab PC's; arm order `0, 0.1, 0.25, 0.5, 0.767, 2, 8` the same. Left out: each arm's `seconds` and `path` and the top-level `stage_a_labels` (a folder path), 15 values. The unchanged chain's three runs give the same count. |
| 5 | Windows, frame range, through `medaka3d_chain run c28` | O_1_3 frames 60000-64000 on host AMD3995x: 7 of 7 arm files and every summary leaf except `seconds` and `path` identical to `ad610fd`. The same check on deigo Xeon also gives 7 of 7. |

In conditions 1 and 2 the only differing leaves are paths inside context files
(`trajectory_qc_summary.json`: 0 numbers differ, 2 path leaves).

Reports (also copied to the bucket,
`runs/batch_pipeline/saion_m3dfull/reports_c28_parallel/`):
`chain_m3dfull_par/reports/{gate.txt, <exp>.compare.txt, c28_summary.compare.txt}`,
`chain_m3dfull_par_repeat/reports/<exp>.repeat_vs_first.txt` on deigo under
`/flash/StephensU/makoto-hiroi/`; the Windows log
`chain_control\logs\c28_frames_check\windows.txt` on host AMD3995x.

### Time and memory (reported, not judged)

| Run | Node | `c28` (chain log) | Slowest arm | Recording | Slurm TotalCPU | MaxRSS |
|---|---|---|---|---|---|---|
| O_1_3, first | deigo020206 | 121.3 min | 7,222 s (lambda 8) | 3:38:42 | 6:50:56 | 12,321,125 KiB (11.8 GiB) |
| O_1_2 | deigo020207 | 31.0 min | 1,805 s (lambda 8) | 1:55:54 | 6:30:51 | 18,620,064 KiB (17.8 GiB) |
| O_1_3, repeat | deigo020207 | 35.0 min | 2,045 s (lambda 8) | 2:01:26 | 6:51:46 | 14,675,208 KiB (14.0 GiB) |

The unchanged chain on the same node type, 3 CPUs: `c28` 190.8 min (O_1_3),
171.4 min (O_1_2), 176.4 min (O_1_3 repeat); recordings 4:51:58, 4:29:40,
4:24:32; MaxRSS 8,057,153 / 6,412,071 / 9,647,061 KiB. With `c28` shortened,
`c27` (55 to 66 min) is now the longest stage.

**The parallel form is not always faster.** Two limits were seen:

- A recording's `c28` now takes as long as its slowest lambda. In these
  controls that is lambda 8 at 30 to 34 min, but lambda 8 can be far slower:
  for `20260115_L_2_1_FCMC` a count of the Viterbi state pairs gives about 9.6
  to 12.1 h for lambda 8 alone (an extrapolation), against 1,713 s measured for
  its lambda 2. Running the arms in parallel does not shorten that arm.
- On deigo020206 the first O_1_3 run took 121.3 min in `c28`, its arms 1,679 to
  7,222 s, against 35.0 min (arms 1,810 to 2,045 s) for the repeat on
  deigo020207. Slurm's TotalCPU is the same for both (6:50:56 against 6:51:46),
  so the workers did the same work and waited for CPU on deigo020206. Why they
  waited is not established.

Memory per recording grew to 1.5 to 2.9 times the serial run's (17.8 GiB at
most here). The cluster run's recordings that used most memory in one process
(15 GB) were not among the controls, so their peak with seven arms at once is
not measured.

### A misleading field

The provenance parameter `core_seconds` (printed as "core time") is the sum of
each arm's wall-clock seconds, not CPU time. On a busy node it overstates the
CPU used: the first O_1_3 run records 37,065 s against Slurm's 24,656 s
(6:50:56) for the whole job. Renaming it would be a change after this checked
commit, so it is left as it is pending a decision.
