# `c28` solves its lambdas in parallel processes

Date: 2026-12-01. Status: implemented on branch `extraction/c28-parallel-lambdas`,
not merged. The check below was written before the control ran.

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

Not run yet.
