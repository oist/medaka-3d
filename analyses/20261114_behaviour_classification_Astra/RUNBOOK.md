# Reproducing the Astra analysis

Run from the repository root with the existing project virtual environment.
All paths below are relative to this analysis folder unless specified otherwise.
The registered configuration is immutable. The historical dependency and
test-opening flags in `config.toml` are not current execution status; use the
registration receipts and `STATUS.json`. Do not run the preflight handoff writer
over the completed notebook.

After the independent freeze, the commands below document the execution rather
than authorize overwriting the frozen result. Use a separately authorized analysis
copy for a new run. Do not rerun collectors or numerical export writers in this
completed folder after comparator access; the boundary audit checks their hashes.

## Inputs and environment

`_outputs/preflight/input_manifest.json` pins original paths, cached paths,
checksums and sizes. Inputs were staged once under the ignored `_outputs/inputs/`.
The shared result contains the manifest, not another copy of the 2.90 GB input
set. Restore the exact files by checksum before a new calculation; do not select
a newer extraction or annotation silently. The reviewed-identity loader is the
existing `analyses/20261108_six_recording_identity/build_references.py` interface.
Its code is imported, not copied into this analysis.

`_outputs/dependency_receipt.json` pins the isolated package wheels. Extra modules
live under `_outputs/deps/`; `runtime.py` prepends only that directory. No project
environment or lockfile installation is needed. Reinstalling missing dependencies
requires explicit user authorization. The analysis uses CPU libraries and limits
numeric library threads to two; independent graph fits can run in separate
below-normal-priority processes on Windows.

Use `.venv/Scripts/python.exe -B` followed by
`analyses/20261114_behaviour_classification_Astra/<script>.py`. Every new output
stays in this analysis folder or the configured shared Astra result directory.
No checkout, stash, commit or push is part of reproduction.

## Calculation order

1. `inputs.py --phase all` and `features.py --phase all` reconstruct the named
   local caches through the existing loader. These calls require the preserved
   design-registration and test-opening receipts. A1 documents the diagnosed
   E_1_1 missing-anchor exception. Do not describe a rerun after seeing results
   as a newly blinded analysis.
2. `run_pca.py --phase all` computes the original PCA moments and summaries.
   `pca_fixed_support.py` computes the corrected exact paired-support filling
   contrast without replacing the original moments. `pca_ordering_diagnostic.py`
   is exploratory A6. Call `model_data.build_extra(short)` for each recording in
   `runtime.ALL` to construct third-fish and temporal arrays, and
   `paper_detection_sensitivity.build(short)` to prepare paper-filtered native
   arrays before the native-clock graph calculation.
3. `graph_jobs.py --stage remaining_baseline --workers 3`, then stages `nulls`,
   `null_controls`, and `fragmentation`, perform the registered graph comparisons.
   `native_sampling.py` performs the actual-clock sensitivity.
   `detection_graph_jobs.py --workers 3` builds nested training-only partitions.
   `null_information.py` calculates partition-independent transition statistics.
   These fits can take hours. Each uses 500 Infomap trials and an explicit seed;
   no completion shortcut or smaller trial count is used. Jobs with the same key
   serialize through an exclusive lock. A stale lock must be investigated, not
   deleted while its owner is active.
4. `run_evaluations.py --phase test --suite <suite>` runs each of `categorical`,
   `clusters`, `factorial`, `sensitivity`, and `supplementary`. `evaluation.evaluate`
   is additionally called for the primary quick-circle F-M `both` arm, which
   supplies the full-budget reference for the registered budget contrasts.
   `run_budget_controls.py` and `paper_detection_sensitivity.py` supply those
   contrasts. All fits and OOF thresholds are cached by training set and settings.
   Never calibrate a threshold on a test recording.
5. `run_overlap_sensitivity.py --suite <suite>` runs A4 for `categorical`,
   `factorial`, and `clusters`. `threshold_transfer.py` is exploratory A2.
   `regimes.py` computes the secondary JS regime analysis; it does not gate the
   supervised attack test. These are separate analyses with preserved primary
   results, not successive attempts to optimize the test score.
6. After every fit completes, run `assemble_results.py`, then
   `audit_coverage.py`, `annotation_missingness.py`, `paper_processing_audit.py`,
   `feature_support.py`, `model_bout_losses.py`, `cluster_enrichment.py`,
   `label_performance.py`, `prevalence_sensitivity.py`, and `graph_stability.py`.
   `q3_transfer.py` exports A10's fixed-partition test summaries on all declared
   distance scopes; it never refits a test partition.
   `sensitivity_contrasts.py` pairs saved primary and sensitivity metrics without
   fitting additional models or attributing between-implementation causes.
   These summaries preserve original bout IDs and distinguish zero detections
   from undefined AP and unavailable coverage. A8 is post-test descriptive.
7. Run `check_execution.py`, `write_claims.py`, `make_figures.py`, and
   `validate_results.py --require-complete`. Run `write_findings.py`,
   `write_revisions.py` and `finalize_readme.py` to save the independent H1-H6
   assessment before `freeze_independent.py`. The freeze is immutable and must precede
   numerical collaborator access. The archived snapshot is the evidence of
   this boundary, not a claim that the earlier accidental broad commit diff
   never occurred.
8. Only after that checkpoint, `open_comparison.py` opens the requested report
   by its exact Git path and inventories the two requested numerical directories.
   Preserve checksums of selected numerical summaries; do not import collaborator
   code or recompute through feature intermediates.
   After comparison and the final narrative, run `build_results_notebook.py`
   without `--draft` in a fresh project kernel. It executes real-result reading
   and figure cells top-to-bottom; it does not recompute the expensive models.
   `run_checks.py` preserves final Ruff and scoped pytest results;
   `verify_numeric_boundary.py` verifies that every frozen independent numerical
   artifact retains its checksum after numerical comparator access.
   `finalize_readme.py --final` updates the handoff with those actual checks.
   `publish_final.py` verifies checksums at the configured shared Astra root.
   It refuses to overwrite a conflicting existing final artifact.

Cached graph and model artifacts must not be reused after changing a scientific
setting under the same key. Make a separately named version and preserve both
results. No script should be run concurrently with a writer of the tables it
reads. A downstream collector can be rerun after all workers finish.

## Validation scope

Ruff covers the analysis Python files and notebook. Pytest covers
`test_science.py`, `tests/test_cohort.py`, and `tests/test_review_identity.py`.
Use `-o addopts= -q -ra -p no:cacheprovider --basetemp` with a new path inside
`_outputs/checks/`, and `--no-cache` for Ruff. Final actual commands, exit codes,
logs, source hashes, notebook receipt and invariant checks are under
`_outputs/checks/` (shared copy: `evidence/checks/`). The full repository test
suite is outside this scoped analysis and is not claimed to have passed.

The final notebook also resolves the shared layout (`tables/`, `figures/`, and
`evidence/`) when opened at the shared result root. Computation scripts remain
repository-relative and require the project package, configured roots and
checksummed input cache. The shared `code/` directory is an archived source copy,
not a second package installation.
