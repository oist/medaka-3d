"""Refresh the durable execution status without changing the frozen registration."""

import json

from runtime import HERE, OUT, json_write, now


def main():
    progress = json.loads((OUT / "results/execution_progress.json").read_text())
    status = json.loads((HERE / "STATUS.json").read_text())
    status.update(
        updated_at_utc=now(),
        status="registered_analysis_running",
        design_approved=True,
        design_registered=True,
        test_results_computed=True,
        jingyi_numerical_comparison_started=False,
        amendments=[f"A{i}" for i in range(1, 11)],
        graph_execution=progress,
        checks_not_run=["full pytest suite", "final results notebook execution"],
        check_scope_note="Existing checks describe the preflight handoff; "
        "final results validation is pending.",
    )
    json_write(HERE / "STATUS.json", status)
    path = HERE / "README.md"
    text = path.read_text(encoding="utf-8").split("## Approval, registration and execution")[0]
    text += f"""## Approval, registration and execution

The user approved continuation after the Japanese design and isolated-dependency
request. The scientific design and input manifest were frozen at
**2026-11-13T23:52:25.514771Z** (2026-11-14 08:52 JST), before test opening.
Immutable copies and the test-opening record are in `_outputs/registration/v1/`.
The historical status flags in the frozen `config.toml` remain unchanged;
registration and the test-opening receipt are the execution gates.

igraph 1.0.0 and scikit-learn 1.9.1, with missing runtime dependencies, were
installed only under `_outputs/deps/` from checksum-verified wheels. The project
environment and lockfile were not changed. Two `uv` cache-rename attempts failed;
the approved isolated destination was populated directly from verified wheels.
See `_outputs/dependency_receipt.json`.

`AMENDMENTS.md` records A1-A10. A1 concerns the diagnosed E_1_1 invalid-anchor
guard failure; A3 preserves an unresolved wrap partner; A5 corrects narrow-label
bout summaries. A2 (threshold transfer), A4 (annotation overlap precedence), and
A6 (male-ordering PCA), and A8 (prevalence standardization) are explicitly
**post-test exploratory diagnostics**. A7 matches variable-shift control support.
Their results cannot replace the frozen primary results. Original per-model
evaluation files are retained.

Each Infomap fit uses 500 trials and a recorded Python `random` seed. Independent
fits run in parallel. Only verified Astra process trees were restarted to change
scheduling; completed fits were retained and interrupted fits restarted with
the same key, seed and 500 trials. The relevant receipts are under
`_outputs/checks/`. Astra Python jobs use below-normal scheduling priority to
yield to unrelated training and interactive work.

## Results and execution status

This is an **interim execution record**, updated {now()}. The graph audit reports
**{progress["complete_graphs"]} / {progress["expected_graphs"]}** required fits saved.
All nine eligible recordings have staged inputs, reviewed-identity geometry,
PCA moments, annotation/coverage audits, and native pair/third-fish/time features.
Most supervised comparisons are saved; Infomap nulls and cross-validation
partitions are still running. `execution_graph_audit.csv` identifies every
pending fit. Do not interpret an absent result as zero or as a failed hypothesis.

Saved independent numerical tables and figures are under `_outputs/results/`.
They are refreshed as already registered jobs finish. Jingyi's specified
numerical report and output directories remain **unopened**. A complete
independent-results checkpoint will precede that comparison.

Current substantive evidence:

- At the paper baseline, training F-M/M-M partitions contain **365/268 clusters**.
  Native-clock sampling of the same paper-filtered F-M coordinates gives **362**.
- F-M frames within 20 mm give **64 clusters**, versus **605** with the identical
  **87,984 transitions** sampled from all distances. This also changes occupied
  state space and transitions per occupied state; it is not an isolated estimate
  of how many biological behaviors exist.
- All-distance training PCA supports a leading depth mode, but at 20 mm PC1's
  squared correlation with signed height falls to **0.0244 (F-M)** and
  **0.000129 (M-M)**. Final filling changes matched-frame PCA very little.
  Pre-fill coordinates are already processed, so upstream model effects remain
  unresolved. A6 shows that male-order symmetrization sharpens the separation
  without reversing the all-distance ordering in the training data.
- Transition MI exceeds state-order shuffles but not independent-variable
  shifts. Temporal smoothness is therefore an important alternative explanation
  to coordinated behavioral modules. The null tests are conditional trajectory
  randomizations, not biological-replicate tests.
- Frame AP and fixed-threshold bout detection diverge. For the four-arm attack
  comparison, adding both feature sets does not consistently improve AP across
  recordings. The future-context sensitivity detects more bouts, including in
  E_1, but uses offline information and different calibrated score thresholds.
- Annotation vocabulary is confounded with trial: K/E use courtship and dash;
  P uses quick circle/incomplete qc and attack/attempted att. Narrow literal
  definitions cannot evaluate the same biological contrasts in all trios.
  P_1_2 loses all post-300-second quick-circle bouts under the frozen strict
  overlap policy; A4 retains these explicit targets as an exploratory contrast.

## Validation, limitations and next step

The preflight inventory notebook ran top-to-bottom in a fresh project kernel.
Preflight scoped checks were **50 passed, 2 skipped**; the two real-asset cohort
checks skipped because the sandbox process could not access the mapped asset
root. Shared inputs were staged separately. Subsequent scientific synthetic
checks and the same repository test scope returned exit code 0 after the
native-clock and unresolved-partner checks were added. Final checks and a fresh
execution of the results notebook remain pending. The full suite was not run.

Material limitations remain three trios, one unseen trio in the primary split,
no eligible fresh holdout, unverified cross-day M1/M2 correspondence, incomplete
negative-annotation evidence, disputed P_1_2 identity, processed pre-fill nodes,
and the disclosed accidental broad-diff exposure. No E/G automatic identity
accuracy was scored. No progress-report document was edited.

Next: finish all registered fits, freeze independent claims/figures/tables with
hashes, then open the specified Jingyi numerical results for comparison. Execute
the final notebook, run scoped Ruff/pytest checks, publish the requested named
outputs under the authorized Astra shared root, and deliver the Japanese report.
"""
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
