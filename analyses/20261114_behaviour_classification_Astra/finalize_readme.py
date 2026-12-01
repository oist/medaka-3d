"""Update the readable handoff without changing the frozen design or results."""

import argparse
import json

from runtime import HERE, OUT, TABLES, json_write, now, pd, provenance, sha
from write_findings import markdown


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    validation = json.loads((OUT / "checks/result_validation_final.json").read_text())
    if not validation["require_complete"] or not validation["all_passed"]:
        raise RuntimeError("Resolve the scientific export checks before declaring completion")
    assessment = pd.read_csv(TABLES / "independent_hypothesis_assessment.csv")
    receipt = {
        "updated_at_utc": now(),
        "run_label": "Astra",
        "phase": "complete" if args.final else "independent_results_complete_comparison_pending",
        "required_graph_fits": 178,
        "recording_evaluations": len(pd.read_csv(TABLES / "recording_metrics.csv")),
        "comparison_opened": (OUT / "comparison/comparison_opening.json").exists(),
        "validation": validation,
        "fresh_behavior_holdout_available": False,
    }
    if receipt["recording_evaluations"] != 699:
        raise RuntimeError("The registered evaluation collection is incomplete")
    if args.final:
        receipt["checks"] = json.loads((OUT / "checks/final_checks.json").read_text())
        receipt["notebook"] = json.loads(
            (OUT / "checks/results_notebook_execution.json").read_text()
        )
        if not (OUT / "results/comparison_with_jingyi.csv").exists():
            raise RuntimeError("Complete the requested comparison before final handoff")
    source = HERE / "README.md"
    original = source.read_text(encoding="utf-8")
    design = original[original.index("## Question, scope and output") :]
    design = design[: design.index("## Approval, registration and execution")]
    design = design.replace(
        "| Recording | C34 | Complete ID-pass | BORIS | Planned use |",
        "| Recording | C34 | Complete ID-pass | BORIS | Primary use |",
    )
    design = design.replace(
        "Inputs were copied once and rehashed locally. Test arrays were copied as bytes;\n"
        "no test features, PCA, clusters or performance have been computed. Initial BORIS\n"
        "inspection is limited to recording identity and presence of target labels. G's\n"
        "labels were inspected to establish whether it can supply the requested holdout.",
        "Inputs were copied once and rehashed locally. Before approval, test arrays\n"
        "were copied only as bytes and BORIS inspection was limited to recording\n"
        "identity and target-label presence. The frozen registration and test-opening\n"
        "receipt precede all test feature/performance computation. G's labels were\n"
        "inspected for holdout eligibility; its behavior features remain unopened.",
    )
    if args.final:
        design = design.replace(
            "No collaborator intermediate under `runs/behavior_features/outputs/` has been\n"
            "opened or used; no collaborator analysis module is imported/executed.",
            "No collaborator feature intermediate was used for calculation, and no\n"
            "collaborator analysis module was imported or executed. The requested\n"
            "numerical summaries were opened only after the independent checkpoint.",
        )
        design = design.replace(
            "The specifically requested numerical report/output directories remain unopened\n"
            "until independent results have been saved. This limitation must remain in the\n"
            "final handoff.",
            "The requested numerical report/output directories were opened only after\n"
            "the immutable independent-result checkpoint. The access receipts and\n"
            "comparison-source checksums preserve that boundary.",
        )
    phase = (
        "Completed independent analysis, numerical comparison and scoped validation"
        if args.final
        else "Independent calculations complete; numerical comparison not yet opened"
    )
    checks = (
        "Final Ruff/pytest and fresh results-notebook execution are pending; see the\n"
        "actual check receipts rather than treating earlier interim checks as final."
    )
    if args.final:
        check_rows = []
        for name, item in receipt["checks"]["checks"].items():
            log = HERE / item["log"]
            tail = log.read_text(encoding="utf-8").strip().splitlines()
            check_rows.append(
                {"check": name, "exit_code": item["exit_code"], "last_log_line": tail[-1]}
            )
        checks = markdown(pd.DataFrame(check_rows))
        checks += (
            "\n\nThe final results notebook executed top-to-bottom in a fresh project\n"
            "kernel. The whole repository pytest suite was not run. The scoped tests\n"
            "cover analysis invariants, cohort structure and reviewed-identity loading;\n"
            "they do not validate every upstream reconstruction or automatic-ID model."
        )
    result_location = (
        "Local outputs are under `_outputs/results/`. The shared delivery places\n"
        "`claims.csv`, `comparison_with_jingyi.csv`, `figures/` and `tables/` directly\n"
        "under configured `work_dir/analyses/behaviour_classification/Astra/`.\n"
        "`FINDINGS.md` is the independent assessment saved before comparison;\n"
        "`COMPARISON.md` explains the subsequent numerical comparison.\n"
        "`RUNBOOK.md` gives reproduction commands and the layout of preserved evidence."
        if args.final
        else "Independent claims, figures and tables are under `_outputs/results/`.\n"
        "`FINDINGS.md` is the independent assessment to be frozen before opening\n"
        "the specified numerical comparator report and tables."
    )
    comparison_summary = (
        """## Numerical comparison after the freeze

Independent results were frozen at 2026-11-14 12:26:43 JST; comparator numerical
access began at 12:27:15 JST. `COMPARISON.md` and `comparison_with_jingyi.csv`
separate verified definition differences, effects tested within Astra and
unresolved explanations. The independent assessment above remains unchanged.

The global PCA ordering and broad QC state-ranking advantage agree in direction,
but the magnitude and close-range interpretation differ. The v6 parameter file
confirms single-order M-M PCA; Astra's primary uses both orders. The many-community
finding is shared, although state designs and null models differ. No stable
exclusive behavior class is established, and clustering is not uniformly harmful.

At the v8 FA0.5 operating point, attack counts are B 1/60, B+seq 3/60, T7+seq
26/60, T8+seq 3/60 and G8+seq 31/60. These have different coverage and model
definitions from Astra's 0/1/1/2 of 39 common-support bouts. The supplied v8
arms do not include a static-third-only comparison. Its G8 attack uses an M-M
base with female-relative context, so an F-M-versus-M-M focal mismatch is not
established for that particular arm. Its three E attack detections and four E
QC detections also qualify the universal unseen-fish-failure claim. See the
comparison's per-recording actual false rates and version-specific limitations.
"""
        if args.final
        else ""
    )
    text = f"""# Independent behavior classification: Astra

Owner: research supervisor. Execution: Astra. Started **2026-11-14, Asia/Tokyo**.
Status: **{phase}**. Updated {receipt["updated_at_utc"]}.

{result_location}

{design}
## Approval, registration and execution

The user approved continuation after the Japanese design/dependency request.
The design and input manifest were registered at **2026-11-13T23:52:25.514771Z**
(2026-11-14 08:52 JST), before test opening. Immutable records are under
`_outputs/registration/v1/`; the historical config status flags are unchanged.

All **178 required Infomap fits** finished with 500 trials per fit, recorded
Python random seeds and independent output keys. All **699 recording evaluations**
were collected. Missing AP for recordings with no evaluable target is undefined,
not zero. The whole-trial and primary splits overlap and are not independent
biological replications. No eligible unused target-annotated trio exists.

Approved extra dependencies were isolated under `_outputs/deps/`, from verified
wheels. No shared environment or lockfile was changed by this session.
`AMENDMENTS.md` preserves A1-A10. A1/A3/A5/A9 document input or implementation
corrections; original outputs remain archived. A2/A4/A6/A8 are post-test
exploratory diagnostics. A7 matches null-control support. A10 is a descriptive
export of fixed training partitions on test data, not a new full Q3 sweep fitted
separately for every held-out trio. None replaces the frozen primary results.

## Results

{markdown(assessment[["hypothesis", "independent_verdict", "qualification"]])}

Numerical anchors from the independent primary analysis:

- The paper-state baseline has 365 F-M and 268 M-M clusters at 0.1 s. In the
  F-M matched-budget contrast, <=20-mm frames give 64 clusters versus 605 at
  all distances, with exactly 87,984 transitions in each arm.
- At <=20 mm, PC1's squared association with signed height is 0.0244 for F-M
  and 0.000129 for M-M, despite the leading depth mode at all distances.
- Six-variable QC mean recording AP is 0.2059 on K/P new-day tests and 0.0347
  on E days. E is one unseen trio, and prevalence/vocabulary differ.
- Pair/third/history/both attack arms detect 0/1/1/2 of 39 usable M-M bouts
  from 73 original annotations. Actual false rates and source-coverage
  sensitivities accompany these counts; future context is a separate arm.
- A registered 17-frame score-smoothing sensitivity detects four E attack bouts
  with full source-frame coverage, while reducing overall usable-bout coverage.
  It remains a sensitivity result, not a detector selected on the test recordings.

For the numerical evidence, read `FINDINGS.md`, `claims.csv` and the recording-
and trial-level tables together. Each figure makes one claim and has its source
tables in `tables/figure_manifest.csv`. Coverage and bout-loss tables preserve
original annotations, evaluable counts and exclusions for every method.

{comparison_summary}

The main explanatory contrasts are distance scope in PCA; data amount, distance
and grid resolution in clustering; state-order versus variable-shift nulls;
ranking versus fixed-threshold detection; vocabulary, target prevalence and
training-bout budget in transfer. They do not by themselves identify a unique
biological cause. `interpretation_alternatives.csv` lists competing explanations
and a distinguishing next calculation or observation.

## Validation and limitations

{checks}

Scientific export checks verify the 178 expected fits, seeds/trials, 699 evaluation
rows, original-bout accounting, no duplicated M-M bouts, threshold counts, matched
PCA support, conditional null denominators, pre-300-second masks, graph occupancy
fractions and the 570 fixed-partition transfer rows. Exact assertions and results
are in `checks/result_validation_final.json` in the evidence layout.

Material limits: only three trios and one primary unseen trio; vocabulary/trio
confounding; provisional negatives in unlabeled time; disputed P_1_2 identity;
unverified cross-day M1/M2 correspondence; disproportionate loss near attack/wrap;
pre-fill coordinates that already contain upstream processing; and the disclosed
accidental broad-diff exposure. The primary attack factorial uses M-M with F as
third fish, so it cannot directly adjudicate an F-M focal/rival-male mechanism.

Failures, scheduling-only restarts and unavailable checks are recorded in
`EXECUTION_NOTES.md`. No progress-report document or shared package was edited.
No E/G automatic-ID benchmark, branch switch, stash, commit or push was performed.

## Next step

Use a shared blinded annotation protocol across trios, inspect excluded bouts in
source video, compare curvature with upstream unconstrained observations where
available, and reserve a new trio for a genuinely untouched behavioral holdout.
Review the proposed wording changes in `tables/progress_report_revisions.csv`
before editing the progress report; this analysis does not edit that document.
"""
    if not args.final:
        text = text.replace(
            "Review the proposed wording changes in `tables/progress_report_revisions.csv`\n"
            "before editing the progress report; this analysis does not edit that document.",
            "Next operational step: freeze independent results, then open only the\n"
            "requested comparator summaries and preserve source checksums.",
        )
    with provenance("astra_readme_handoff", OUT / "results") as record:
        record.input("independent_assessment", TABLES / "independent_hypothesis_assessment.csv")
        record.param("final", args.final)
        source.write_text(text, encoding="utf-8")
        json_write(HERE / "STATUS.json", receipt)
        record.output("readme", source, sha256=sha(source))
    print(phase, flush=True)


if __name__ == "__main__":
    main()
