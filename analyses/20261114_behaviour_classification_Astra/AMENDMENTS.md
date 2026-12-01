# Registered execution amendments

## A1: E_1_1 whole-file loading guard (2026-11-14)

Timing: after opening the fixed test phase, before any E_1_1 feature, PCA,
behavior score or detection result. K_1_3/P_1_3 feature and PCA moments existed,
but had not been inspected for an outcome or used to choose this correction.

The original >=99.5% package-to-chain matching guard rejected E_1_1 at
98.9997601%. A diagnostic found 1,038,051 finite package positions and
1,027,668 matched positions. All 10,383 unmatched positions have invalid C34
support. Among finite package positions with valid same-index C34, zero differ
by >1 mm, and all matched positions use the same slot index (fraction 1.0).
E_1_2 and E_1_3 pass the original guard at 99.7874877% and 99.7535187%.
Evidence: `_outputs/checks/E_input_contract_failures.json`.

The existing loader and per-position matching tolerance are unchanged. Allow
an exception to the whole-file guard only when (1) every unmatched finite
package position has invalid same-index C34, (2) every valid same-index pair
agrees within 0.001 mm, and (3) all matched slot indices agree. Reject all
unmatched positions as before. Do not add identity support or interpolate it.
Keep excluded exposure in the coverage denominator. Apply this deterministic
guard to every recording, not an E-specific acceptance threshold.

The failed original input contract is retained. Results using E_1_1 are marked
as using amendment A1. The primary generalization table also supports excluding
E_1_1, preserving the original guard's evaluable test subset. This is a verified
missing-support explanation, not evidence about automatic identity accuracy.

## A2: exploratory threshold-transfer diagnostic

Motivation observed after opening the frozen test results: several models have
above-chance AP but zero detected bouts even on the same-trio new-day tests.
Add a diagnostic comparing the frozen out-of-trial calibration threshold with
a threshold calibrated on the final model's own training predictions, using
the identical 0.5 false-interval/pair-minute rule. No test labels choose either
threshold. Evaluate the alternative threshold only as a clearly marked
post-test exploratory diagnostic, with actual test false rates and alarm time.
This is an optimistic training calibration and cannot replace the primary
cross-trial threshold or count as confirmatory replication. Save primary outputs
unchanged. Restrict the diagnostic to six-state quick circle (F-M), six-state
attack (M-M), and the combined factorial attack model (M-M).

## A3: preserve an unresolved wrap partner

The exclusion audit found one K_1_3 wrap annotation, source row 27, with Subject
`m2` rather than an explicit pair. Keep this original bout unresolved and report
it as unevaluable due to an unspecified partner. Do not infer a female partner
or label all pairs containing M2 as positive wrap. Mask the affected time from
wrap evaluation for incident pairs. Other-target one-versus-rest labels remain
unchanged, so primary quick-circle and attack fits, scores, masks and thresholds
are unaffected. Corrected supplementary wrap outputs use `wrap_schema_v2`;
earlier supplementary wrap files remain preserved and are excluded from final
summaries. The global bout audit includes the unresolved original event, so
pair-specific denominators can be reconciled with the source annotation total.

## A4: exploratory target-priority overlap interpretation

The frozen mask excludes any non-target annotation overlap. Its audit found
that P_1_2 contributes zero evaluable quick-circle bouts: two of 13 occur before
300 s and all 11 later bouts overlap excluded annotations despite mostly valid
positions. This is an annotation-ontology choice, not an identity/3D rejection.

Preserve the frozen strict-overlap results. Add an explicitly post-test
exploratory sensitivity in which an explicit target label takes priority over
generic excluded annotation at the same frame/pair; follow-only, chase-only,
approach-only and other excluded-only frames remain excluded. All geometry,
identity, temporal support, vocabulary definitions, classifier parameters,
splits and training-only threshold rules are unchanged. Do not repair identity
or infer missing behavior labels. Name the variant `target_priority` and prefix
its splits `exploratory_overlap_`. The historical `start` configuration column
stores this variant label, but its actual exclusion is still the first 300 s.

Evaluate distance and six-state models on the primary and LOTO splits, the
paper-state/cluster comparators on the primary split, and the four factorial
attack arms on the primary split. Also check the narrow vocabulary for the
primary six-state comparisons. This sensitivity cannot be advertised as a
prospective replication and must not replace the frozen primary results.

## A5: narrow-vocabulary bout-denominator correction

The final table collector found that raw narrow-vocabulary evaluations retained
broad-synonym event rows in their bout denominator. Their frames were already
excluded by the frozen narrow label mask. Restrict narrow event summaries to
`quick circle` or `attack`, respectively, and export the removed source rows in
`narrow_definition_excluded_bouts.csv`. Recompute bout totals from these filtered
event tables. Do not change model fits, predictions, thresholds, frame AP, or
the broad primary analysis. Preserve all original evaluation CSV files. Future
evaluation calls apply the same event-definition check before emitting rows.

This is an implementation correction to the specified narrow definition, not a
new outcome-selected scientific analysis. Collection also reports coverage
against the actual declared start window for the reviewer-start sensitivity;
the original post-300-second coverage ratio remains in a separately named column.

## A6: exploratory male-ordering PCA diagnostic

The primary PCA pools both male-male orderings with equal weight. Its unusually
clean separation of signed height from horizontal distance can partly reflect
this symmetrization. After observing the independent PCA results, additionally
refit covariance PCA to each single male ordering using the already saved
per-recording moments. Compare all distances, 40 mm, and 20 mm; retain the frozen
two-ordering PCA as primary. This does not assert M1/M2 identity across days.

This is a post-test descriptive diagnostic of representation, not a newly
confirmatory hypothesis test. No supervised features, labels, models, thresholds,
or splits change. Jingyi's specified numerical outputs remain unopened.

## A7: match Infomap control support to variable-shift eligibility

Variable shifts require continuous runs of at least 10 seconds. The separately
computed transition-information contrast already uses observed data restricted
to those exact runs. Apply the same matched-support control to Infomap cluster
and retention comparisons, adding one 500-trial observed fit per pair type.
Keep the full-support primary baseline and all null realizations unchanged.
This prevents a difference in eligible runs from being mistaken for a null-model
effect. The expected fit audit therefore increases from 176 to 178 jobs.

## A8: exploratory prevalence-standardized AP

The primary recording AP and AP/chance summaries suggest that low E_1 target
prevalence contributes to the apparent transfer gap. Add a post-test diagnostic
that preserves each recording's empirical positive/negative score distributions
but standardizes their mixture to the corresponding final model's training
prevalence. At each tied-score threshold, use
`precision = p_train * TPR / (p_train * TPR + (1-p_train) * FPR)` and integrate
over the same recall increments as ordinary AP. The standardized chance is
`p_train`. Recordings without positive or negative usable frames are undefined.

Do not change any prediction, feature, threshold, bout count, or primary AP.
This is a descriptive prior-shift calculation, not a new detection metric for
confirmatory claims and not evidence that annotation criteria are identical.
Restrict it to saved primary detectors; no model selection uses its results.
Keep the original unstandardized values beside the diagnostic values.

## A9: use identical near-distance support in the filling contrast

The matched PCA variants share complete raw/filled frames, but their original
near-distance subsets each applied the distance cutoff to their own coordinates.
In training this changes two to four ordered-frame counts at 20/40 mm. Preserve
all original moments and exports, and add `pca_fill_fixed_support.csv` using the
raw pectoral distance to select exactly the same frames in both variants.
Report all distances and both registered cutoffs with the same equal-stream
weighting. This corrects the implementation of a matched-support contrast;
it does not change the primary raw-coordinate H1 analysis or any detector.
The available pre-fill coordinates already contain upstream processing, so
this comparison still cannot isolate the entire reconstruction/body-model effect.

## A10: descriptive transfer summaries of the frozen Q3 partitions

The registered Q3 plan also called for summaries by test trial. Complete that
export by applying every already fitted Q3 training partition to each primary
test recording, on the three registered distance scopes (all, <=20, <=40 mm).
Report occupied clusters, mapped exposure, largest-cluster occupancy and
retention above independent marginals without refitting or selecting a partition.
K/P are explicitly same-trio new-day tests; only E is a new trio in this split.
This is not an additional whole-trial-refitted Q3 parameter sweep.

This output definition was made explicit after test opening and is descriptive.
It does not change any Q3 training fit, classifier, threshold or primary result.
The learning-amount and distance contrasts keep their original training keys;
the test distance scope is an independent reporting column. All combinations are
exported, rather than choosing a favorable test scope.
