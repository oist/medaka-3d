"""Export competing interpretations and discriminating follow-up observations."""

from runtime import table


def main():
    entries = [
        (
            "Q2",
            "The leading global PCA mode tracks signed height",
            "Vertical organization is a general feature of close social interactions",
            "Large depth variation during separated swimming dominates global covariance",
            "Within 20 mm the leading depth interpretation disappears; within 40 mm it persists. "
            "A 3D-distance cutoff also bounds height geometrically. This demonstrates "
            "distance-scope dependence but does not identify a social cause.",
            "Compare distance-matched annotated encounters and non-encounters within each trio, "
            "using preregistered subspace correlations and a new annotated trial.",
        ),
        (
            "Q2",
            "Final filling changes global PCA little",
            "Body-bend variation is biologically weak relative to between-fish displacement",
            "Upstream constraints already suppress bending in the available pre-fill array",
            "Exact paired-support pre/post-fill comparisons isolate the final filling step only. "
            "Unsigned bend angles also have a nonlinear relation to linear coordinate PCs.",
            "Blindly measure body curvature in synchronized camera images for a stratified random "
            "sample; compare unconstrained triangulation, processed nodes and final fills.",
        ),
        (
            "Q1/Q3",
            "The baseline contains many more than 56 clusters",
            "Medaka possess many stable discrete maneuver types",
            "Finite sampling, grid boundaries and temporal smoothness create subdivisions",
            "Counts change with sample fraction, distance scope, grid and lag; variable shifts "
            "preserve high transition information, while observed cluster-retention excess "
            "remains modestly higher. These contrasts do not validate maneuver names.",
            "Use a new trial and a surrogate that time-shifts complete fish trajectories relative "
            "to each other while preserving within-fish kinematics; compare partition persistence "
            "and blinded video descriptions.",
        ),
        (
            "Q3",
            "Close-range graphs have fewer communities at the same transition budget",
            "Distant swimming adds distinct dynamical regimes",
            "The fixed distance grid gives close encounters fewer occupied states "
            "and more observations per state",
            "Transition counts are exactly matched, but occupied state support is not. "
            "Data-amount and coarse-grid controls also change community counts, "
            "so the close-range effect has no unique biological attribution.",
            "Preregister a crossed distance-scope by grid-resolution comparison, including "
            "a near-range grid that uses all distance bins, and match transition budgets. "
            "Compare held-out retention and partition stability as well as cluster counts.",
        ),
        (
            "Q4",
            "Some six-variable clusters are enriched for courtship",
            "An enriched cluster identifies a transferable maneuver",
            "A small cluster captures one annotated episode or a trial-specific label convention",
            "Report target purity together with original bout count and held-out-trial purity; "
            "one perfectly pure training cluster has only ten frames from one bout.",
            "Have blinded observers describe clips selected from a fixed enriched cluster and "
            "matched controls in a newly annotated trio, without revealing the cluster assignment.",
        ),
        (
            "Q5",
            "Temporal or combined attack features help some recordings",
            "Third-fish context and ordered responses jointly identify attack",
            "Gains depend on vocabulary, feature representation or threshold transfer",
            "The arms share support and classifier settings, but AP gains vary by recording. "
            "Future context increases some bout counts without consistently improving AP.",
            "Predefine a focal-male representation with female and rival explicit; evaluate "
            "the same four arms on newly annotated trios with a shared annotation protocol.",
        ),
        (
            "Q6",
            "Raw AP is lower for several E_1 courtship detectors",
            "Unseen fish express a different movement distribution",
            "Target prevalence, vocabulary, available positive bouts and labeling criteria differ",
            "A8 standardization reduces some gaps, marginal feature shifts are heterogeneous, "
            "and whole-trial holdouts do not show uniform failure. Registered score smoothing "
            "detects four fully retained E attack bouts, while losing other usable bouts. "
            "Trial and annotator effects "
            "remain confounded in this three-trio dataset.",
            "Cross-label the same randomly selected clips from every trio with common definitions "
            "and blinded annotators, then test on a fresh trio with matched training-bout budgets.",
        ),
        (
            "Q4/Q6",
            "A detector can have above-chance AP and no detected bouts",
            "The representation carries no useful behavior signal",
            "OOF score calibration transfers poorly to the final fitted model or new recording",
            "Primary thresholds are fixed from training only. A2 lowers some thresholds using "
            "optimistic training resubstitution and raises both detections and false intervals.",
            "Reserve independent calibration recordings from training trios before fitting a new "
            "detector, and evaluate calibration and held-out-trio ranking separately.",
        ),
        (
            "Coverage",
            "Attack and wrap have disproportionate identity exclusions",
            "Performance on usable frames represents the full behavioral repertoire",
            "Occluded or fast interactions are selectively missing, leaving an easier subset",
            "Annotation-conditioned ID rejection is higher during attack and wrap; the per-bout "
            "waterfall quantifies loss but cannot recover the unobserved outcomes.",
            "Blindly review a random sample of excluded and retained bouts in the source videos, "
            "score difficulty and recoverable identity without selecting by detector success.",
        ),
    ]
    columns = [
        "question",
        "observation",
        "interpretation_a",
        "interpretation_b",
        "current_discriminating_evidence",
        "next_discriminating_calculation_or_observation",
    ]
    table("interpretation_alternatives", [dict(zip(columns, row, strict=True)) for row in entries])


if __name__ == "__main__":
    main()
