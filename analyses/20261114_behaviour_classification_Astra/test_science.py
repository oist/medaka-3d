"""Small synthetic counterexamples for scientific invariants; never fish evidence."""

from geometry import angle_to, corotating, derivative, fill_short, paper_state
from metrics import average_precision, choose_threshold, interval_stats
from runtime import np, runs


def test_angles_and_grid_endpoints():
    assert np.isclose(
        angle_to(np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))[0], np.pi / 2
    )
    x = np.array([[200.0, 0, 0, np.pi, -np.pi], [200.001, 0, 0, 0, 0]])
    states = paper_state(x)
    assert states[0] == 19 * 400 and states[1] == -1


def test_rotation_translation_invariance_and_shape():
    rng = np.random.default_rng(17)
    nodes = rng.normal(size=(20, 3, 3, 3))
    angle = 0.8
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    transformed = nodes @ rotation.T + np.array([9, -4, 2])
    assert corotating(nodes, 0, 1).shape == (20, 14)
    assert np.allclose(corotating(nodes, 0, 1), corotating(transformed, 0, 1))


def test_derivatives_and_filling_cannot_bridge_identity_boundary():
    times = np.arange(20) * 0.01
    position = np.column_stack([times, times * 0, times * 0])
    segment = np.r_[np.zeros(10), np.ones(10)]
    result = derivative(position, times, np.ones(20, bool), segment)
    assert np.isnan(result[8:12]).all()
    assert np.allclose(result[2:8, 0], 1)
    nodes = position[:, None].copy()
    nodes[9:11] = np.nan
    filled, _ = fill_short(nodes, times, np.ones(20, bool), segment)
    assert np.isnan(filled[9:11]).all()
    filled, added = fill_short(nodes, times, np.ones(20, bool), np.zeros(20))
    assert np.isfinite(filled).all() and added.sum() == 2


def test_average_precision_ties_are_not_order_dependent():
    assert average_precision([True, False, True, False], [1, 1, 1, 1]) == 0.5
    assert average_precision([False, True, False, True], [1, 1, 1, 1]) == 0.5
    assert np.isnan(average_precision([False], [1]))


def test_threshold_does_not_exploit_low_score_run_merges():
    # Highest isolated peak is false; dropping to zero would connect it to a positive.
    score = np.array([1.0, 0.0, 0.5])
    labels = np.array([False, False, True])
    threshold, details = choose_threshold(score, labels, np.ones(3, bool), np.zeros(3), 1)
    assert np.isinf(threshold) and details["status"] == "first_exceedance"
    assert interval_stats(score, labels, np.ones(3, bool), np.zeros(3), -1)[0] == 0


def test_tied_batch_and_gap_interval_accounting():
    scores = np.ones(5)
    mask = np.array([1, 1, 0, 1, 1], bool)
    labels = np.array([1, 0, 0, 0, 0], bool)
    assert list(runs(mask)) == [(0, 2), (3, 5)]
    assert interval_stats(scores, labels, mask, np.zeros(5), 0)[:2] == (1, 2)
    threshold, details = choose_threshold(scores, labels, mask, np.zeros(5), 2)
    assert threshold < 1 and details["false_intervals"] == 1


def test_float32_threshold_comparison_preserves_tied_batch():
    scores = np.array([0.3, 0.3], dtype=np.float32)
    labels = np.array([True, False])
    threshold, _ = choose_threshold(scores, labels, np.ones(2, bool), np.zeros(2), 1)
    assert interval_stats(scores, labels, np.ones(2, bool), np.zeros(2), threshold)[2] == 2


def test_transitions_do_not_jump_over_missingness_or_segment_changes():
    from graphs import count_transitions

    seq = [{"state": np.array([0, 1, -1, 0, 1]), "segment": np.zeros(5)}]
    counts, _ = count_transitions(seq, 2, lag=2)
    assert counts.sum() == 0
    counts, _ = count_transitions(seq, 2, lag=1)
    assert counts[0, 1] == 2
    seq[0]["segment"] = np.arange(5)
    counts, _ = count_transitions(seq, 2, lag=1)
    assert counts.sum() == 0


def test_seeded_igraph_api_and_classifier_runtime():
    import random

    import igraph as ig
    from sklearn.ensemble import HistGradientBoostingClassifier

    graph = ig.Graph(n=4, edges=[(0, 1), (1, 0), (2, 3), (3, 2)], directed=True)
    ig.set_random_number_generator(random)
    random.seed(20261114)
    a = graph.community_infomap(edge_weights=[1.0] * 4, trials=500).membership
    random.seed(20261114)
    b = graph.community_infomap(edge_weights=[1.0] * 4, trials=500).membership
    assert a == b and a[0] == a[1] and a[2] == a[3] and a[0] != a[2]
    x = np.arange(100)[:, None]
    model = HistGradientBoostingClassifier(max_iter=3, min_samples_leaf=5, early_stopping=False)
    model.fit(x, np.arange(100) >= 50)
    assert model.predict_proba(x)[0, 1] < model.predict_proba(x)[-1, 1]


def test_native_clock_transition_cannot_cross_a_missing_frame():
    from graphs import count_transitions

    sequence = {
        "state": np.array([0, 1, -1, 0, 1, 0]),
        "segment": np.zeros(6),
        "target_index": np.array([2, 3, 4, 5, 5, 5]),
    }
    counts, _ = count_transitions([sequence], 2, lag=0)
    assert counts.sum() == 2 and counts[0, 0] == 1 and counts[1, 0] == 1


def test_unresolved_wrap_partner_does_not_become_a_positive(monkeypatch):
    import model_data
    from runtime import pd

    events = pd.DataFrame(
        [
            {
                "actor": -1,
                "target": -1,
                "subject": "m2",
                "start": 1,
                "stop": 3,
                "family": "wrap",
                "label": "wrap",
            }
        ]
    )
    monkeypatch.setattr(
        model_data, "record", lambda short: {"times": np.arange(5), "bouts": events}
    )
    positive, excluded = model_data.label_masks("synthetic", "wrap")
    assert not positive.any()
    assert not excluded[:, 0].any() and excluded[1:3, 1:].all()


def test_prior_standardization_preserves_ap_at_observed_prevalence():
    from prevalence_sensitivity import standardized_ap

    y = np.array([1, 0, 1, 0, 0, 0], bool)
    score = np.array([0.8, 0.8, 0.5, 0.5, 0.1, 0.1])
    assert np.isclose(standardized_ap(y, score, y.mean()), average_precision(y, score))
    assert np.isclose(standardized_ap(y, np.ones(6), 0.1), 0.1)
    assert np.isnan(standardized_ap(np.zeros(6, bool), score, 0.1))
