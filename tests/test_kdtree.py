import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from bd24.baselines import kdtree
from bd24.baselines.batch import run_batch
from bd24.baselines.kdtree import KDTreeBaseline, KDTreeClassifier, KDTreeSMOTE
from bd24.data.synthetic import make_stream


def test_smote_leaves_partition_the_class_and_respect_leaf_size():
    X = np.random.default_rng(0).normal(size=(1000, 4))
    leaves = KDTreeSMOTE(leaf_size=64).leaves(X)
    flat = np.concatenate(leaves)
    assert sorted(flat) == list(range(1000)) and max(map(len, leaves)) <= 64


def test_smote_splits_on_smallest_spread_and_skips_features_with_two_values():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(0, 5, 200), rng.normal(0, 1, 200), rng.integers(0, 2, 200)])
    leaves = KDTreeSMOTE(leaf_size=100).leaves(X)  # one split
    assert len(leaves) == 2
    left, right = X[leaves[0]], X[leaves[1]]
    assert left[:, 1].max() <= right[:, 1].min()  # feature 1: smallest spread
    # feature 2 has the smallest spread overall but only two values
    assert X[:, 2].std() < X[:, 1].std()


def test_new_records_are_means_of_five_from_one_leaf():
    X = np.repeat(np.arange(0, 1000, 10.0), 3)[:, None] + np.zeros((300, 2))
    X[:, 1] = np.random.default_rng(2).normal(size=300) * 100  # larger spread, never split on
    smote = KDTreeSMOTE(leaf_size=30, seed=0)
    boxes = [(X[l, 0].min(), X[l, 0].max()) for l in smote.leaves(X)]
    y = np.r_[np.zeros(300, int), np.ones(1000, int)]
    Xo, yo = smote.resample(np.r_[X, np.zeros((1000, 2))], y)
    new = Xo[1300:]
    assert len(new) == 700 and (yo[1300:] == 0).all() and np.bincount(yo).tolist() == [1000, 1000]
    for v in new[:, 0]:  # inside one leaf's range: averaged within one leaf
        assert any(lo <= v <= hi for lo, hi in boxes)
    grid = new[:, 0] * 5 / 10  # a mean of five multiples of 10
    np.testing.assert_allclose(grid, np.round(grid), atol=1e-9)


def test_smaller_class_is_oversampled_even_if_it_is_benign():
    X = np.random.default_rng(3).normal(size=(500, 3))
    y = np.r_[np.zeros(100, int), np.ones(400, int)]  # attacks are the majority
    Xo, yo = KDTreeSMOTE().resample(X, y)
    assert np.bincount(yo).tolist() == [400, 400] and (yo[500:] == 0).all()
    np.testing.assert_array_equal(Xo[:500], X)


def test_classifier_tree_sides_share_a_25_percent_buffer():
    X = np.arange(200, dtype=float)[:, None]
    tree = KDTreeClassifier(leaf_size=150).fit(X, np.zeros(200, int))
    left, right = (tree.leaves_[i] for i in range(2))
    assert sorted(left) == list(range(0, 125)) and sorted(right) == list(range(75, 200))
    assert tree.median_[0] == 100 and tree.size() == 250


def test_classifier_takes_features_in_turn_without_backtracking():
    X = np.random.default_rng(4).normal(size=(400, 3))
    tree = KDTreeClassifier(leaf_size=50).fit(X, np.zeros(400, int))
    root, child = 0, tree.left_[0]
    assert tree.axis_[root] == 0 and tree.axis_[child] == 1
    leaf = tree.leaf_of(X[:1])[0]
    assert tree.leaf_of(X[:1] + np.array([[0, 0, 0]]))[0] == leaf


def test_classifier_is_close_to_exact_neighbours_on_easy_data():
    X, y = make_stream(6000, n_features=5, n_informative=5, minority_ratio=0.3, separation=3.0, seed=5)
    train, test = slice(0, 5000), slice(5000, None)
    ours = KDTreeClassifier(leaf_size=100).fit(X[train], y[train]).predict(X[test])
    exact = KNeighborsClassifier(5).fit(X[train], y[train]).predict(X[test])
    assert (ours == exact).mean() > 0.9
    assert (ours == y[test]).mean() > (exact == y[test]).mean() - 0.03


@pytest.mark.parametrize("classifier", ["forest", "kdtree"])
def test_baselines_learn_an_imbalanced_stream(classifier):
    X, y = make_stream(20_000, n_features=10, n_informative=5, minority_ratio=0.01, separation=1.5, seed=6)
    model = KDTreeBaseline(classifier, seed=0).fit(X[:10_000], y[:10_000])
    p, t = model.predict(X[10_000:]), y[10_000:]
    recall = [(p[t == c] == c).mean() for c in (0, 1)]
    assert np.sqrt(np.prod(recall)) > 0.6, recall


def test_baseline_needs_both_classes():
    with pytest.raises(ValueError):
        KDTreeBaseline().fit(np.zeros((10, 2)), np.zeros(10, int))


class Spy:
    """Records what each fitted model saw."""

    seen: list = []

    def fit(self, X, y):
        Spy.seen.append((len(y), X[0, 0], X[-1, 0]))
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_frozen_baseline_trains_once_on_the_warm_up():
    X, y = np.arange(10_000.0)[:, None], np.arange(10_000) % 2
    Spy.seen = []
    result = run_batch(X, y, Spy, warmup_rows=3000)
    assert result.trainings == [(0, 3000)] and Spy.seen == [(3000, 0, 2999)]
    assert (result.predictions[:3000] == -1).all() and (result.predictions[3000:] == 0).all()


def test_retraining_uses_only_labelled_rows_in_a_window():
    X, y = np.arange(20_000.0)[:, None], np.arange(20_000) % 2
    result = run_batch(X, y, Spy, warmup_rows=3000, retrain_every=5, window=2000)
    assert result.trainings[0] == (0, 3000)
    for (start, end), at in zip(result.trainings[1:], range(8000, 20_000, 5000)):
        assert (start, end) == (at - 2000, at)  # retrained before predicting row `at`
    assert len(result.predict_seconds) == 17


def test_defaults_are_the_papers():
    assert (kdtree.SMOTE_LEAF, kdtree.K, kdtree.N_AVERAGED, kdtree.BUFFER) == (64, 5, 5, 0.25)
