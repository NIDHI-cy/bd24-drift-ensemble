import numpy as np
import pytest

from bd24.core.pipeline import METHODS, SINGLE_SGD, Config, Pipeline
from bd24.core.oversampling import random_oversample
from bd24.data.synthetic import make_stream
from bd24.runners.local import run


@pytest.mark.parametrize("method", METHODS)
def test_every_method_runs_and_is_repeatable(method):
    X, y = make_stream(4500, minority_ratio=0.05)
    config = Config(n_members=3, **METHODS[method])
    a, b = run(X, y, config, warmup_batches=2), run(X, y, config, warmup_batches=2)
    assert np.array_equal(a.predictions, b.predictions)
    assert (a.predictions[:2000] == -1).all() and np.isnan(a.gmean[:2000]).all()
    assert set(a.predictions[2000:]) == {0, 1}
    assert a.batch_ends.tolist() == [3000, 4000, 4500]  # short last batch included
    assert a.recalls.shape == (3, 2)


def test_batch_is_predicted_before_its_labels_are_used():
    X, y = make_stream(3000, minority_ratio=0.1)
    flipped = y.copy()
    flipped[2000:] = 1 - flipped[2000:]
    config = Config(n_members=3)
    a = run(X, y, config, warmup_batches=1)
    b = run(X, flipped, config, warmup_batches=1)
    assert np.array_equal(a.predictions, b.predictions)


def test_training_order_of_members_does_not_matter():
    X, y = make_stream(2000, minority_ratio=0.05)

    class Reversed(Pipeline):
        def train_members(self, X, y):
            self.members.reverse()
            super().train_members(X, y)
            self.members.reverse()

    results = []
    for cls in (Pipeline, Reversed):
        p = cls(Config(n_members=4))
        p.warm_up(X[:1000], y[:1000])
        results.append(p.process(X[1000:], y[1000:]).predictions)
    assert np.array_equal(*results)


def test_members_differ_from_each_other():
    X, y = make_stream(1000, minority_ratio=0.05)
    p = Pipeline(Config(n_members=3))
    p.warm_up(X, y)
    coefs = [m._model.coef_ for m in p.members]
    assert not np.allclose(coefs[0], coefs[1])


def test_feature_subsets_are_sized_varied_and_repeatable():
    X, y = make_stream(1000, n_features=30, minority_ratio=0.05)
    subsets = []
    for _ in range(2):
        p = Pipeline(Config(feature_fraction=0.6))
        p.warm_up(X, y)
        subsets.append([tuple(m.features) for m in p.members])
    assert subsets[0] == subsets[1]
    assert all(len(set(s)) == 18 for s in subsets[0])
    assert len(set(subsets[0])) == 10


def test_member_ignores_columns_outside_its_subset():
    X, y = make_stream(1000, minority_ratio=0.3)
    p = Pipeline(Config(n_members=1, feature_fraction=0.5))
    p.warm_up(X, y)
    used = p.members[0].features
    unused = np.setdiff1d(np.arange(8), used)
    before = p.predict_members(X)
    for columns, same in [(unused, True), (used, False)]:
        X2 = X.copy()
        X2[:, columns] += 100
        assert np.array_equal(before, p.predict_members(X2)) == same


def test_oversampling_improves_minority_recall():
    X, y = make_stream(20_000, minority_ratio=0.01)
    recall = {}
    for method in ("no_resampling", "random_oversampling"):
        p = run(X, y, Config(**METHODS[method])).predictions
        recall[method] = (p[(y == 1) & (p >= 0)] == 1).mean()
    assert recall["random_oversampling"] > recall["no_resampling"] + 0.1


def test_batches_without_minority_rows_are_handled():
    X, y = make_stream(4000, minority_ratio=0.05)
    keep = (y == 0) | (np.arange(4000) < 1000)  # minority only in warm-up
    result = run(X[keep], y[keep], Config(n_members=3), warmup_batches=1)
    assert np.isnan(result.gmean).all()  # undefined, not 0 or 1
    assert np.isnan(result.recalls[:, 1]).all()


@pytest.fixture
def training_sets(monkeypatch):
    """Collects what each member is actually trained on, after oversampling."""
    collected = []

    def spy(*args):
        collected.append(random_oversample(*args))
        return collected[-1]

    monkeypatch.setattr("bd24.core.ensemble.random_oversample", spy)
    return collected


@pytest.mark.parametrize("n_minority", [0, 1, 3])
def test_batches_with_few_minority_rows_still_train_on_balanced_data(training_sets, n_minority):
    X, y = make_stream(4000, minority_ratio=0.1)
    first, rest = slice(0, 1000), np.arange(1000, 4000)
    batch = np.concatenate([rest[y[rest] == 0][:900], rest[y[rest] == 1][:n_minority]])
    p = Pipeline(Config(n_members=2))
    p.warm_up(X[first], y[first])
    training_sets.clear()
    p.process(X[batch], y[batch])

    # with no minority row in the batch, the latest 100 seen earlier are reused
    old = X[first][y[first] == 1][-100:]
    allowed = X[batch][y[batch] == 1] if n_minority else old
    assert len(training_sets) == 2
    for X_train, y_train in training_sets:
        assert np.bincount(y_train).tolist() == [900, 900]
        assert set(X_train[y_train == 1, 0]) <= set(allowed[:, 0])


def test_minority_never_seen_trains_on_majority_only(training_sets):
    X, y = make_stream(1000, minority_ratio=0.05)
    p = Pipeline(Config(n_members=2))
    p.warm_up(X[y == 0], y[y == 0])
    assert all((y_train == 0).all() for _, y_train in training_sets)
    assert (p.process(X[y == 0], y[y == 0]).predictions == 0).all()


def test_single_sgd_baseline_and_agreement_log():
    X, y = make_stream(4000, minority_ratio=0.05)
    single = run(X, y, Config(**SINGLE_SGD), warmup_batches=2)
    assert np.isnan(single.agreement).all()
    ensemble = run(X, y, Config(), warmup_batches=2)
    assert ((ensemble.agreement > 0.5) & (ensemble.agreement <= 1)).all()
    assert len(ensemble.agreement) == 2


def test_predict_changes_no_state():
    X, y = make_stream(3000, minority_ratio=0.05)
    a, b = Pipeline(Config(n_members=2)), Pipeline(Config(n_members=2))
    for p in (a, b):
        p.warm_up(X[:1000], y[:1000])
    looked_ahead = a.predict(X[1000:2000])
    results = [p.process(X[1000:2000], y[1000:2000]) for p in (a, b)]
    assert np.array_equal(looked_ahead, results[0].predictions)
    assert np.array_equal(a.predict(X[2000:]), b.predict(X[2000:]))


def test_misuse_is_rejected():
    X, y = make_stream(1000)
    with pytest.raises(RuntimeError):
        Pipeline(Config()).process(X, y)
    with pytest.raises(ValueError):
        run(X, y, Config(), batch_size=500, warmup_batches=2)
    with pytest.raises(ValueError):
        Config(voting="majority")
    with pytest.raises(ValueError):
        Config(feature_fraction=0)


def test_every_processed_batch_is_logged():
    X, y = make_stream(4000, minority_ratio=0.05)
    p = Pipeline(Config(n_members=3))
    p.warm_up(X[:1000], y[:1000])
    agreements = [p.process(X[i : i + 1000], y[i : i + 1000]).agreement for i in (1000, 2000, 3000)]
    assert [b["row"] for b in p.batches] == [1000, 2000, 3000]
    assert [b["agreement"] for b in p.batches] == agreements
    assert all(b["seconds"] > 0 for b in p.batches)
