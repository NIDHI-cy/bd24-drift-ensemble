import numpy as np
import pytest

from bd24.core.pipeline import METHODS, Config, Pipeline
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


def test_misuse_is_rejected():
    X, y = make_stream(1000)
    with pytest.raises(RuntimeError):
        Pipeline(Config()).process(X, y)
    with pytest.raises(ValueError):
        run(X, y, Config(), batch_size=500, warmup_batches=2)
    with pytest.raises(ValueError):
        Config(voting="majority")
