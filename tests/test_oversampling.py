import numpy as np
import pytest

from bd24.core.oversampling import RecentRows, random_oversample


def oversample(X, y, recent=None, **kwargs):
    recent = recent or RecentRows(kwargs.get("n_classes", 2))
    return random_oversample(X, y, np.random.default_rng(0), recent, **kwargs)


X = np.arange(10).reshape(-1, 1)
Y = np.array([0] * 8 + [1] * 2)


@pytest.mark.parametrize("ratio, expected", [(1.0, [8, 8]), (0.5, [8, 4]), (0.1, [8, 2])])
def test_reaches_target_ratio_using_only_real_rows(ratio, expected):
    X2, y2 = oversample(X, Y, ratio=ratio)
    assert np.bincount(y2).tolist() == expected
    assert np.array_equal(X2[:10], X) and np.array_equal(y2[:10], Y)
    assert set(X2[y2 == 1, 0]) <= {8, 9}


def test_every_rare_class_is_raised():
    y = np.array([0] * 6 + [1] * 3 + [2])
    _, y2 = oversample(X, y, n_classes=3)
    assert np.bincount(y2).tolist() == [6, 6, 6]


def test_absent_class_comes_from_recent_rows():
    recent = RecentRows(2)
    recent.add(np.array([[77]]), np.array([1]))
    X2, y2 = oversample(X, np.zeros(10, dtype=int), recent)
    assert np.bincount(y2).tolist() == [10, 10]
    assert (X2[y2 == 1] == 77).all()


def test_class_never_seen_is_skipped():
    X2, y2 = oversample(X, np.zeros(10, dtype=int))
    assert np.array_equal(X2, X) and (y2 == 0).all()


def test_recent_rows_keeps_only_the_latest():
    recent = RecentRows(2, capacity=3)
    recent.add(X[:2], np.array([1, 1]))
    recent.add(X[2:5], np.array([1, 0, 1]))
    assert recent.get(1).ravel().tolist() == [1, 2, 4]
    assert recent.get(0).ravel().tolist() == [3]
