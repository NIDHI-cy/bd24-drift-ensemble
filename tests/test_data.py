import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from bd24.core.metrics import PrequentialMetrics
from bd24.data.drift import DriftEvent, inject_drift, load_drift_log, save_drift_log
from bd24.data.synthetic import make_stream


def test_stream_has_exact_ratio_and_is_repeatable():
    X, y = make_stream(1000, minority_ratio=0.05, seed=3)
    X2, y2 = make_stream(1000, minority_ratio=0.05, seed=3)
    assert X.shape == (1000, 8)
    assert y.sum() == 50
    assert np.array_equal(X, X2) and np.array_equal(y, y2)
    assert not np.array_equal(X, make_stream(1000, minority_ratio=0.05, seed=4)[0])


def test_abrupt_drift_rotates_only_chosen_columns_after_start():
    X = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8]])
    original = X.copy()
    out, _, log = inject_drift(X, np.array([0, 1, 0]), [DriftEvent("abrupt", 1, features=(0, 1, 3))])
    assert out.tolist() == [[1, 2, 3, 4], [2, 4, 3, 1], [6, 8, 7, 5]]
    assert np.array_equal(X, original)
    assert (log[0].start, log[0].end) == (1, 1)


def test_gradual_drift_ramps_from_old_to_new_concept():
    n = 30_000
    X = np.tile([0, 1], (n, 1))
    event = DriftEvent("gradual", 10_000, 20_000, features=(0, 1))
    out, _, _ = inject_drift(X, np.zeros(n, dtype=int), [event])
    new = out[:, 0] == 1
    assert new[:10_000].mean() == 0
    assert new[10_000:15_000].mean() == pytest.approx(0.25, abs=0.03)
    assert new[15_000:20_000].mean() == pytest.approx(0.75, abs=0.03)
    assert new[20_000:].mean() == 1


@pytest.mark.parametrize("ratio", [0.01, 0.3])
def test_imbalance_shift_changes_ratio_only_after_start(ratio):
    X, y = make_stream(20_000, minority_ratio=0.1)
    X2, y2, log = inject_drift(X, y, [DriftEvent("imbalance", 8000, minority_ratio=ratio)])
    assert np.array_equal(X2[:8000], X[:8000]) and np.array_equal(y2[:8000], y[:8000])
    assert y2[8000:].mean() == pytest.approx(ratio, abs=0.001)
    assert log[0].start == 8000


def test_log_positions_follow_dropped_rows():
    n = 1000
    X = np.column_stack([np.zeros(n), np.ones(n)])
    y = np.tile([0, 1], n // 2)
    events = [
        DriftEvent("abrupt", 600, features=(0, 1)),
        DriftEvent("imbalance", 200, minority_ratio=0.1),
    ]
    out, _, log = inject_drift(X, y, events)
    assert [e.kind for e in log] == ["imbalance", "abrupt"]
    assert log[1].start < 600
    # the logged position is exactly the first drifted row
    assert log[1].start == np.argmax(out[:, 0] == 1)


def test_consecutive_imbalance_shifts_do_not_overlap():
    X, y = make_stream(30_000, minority_ratio=0.1)
    events = [
        DriftEvent("imbalance", 10_000, minority_ratio=0.02),
        DriftEvent("imbalance", 20_000, minority_ratio=0.2),
    ]
    _, y2, log = inject_drift(X, y, events)
    a, b = log[0].start, log[1].start
    assert y2[a:b].mean() == pytest.approx(0.02, abs=0.001)
    assert y2[b:].mean() == pytest.approx(0.2, abs=0.001)


def test_feature_drift_actually_hurts_a_trained_model():
    X, y = make_stream(20_000)
    X, y, log = inject_drift(X, y, [DriftEvent("abrupt", 10_000, features=(0, 1, 2, 3))])
    t = log[0].start
    model = LogisticRegression(class_weight="balanced").fit(X[:5000], y[:5000])
    before, after = PrequentialMetrics(fading=1), PrequentialMetrics(fading=1)
    before.update(y[5000:t], model.predict(X[5000:t]))
    after.update(y[t:], model.predict(X[t:]))
    assert before.gmean > 0.9
    assert after.gmean < 0.7


def test_shift_moves_both_classes_after_start():
    X, y = make_stream(1000, minority_ratio=0.1)
    event = DriftEvent("abrupt", 400, features=(0, 1), shift=(0.5, 0, -2))
    plain, _, _ = inject_drift(X, y, [DriftEvent("abrupt", 400, features=(0, 1))])
    out, _, _ = inject_drift(X, y, [event])
    assert np.array_equal(out[:400], X[:400])
    for label in (0, 1):
        moved = (out - plain)[400:][y[400:] == label]
        np.testing.assert_allclose(moved.mean(axis=0), [0.5, 0, -2, 0, 0, 0, 0, 0], atol=1e-12)


def test_drift_log_round_trip(tmp_path):
    log = [
        DriftEvent("gradual", 5, 9, features=(0, 2), shift=(1, 0.5)),
        DriftEvent("imbalance", 12, minority_ratio=0.1),
    ]
    save_drift_log(log, tmp_path / "drift_log.json")
    assert load_drift_log(tmp_path / "drift_log.json") == log


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kind="sudden", start=1),
        dict(kind="gradual", start=5, features=(0, 1)),
        dict(kind="abrupt", start=5, features=(0,)),
        dict(kind="abrupt", start=5, features=(0, 0)),
        dict(kind="imbalance", start=5),
        dict(kind="imbalance", start=5, minority_ratio=0.1, shift=(1,)),
    ],
)
def test_invalid_events_are_rejected(kwargs):
    with pytest.raises(ValueError):
        DriftEvent(**kwargs)


def test_event_outside_stream_is_rejected():
    X, y = make_stream(100)
    with pytest.raises(ValueError):
        inject_drift(X, y, [DriftEvent("abrupt", 100, features=(0, 1))])
