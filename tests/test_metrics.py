import math

import numpy as np
import pytest

from bd24.core.metrics import PrequentialMetrics
from bd24.eval.recovery import Recovery, gmean_lost, recovery_time


def test_gmean_without_fading_matches_hand_computation():
    m = PrequentialMetrics(fading=1)
    # class 0: 3 of 4 right, class 1: 1 of 2 right
    m.update([0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0])
    assert m.recalls == [0.75, 0.5]
    assert m.gmean == pytest.approx(math.sqrt(0.375))


def test_fading_matches_hand_computation():
    m = PrequentialMetrics(fading=0.5)
    # class 1 hit then miss: hits 1 -> 0.5, seen 1 -> 1.5
    m.update([1, 1], [1, 0])
    assert m.recalls[1] == pytest.approx(1 / 3)


def test_majority_samples_do_not_fade_the_minority():
    m = PrequentialMetrics(fading=0.9)
    m.update([1, 1], [1, 0])
    before = m.recalls[1]
    m.update([0] * 1000, [0] * 1000)
    assert m.recalls[1] == before


def test_gmean_is_nan_until_all_classes_seen():
    trace = PrequentialMetrics().update([0, 0, 1], [0, 0, 1])
    assert np.isnan(trace[:2]).all()
    assert trace[2] == 1


def test_always_predicting_majority_scores_zero():
    m = PrequentialMetrics()
    m.update([0] * 99 + [1], [0] * 100)
    assert m.gmean == 0


def test_result_does_not_depend_on_batch_size():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 500), rng.integers(0, 3, 500)
    whole = PrequentialMetrics(3).update(y, p)
    m = PrequentialMetrics(3)
    parts = [m.update(y[i : i + 70], p[i : i + 70]) for i in range(0, 500, 70)]
    np.testing.assert_array_equal(whole, np.concatenate(parts))


@pytest.mark.parametrize("y, p", [([0, 2], [0, 0]), ([-1], [0]), ([0, 1], [0])])
def test_bad_input_is_rejected(y, p):
    with pytest.raises(ValueError):
        PrequentialMetrics(2).update(y, p)


def recover(*parts, start=10, **kwargs):
    gmean = np.concatenate([np.full(n, value) for value, n in parts])
    return recovery_time(gmean, start, **{"baseline_window": 10, "hold": 5, **kwargs})


def test_recovery_counts_from_drift_start():
    # stays high for 3 records (metric lag), low for 7, then recovers
    assert recover((1.0, 13), (0.5, 7), (1.0, 10)) == Recovery("recovered", 10)


def test_short_bounce_is_not_recovery():
    assert recover((1.0, 10), (0.5, 5), (1.0, 4), (0.5, 3), (1.0, 5)) == Recovery("recovered", 12)


def test_no_drop_and_not_recovered():
    assert recover((1.0, 10), (0.96, 20)) == Recovery("no_drop", 0)
    assert recover((1.0, 10), (0.5, 20)) == Recovery("not_recovered", None)
    assert recover((1.0, 10), (0.5, 20), (1.0, 4)) == Recovery("not_recovered", None)


def test_recovery_ignores_records_after_next_drift():
    assert recover((1.0, 10), (0.5, 10), (1.0, 10), end=22) == Recovery("not_recovered", None)


@pytest.mark.parametrize("value", [0.0, math.nan])
def test_no_baseline_is_not_reported_as_recovery(value):
    assert recover((value, 10), (0.5, 20)) == Recovery("no_baseline", None)


def test_gmean_lost_matches_hand_computation():
    gmean = [0.8] * 4 + [0.5, 0.7, 0.9, 0.0]
    # 0.3 + 0.1, nothing for the record above the baseline, last record outside
    assert gmean_lost(gmean, start=4, rows=3, baseline_window=4) == pytest.approx(0.4)
    assert math.isnan(gmean_lost([math.nan, 0.5, 0.5], start=1, rows=2))
    with pytest.raises(ValueError):
        gmean_lost(gmean, start=4, rows=5)
