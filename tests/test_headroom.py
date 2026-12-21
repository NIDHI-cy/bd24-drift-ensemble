import numpy as np
import pytest

from bd24.eval.headroom import (
    SEVERITIES,
    concept_cosine,
    minority_until,
    windowed_gmean,
)
from bd24.eval.recovery import Recovery


def test_windowed_gmean_matches_direct_computation():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.1).astype(int)
    p = np.where(rng.random(400) < 0.8, y, 1 - y)
    trace = windowed_gmean(y, p, window=5)
    minority = np.flatnonzero(y == 1)
    for i in range(400):
        seen = minority[minority <= i]
        if len(seen) < 5:
            assert np.isnan(trace[i])
            continue
        yy, pp = y[seen[-5] : i + 1], p[seen[-5] : i + 1]
        expected = np.sqrt((pp[yy == 0] == 0).mean() * (pp[yy == 1] == 1).mean())
        assert trace[i] == pytest.approx(expected)


def test_severity_levels_are_ordered_from_mild_to_severe():
    cosines = [concept_cosine(features) for features in SEVERITIES.values()]
    assert cosines == pytest.approx([0.70, 0.02, -0.88], abs=0.01)


def test_recovery_is_converted_to_minority_records():
    y = np.array([1, 0, 1, 0, 1, 1])
    assert minority_until(y, 1, Recovery("recovered", 4)) == 2  # rows 1 to 4
    assert minority_until(y, 1, Recovery("not_recovered", None)) is None
