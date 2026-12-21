import numpy as np
import pytest
from scipy import stats

from bd24.eval import final
from bd24.eval.detection import TUNING_SEEDS, VALIDATION_SEEDS
from bd24.eval.experiment import is_hit, paired
from bd24.eval.final import verdict
from bd24.eval.recovery import gmean_levels, gmean_lost, recovery_time

NAN = float("nan")


def test_levels_match_hand_computation():
    gmean = [NAN, 0.8, 0.6, 0.2, 0.4, 0.9, 0.1]
    levels = gmean_levels(gmean, start=3, rows=3, baseline_window=2)
    assert levels["before"] == pytest.approx(0.7)
    assert levels["after"] == pytest.approx(0.5)
    assert levels["lowest"] == pytest.approx(0.2)  # the last record is outside the window
    assert levels["overall"] == pytest.approx(0.5)


def test_primary_metric_ignores_the_pre_drift_level():
    high, low = [0.9] * 10 + [0.6] * 10, [0.7] * 10 + [0.6] * 10
    after = [gmean_levels(g, 10, 10, 10)["after"] for g in (high, low)]
    assert after[0] == after[1]
    assert gmean_lost(high, 10, 10, 10) > gmean_lost(low, 10, 10, 10)  # the old bias
    lost = [gmean_lost(g, 10, 10, 10, baseline=0.9) for g in (high, low)]
    assert lost[0] == pytest.approx(lost[1])


def test_recovery_can_use_a_shared_baseline():
    gmean = [0.5] * 10 + [0.3] * 5 + [0.6] * 20
    assert recovery_time(gmean, 10, baseline_window=10, hold=5).records == 5
    shared = recovery_time(gmean, 10, baseline_window=10, hold=5, baseline=0.9)
    assert shared.status == "not_recovered"


def test_paired_differences_use_common_seeds():
    def row(variant, seed, value):
        return dict(variant=variant, seed=seed, m=value, minority_ratio=0.01, drift="none", severity="-")

    rows = [row("X", s, v) for s, v in enumerate([3.0, 5.0, 4.0, 9.0])]
    rows += [row("Y", s, v) for s, v in enumerate([1.0, 6.0, 1.0, None])]
    p = paired(rows, "X", "Y", (0.01, "none", "-"), "m")
    assert p["differences"] == [2.0, -1.0, 3.0]
    assert (p["n"], p["higher"], p["lower"]) == (3, 2, 1)
    low, high = stats.t.interval(0.95, 2, loc=np.mean([2, -1, 3]), scale=stats.sem([2, -1, 3]))
    assert (p["low"], p["high"]) == pytest.approx((low, high))


def test_only_alarms_soon_after_a_drift_are_hits():
    record = dict(drift="abrupt", start=50, end=50, minority_rows=np.arange(0, 1000, 5))
    limit = 50 + 5 * 99  # the 100th minority record of the new concept
    assert not is_hit(record, 49)
    assert is_hit(record, 50) and is_hit(record, limit)
    assert not is_hit(record, limit + 1)
    assert not is_hit(record | dict(drift="none"), 60)


@pytest.mark.parametrize(
    "low, high, expected",
    [
        (0.01, 0.02, "better"),
        (-0.02, -0.01, "worse"),
        (-0.001, 0.001, "practically equal"),
        (0.001, 0.002, "better, practically equal"),
        (-0.01, 0.02, "inconclusive"),
        (-0.006, 0.001, "inconclusive"),
    ],
)
def test_verdicts_follow_the_analysis_plan(low, high, expected):
    assert verdict(low, high) == expected


def test_final_seeds_are_new_and_need_confirmation(monkeypatch):
    used = {*TUNING_SEEDS, *VALIDATION_SEEDS, *final.REHEARSAL_SEEDS}
    assert not used & set(final.FINAL_SEEDS) and min(final.FINAL_SEEDS) >= 100
    monkeypatch.setattr("sys.argv", ["final", "run"])
    monkeypatch.setattr(final, "run_all", lambda *a: pytest.fail("the final seeds were run"))
    with pytest.raises(SystemExit):
        final.main()
