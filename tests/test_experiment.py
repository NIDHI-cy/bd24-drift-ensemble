import numpy as np
import pytest
from scipy import stats

from bd24.eval import final
from bd24.eval.detection import TUNING_SEEDS, VALIDATION_SEEDS
from bd24.eval.experiment import holm, interval, is_hit, paired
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
    "low, high, p, expected",
    [
        (0.01, 0.02, 0.01, "better"),
        (0.001, 0.02, 0.01, "better"),
        (-0.02, -0.01, 0.01, "worse"),
        (0.001, 0.02, 0.06, "inconclusive"),  # no longer significant after Holm
        (-0.001, 0.001, 0.9, "practically equal"),
        (0.001, 0.002, 0.06, "practically equal"),
        (0.001, 0.002, 0.01, "consistent but negligible difference"),
        (-0.01, 0.02, 0.9, "inconclusive"),
        (-0.006, 0.001, 0.2, "inconclusive"),
    ],
)
def test_verdicts_follow_the_analysis_plan(low, high, p, expected):
    assert verdict(low, high, p) == expected


def test_final_seeds_are_new_and_need_confirmation(monkeypatch):
    used = {*TUNING_SEEDS, *VALIDATION_SEEDS, *final.REHEARSAL_SEEDS}
    assert not used & set(final.FINAL_SEEDS) and min(final.FINAL_SEEDS) >= 100
    monkeypatch.setattr("sys.argv", ["final", "run"])
    monkeypatch.setattr(final, "run_all", lambda *a: pytest.fail("the final seeds were run"))
    with pytest.raises(SystemExit):
        final.main()


def test_holm_matches_hand_computation():
    # sorted 0.005, 0.01, 0.03, 0.04 -> times 4, 3, 2, 1 -> kept from decreasing
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]) == [1.0, 1.0]


def test_p_values_come_from_a_paired_t_test():
    a, b = np.array([0.8, 0.7, 0.9, 0.85]), np.array([0.7, 0.72, 0.8, 0.8])
    assert interval(list(a - b))["p"] == pytest.approx(stats.ttest_rel(a, b).pvalue)
    assert interval([0.0, 0.0, 0.0])["p"] == 1.0  # identical variants, not NaN


def test_streams_are_averaged_within_each_seed_first():
    rows = []
    for seed, gain in enumerate([0.1, 0.3]):
        for i, (kind, severity) in enumerate(final.STREAMS):
            level = 0.5 + 0.01 * i
            extra = gain * (i % 2) if kind in ("abrupt", "gradual") else 99  # must be ignored
            for variant, value in (("C", level + extra), ("A", level)):
                rows.append(dict(variant=variant, seed=seed, minority_ratio=0.01, drift=kind,
                                 severity=severity, gmean_after=value))  # fmt: skip
    result = final.across_drifts(rows, "C", "A", 0.01, "gmean_after")
    assert result["differences"] == pytest.approx([0.05, 0.15])  # half the streams gain


def test_families_have_ten_and_six_comparisons():
    assert [2 * len(p) for p in list(final.FAMILIES.values())[:2]] == [10, 6]


def test_final_run_needs_a_clean_commit(monkeypatch, tmp_path):
    class Dirty:
        stdout = " M file.py"

    monkeypatch.setattr(final.subprocess, "run", lambda *a, **k: Dirty)
    with pytest.raises(SystemExit):
        final.record_provenance(tmp_path, rehearsal=False)
