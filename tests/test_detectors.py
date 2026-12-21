import pickle

import numpy as np
import pytest

from bd24.core.detectors import Alarm, ErrorDetectors, RatioDetector
from bd24.eval.detection import Recording, judge

PARAMS = {
    "adwin": ({}, {"clock": 1}),
    "page_hinkley": ({}, {"threshold": 10}),
}
BOTH = pytest.mark.parametrize("detector", PARAMS)


def stream(*parts, seed=0, minority_every=10):
    """Rows, labels and predictions; parts are (minority error rate, minority records)."""
    rng = np.random.default_rng(seed)
    errors = np.concatenate([rng.random(n) < rate for rate, n in parts])
    y = np.zeros(len(errors) * minority_every, dtype=int)
    y[minority_every - 1 :: minority_every] = 1
    p = y.copy()
    p[y == 1] ^= errors
    return np.arange(len(y)), y, p


def detect(detector, data, **kwargs):
    return ErrorDetectors(detector, PARAMS[detector], **kwargs).update(*data)


@BOTH
def test_rising_error_raises_one_alarm_with_its_details(detector):
    rows, y, p = stream((0.1, 300), (0.7, 100))
    (alarm,) = detect(detector, (rows, y, p), cooldown=1000)
    assert (alarm.detector, alarm.kind, alarm.label) == (detector, "error", 1)
    assert 3000 < alarm.row < 3500
    assert alarm.class_count == (y[: alarm.row + 1] == 1).sum()
    assert abs(alarm.change_row - 3000) <= 100  # within 10 minority records
    assert y[alarm.change_row] == 1
    assert alarm.level_before < 0.2 < 0.5 < alarm.level_after


@BOTH
def test_falling_or_steady_error_raises_no_alarm(detector):
    assert detect(detector, stream((0.7, 300), (0.1, 300))) == []
    assert detect(detector, stream((0.1, 600))) == []


def test_adwin_does_see_the_fall_it_ignores():
    """Guards the test above: river itself reports the falling change."""
    from river.drift import ADWIN

    rows, y, p = stream((0.7, 300), (0.1, 300))
    adwin, seen = ADWIN(clock=1), False
    for error in (y != p)[y == 1]:
        adwin.update(int(error))
        seen |= adwin.drift_detected
    assert seen


@BOTH
def test_rise_after_an_improvement_is_still_detected(detector):
    alarms = detect(detector, stream((0.6, 200), (0.1, 300), (0.7, 100)))
    assert alarms and alarms[0].row >= 5000


@BOTH
def test_majority_errors_are_watched_separately(detector):
    rows, y, p = stream((0.0, 400))
    p[(rows >= 2000) & (y == 0)] = 1  # only the majority goes wrong
    alarms = detect(detector, (rows, y, p), cooldown=1000)
    assert [a.label for a in alarms] == [0]


def test_unwatched_class_never_alarms():
    data = stream((0.1, 300), (0.9, 200))
    assert ErrorDetectors("adwin", ({}, None)).update(*data) == []


@BOTH
def test_duplicated_records_are_rejected(detector):
    rows, y, p = stream((0.1, 20))
    oversampled = np.sort(np.concatenate([np.arange(200), np.full(50, 199)]))
    detectors = ErrorDetectors(detector, PARAMS[detector])
    with pytest.raises(ValueError):
        detectors.update(rows[oversampled], y[oversampled], p[oversampled])
    detectors.update(rows, y, p)
    with pytest.raises(ValueError):  # the same batch twice
        detectors.update(rows, y, p)


@BOTH
def test_cooldown_counts_minority_records_and_state_is_reset(detector):
    data = stream((0.1, 300), (0.9, 100), (0.1, 300), (0.9, 100))
    y = data[1]
    first = detect(detector, data, cooldown=100_000)
    assert len(first) == 1
    alarms = detect(detector, data, cooldown=150)
    assert len(alarms) == 2  # the reset detector finds the second rise
    waited = (y[alarms[0].row + 1 : alarms[1].change_row] == 1).sum()
    assert waited >= 150
    assert alarms[1].row >= 7000


@BOTH
def test_result_does_not_depend_on_batch_size(detector):
    data = stream((0.1, 300), (0.7, 100), (0.1, 200), (0.8, 100))
    whole = detect(detector, data)
    detectors = ErrorDetectors(detector, PARAMS[detector])
    parts = []
    for i in range(0, len(data[0]), 130):
        parts += detectors.update(*(a[i : i + 130] for a in data))
    assert whole and parts == whole


@BOTH
@pytest.mark.parametrize("cut", [2500, 3250, 4100])  # before, near and after the alarm
def test_pickled_detectors_behave_identically(detector, cut):
    data = stream((0.1, 300), (0.7, 100), (0.1, 200), (0.8, 100))
    original = ErrorDetectors(detector, PARAMS[detector])
    ratio = RatioDetector()
    original.update(*(a[:cut] for a in data))
    ratio.update(data[0][:cut], data[1][:cut])
    copy, ratio_copy = pickle.loads(pickle.dumps((original, ratio)))
    rest = [a[cut:] for a in data]
    alarms = original.update(*rest)
    assert alarms and copy.update(*rest) == alarms
    assert ratio_copy.update(*rest[:2]) == ratio.update(*rest[:2])


@pytest.mark.parametrize("before, after", [(0.01, 0.05), (0.05, 0.01)])
def test_ratio_detector_sees_both_directions(before, after):
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.random(20_000) < before, rng.random(20_000) < after]).astype(int)
    alarms = RatioDetector().update(np.arange(40_000), y)
    assert alarms and {a.kind for a in alarms} == {"ratio"}
    assert alarms[0].row >= 20_000
    assert abs(alarms[0].change_row - 20_000) < 1000
    assert alarms[0].level_before == pytest.approx(before, rel=0.3)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        ErrorDetectors("ddm", ({}, {}))
    with pytest.raises(ValueError):
        ErrorDetectors("adwin", ({}, {}), cooldown=-1)


def alarm_at(row, change_row):
    return Alarm("adwin", "error", 1, row, 0, change_row, 0.1, 0.5)


def test_scoring_of_alarms_matches_hand_computation():
    # every 10th record is a minority record; drift at 1000, complete at 1500
    rows = np.arange(4000)
    y = (rows % 10 == 9).astype(int)
    rec = Recording(0.1, 0, "gradual", "mild", rows, y, y, 1000, 1500, "recovered", 300, 30)
    # detection window ends at the 100th minority record after 1500: row 2499
    alarms = [alarm_at(500, 400), alarm_at(1249, 1100), alarm_at(2400, 2300), alarm_at(2500, 2400)]
    result = judge(rec, alarms)
    assert result["detected"] and result["false_alarms"] == 2
    assert (result["delay_rows"], result["delay_minority"]) == (249, 25)
    assert result["change_error_minority"] == 10
    assert not result["late"]
    assert judge(rec, [alarm_at(1400, 900)])["late"]
    assert judge(rec, [alarm_at(1400, 900)])["change_error_minority"] == -10
    assert judge(rec, [])["detected"] is False
