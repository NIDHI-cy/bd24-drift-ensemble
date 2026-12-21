"""Drift detection on per-class errors and on the minority ratio.

Both detectors come from river 0.22. Its defaults are:
ADWIN         delta=0.002, clock=32, max_buckets=5, min_window_length=5, grace_period=10
Page-Hinkley  min_instances=30, delta=0.005, threshold=50, alpha=0.9999, mode="both"

ADWIN and Page-Hinkley only raise the alarm. When the change happened is estimated
by a separate split method, `_records_since_change`, which is ours, not river's.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from river.drift import ADWIN, PageHinkley
from scipy.special import xlogy


# (majority, minority) settings, chosen on tuning seeds 0-7 for the most detection
# above chance with at most about 1 false alarm per 60,000 rows in total. The
# majority was tuned on both-class drift, the minority on minority-only drift.
#
# ADWIN's deltas are tuned sensitivities WITHOUT any formal guarantee. A delta of
# 0.8 does not bound the false alarm rate, and majority errors are correlated
# within a batch, which ADWIN's theory excludes. Only measured rates count.
DETECTOR_PARAMS = {
    "adwin": ({"delta": 1e-16}, {"clock": 1, "delta": 0.8}),
    "page_hinkley": ({"threshold": 150}, {"threshold": 5, "delta": 0.1}),
}


@dataclass(frozen=True)
class Alarm:
    detector: str  # "adwin" or "page_hinkley"
    kind: str  # "error" may trigger replacement; "ratio" is only ever logged
    label: int  # true class whose errors rose, or the minority class for "ratio"
    row: int  # stream row that raised the alarm
    class_count: int  # records of this class seen so far (all records for "ratio")
    change_row: int  # first row estimated to belong to the new concept
    level_before: float  # mean error (or minority ratio) before the change ...
    level_after: float  # ... and from the change to the alarm


class _Adwin:
    def __init__(self, **params):
        self._adwin = ADWIN(**params)

    def update(self, value: float) -> int:
        """1 if the mean rose, -1 if it fell, 0 if no change was detected.

        river also reports falls, and drops the older data either way, so the
        direction is read from the window mean before and after the cut.
        """
        before = self._adwin.estimation
        self._adwin.update(value)
        if not self._adwin.drift_detected:
            return 0
        return 1 if self._adwin.estimation > before else -1


def _records_since_change(values: np.ndarray, direction: int) -> int:
    """Length of the new concept: the most likely single change in `values`.

    Fits two constant error rates and picks the split with the highest
    likelihood, among splits where the rate changes in the alarm's direction.

    Used for both detectors, because their own estimates reach back too far.
    ADWIN's window is cut only until its halves no longer differ significantly.
    Page-Hinkley's usual estimate, the minimum of its cumulative sum, can lie
    long before the change, as the sum wanders while nothing happens.
    """
    size = np.arange(1, len(values))  # records before the split
    ones = np.cumsum(values)[:-1]
    size_after, ones_after = len(values) - size, values.sum() - ones
    fit = _log_likelihood(ones, size) + _log_likelihood(ones_after, size_after)
    wrong_way = direction * (ones_after / size_after - ones / size) <= 0
    fit[wrong_way] = -np.inf
    return len(values) - 1 - int(np.argmax(fit))


def _log_likelihood(ones, size):
    p = ones / size
    return xlogy(ones, p) + xlogy(size - ones, 1 - p)


class _PageHinkley:
    def __init__(self, **params):
        self._ph = PageHinkley(mode="up", **params)

    def update(self, value: float) -> int:
        """1 if the mean rose, otherwise 0; mode="up" never reports a fall."""
        self._ph.update(value)
        return int(self._ph.drift_detected)


_STATISTICS = {"adwin": _Adwin, "page_hinkley": _PageHinkley}


class _Monitor:
    """One statistic on one 0/1 signal, with the rows needed to date a change."""

    def __init__(self, detector: str, params: dict, kind: str, label: int, history: int):
        if detector not in _STATISTICS:
            raise ValueError(f"unknown detector {detector!r}, expected one of {tuple(_STATISTICS)}")
        self.detector = detector
        self.params = dict(params)
        self.kind = kind
        self.label = label
        self.count = 0
        self._rows = deque(maxlen=history)
        self._values = deque(maxlen=history)
        self.reset()

    def reset(self) -> None:
        self._statistic = _STATISTICS[self.detector](**self.params)
        self._rows.clear()
        self._values.clear()

    def update(self, row: int, value: int) -> Alarm | None:
        self.count += 1
        self._rows.append(row)
        self._values.append(value)
        direction = self._statistic.update(value)
        if direction == 0:
            return None
        if direction < 0 and self.kind == "error":
            self.reset()  # improvement: start again from the better level
            return None

        values = np.array(self._values, dtype=float)
        since = _records_since_change(values, direction)
        before, after = values[:-since], values[-since:]
        alarm = Alarm(
            detector=self.detector,
            kind=self.kind,
            label=self.label,
            row=row,
            class_count=self.count,
            change_row=self._rows[-since],
            level_before=float(before.mean()),
            level_after=float(after.mean()),
        )
        self.reset()
        return alarm


class ErrorDetectors:
    """One detector per true class, fed with the ensemble's 0/1 errors on it.

    `params` holds one dict of river parameters per class; None leaves a class
    unwatched. Only rising errors raise an alarm.

    An alarm resets every class detector, and all of them then ignore the
    stream for `cooldown` minority records. They restart from the level reached
    by then, rather than treating the disturbed period as normal.
    """

    def __init__(
        self,
        detector: str,
        params: tuple[dict | None, ...],
        minority_label: int = 1,
        cooldown: int = 30,
        history: int = 5000,
    ):
        if cooldown < 0:
            raise ValueError("cooldown must not be negative")
        self.minority_label = minority_label
        self.cooldown = cooldown
        self._cooldown_left = 0
        self._last_row = -1
        self._monitors = [
            None if p is None else _Monitor(detector, p, "error", label, history)
            for label, p in enumerate(params)
        ]

    def update(self, rows: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> list[Alarm]:
        """Feed records one by one, in stream order. Never pass oversampled data."""
        self._last_row = _check_rows(rows, self._last_row)
        alarms = []
        errors = (y_true != y_pred).astype(int).tolist()
        for row, label, error in zip(rows.tolist(), y_true.tolist(), errors):
            monitor = self._monitors[label]
            if self._cooldown_left:
                self._cooldown_left -= label == self.minority_label
                if monitor:
                    monitor.count += 1
                continue
            alarm = monitor.update(row, error) if monitor else None
            if alarm:
                alarms.append(alarm)
                self._cooldown_left = self.cooldown
                for m in self._monitors:
                    if m:
                        m.reset()
        return alarms


class RatioDetector:
    """ADWIN on "is this a minority record?", in both directions.

    Its alarms are for logging (and for the oversampling rate in variant G).
    They have kind "ratio" and must never replace members.
    """

    def __init__(self, minority_label: int = 1, history: int = 50_000, **params):
        self.minority_label = minority_label
        self._last_row = -1
        self._monitor = _Monitor("adwin", params, "ratio", minority_label, history)

    def update(self, rows: np.ndarray, y_true: np.ndarray) -> list[Alarm]:
        self._last_row = _check_rows(rows, self._last_row)
        is_minority = (y_true == self.minority_label).astype(int).tolist()
        alarms = (self._monitor.update(r, v) for r, v in zip(rows.tolist(), is_minority))
        return [a for a in alarms if a]


def _check_rows(rows: np.ndarray, last_row: int) -> int:
    """Rows must strictly increase, which rules out oversampled duplicates."""
    if len(rows) == 0:
        return last_row
    if rows[0] <= last_row or (np.diff(rows) <= 0).any():
        raise ValueError("rows must be strictly increasing: feed original records only, once")
    return int(rows[-1])
