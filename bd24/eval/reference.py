"""True-change-point reference (variant F). For evaluation only.

It stands in for the detectors and reads the true drift from the drift log.
Nothing in bd24/core may import it, so the real method cannot use true positions.
"""

import numpy as np

from bd24.core.detectors import Alarm
from bd24.data.drift import DriftEvent


class TrueChangeTrigger:
    """Alarm once `wait` minority records of the new concept have been seen.

    The alarm carries the true change point. This is a reference, not an upper
    bound: a detector can fire sooner, and replacing later may work better.
    """

    def __init__(self, drift_log: list[DriftEvent], wait: int = 10, minority_label: int = 1):
        self._changes = sorted(event.start for event in drift_log)
        self.wait = wait
        self.minority_label = minority_label
        self._seen = 0

    def update(self, rows: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> list[Alarm]:
        alarms = []
        for row in rows[y_true == self.minority_label].tolist():
            if self._changes and row >= self._changes[0]:
                self._seen += 1
                if self._seen == self.wait:
                    change = self._changes.pop(0)
                    self._seen = 0
                    nan = float("nan")
                    alarms.append(
                        Alarm("true_change", "error", self.minority_label, row, self.wait, change, nan, nan)
                    )
        return alarms
