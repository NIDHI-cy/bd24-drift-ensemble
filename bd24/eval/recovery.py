"""Recovery time after a known drift."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Recovery:
    """`records` is None unless the status is "recovered" or "no_drop".

    recovered      G-mean fell below the target, then came back and held
    no_drop        G-mean never fell below the target (records = 0)
    not_recovered  G-mean fell and did not come back before the segment ended
    no_baseline    G-mean was 0 or undefined before the drift: nothing to recover to
    """

    status: str
    records: int | None


def recovery_time(
    gmean,
    start: int,
    end: int | None = None,
    baseline_window: int = 1000,
    threshold: float = 0.95,
    hold: int = 500,
) -> Recovery:
    """Records from drift `start` until G-mean is back at the target and holds.

    The target is `threshold` times the mean G-mean over the `baseline_window`
    records before the drift. "Holds" means `hold` consecutive records at or
    above it. Pass the next drift's start as `end` so drifts are not mixed.

    The G-mean must first fall below the target: a faded metric stays high for
    a while after a drift, and counting that as recovery would report 0.
    """
    gmean = np.asarray(gmean, dtype=float)
    end = len(gmean) if end is None else end
    if not 0 < start < end <= len(gmean):
        raise ValueError("need 0 < start < end <= len(gmean)")
    if hold < 1 or baseline_window < 1:
        raise ValueError("hold and baseline_window must be at least 1")

    before = gmean[max(0, start - baseline_window) : start]
    before = before[~np.isnan(before)]
    if len(before) == 0 or before.mean() == 0:
        return Recovery("no_baseline", None)

    good = gmean[start:end] >= threshold * before.mean()
    if good.all():
        return Recovery("no_drop", 0)

    run = 0
    for i in range(int(np.argmin(good)), len(good)):  # argmin = first False
        run = run + 1 if good[i] else 0
        if run == hold:
            return Recovery("recovered", i - hold + 1)
    return Recovery("not_recovered", None)


def gmean_lost(gmean, start: int, rows: int, baseline_window: int = 1000) -> float:
    """Total G-mean lost in the `rows` records from drift `start`.

    The sum of (pre-drift mean - G-mean), counting only records below the
    pre-drift mean. Unlike recovery time it also measures how deep the drop is,
    which matters for gradual drift. NaN if there is no pre-drift G-mean.
    """
    gmean = np.asarray(gmean, dtype=float)
    if rows < 1 or baseline_window < 1 or not 0 < start <= len(gmean) - rows:
        raise ValueError("need baseline_window >= 1 and `rows` >= 1 records from start")
    before = gmean[max(0, start - baseline_window) : start]
    before = before[~np.isnan(before)]
    if len(before) == 0:
        return float("nan")
    return float(np.maximum(before.mean() - gmean[start : start + rows], 0).sum())
