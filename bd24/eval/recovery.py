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
    baseline: float | None = None,
) -> Recovery:
    """Records from drift `start` until G-mean is back at the target and holds.

    The target is `threshold` times the mean G-mean over the `baseline_window`
    records before the drift. "Holds" means `hold` consecutive records at or
    above it. Pass the next drift's start as `end` so drifts are not mixed.

    Pass one shared `baseline` when comparing methods: against its own pre-drift
    mean, a method that starts lower has an easier target.

    The G-mean must first fall below the target: a faded metric stays high for
    a while after a drift, and counting that as recovery would report 0.
    """
    gmean = np.asarray(gmean, dtype=float)
    end = len(gmean) if end is None else end
    if not 0 < start < end <= len(gmean):
        raise ValueError("need 0 < start < end <= len(gmean)")
    if hold < 1 or baseline_window < 1:
        raise ValueError("hold and baseline_window must be at least 1")

    if baseline is None:
        baseline = _mean_before(gmean, start, baseline_window)
    if not baseline > 0:  # 0 or NaN
        return Recovery("no_baseline", None)

    good = gmean[start:end] >= threshold * baseline
    if good.all():
        return Recovery("no_drop", 0)

    run = 0
    for i in range(int(np.argmin(good)), len(good)):  # argmin = first False
        run = run + 1 if good[i] else 0
        if run == hold:
            return Recovery("recovered", i - hold + 1)
    return Recovery("not_recovered", None)


def _mean_before(gmean: np.ndarray, start: int, window: int) -> float:
    before = gmean[max(0, start - window) : start]
    before = before[~np.isnan(before)]
    return float(before.mean()) if len(before) else float("nan")


def gmean_lost(
    gmean, start: int, rows: int, baseline_window: int = 1000, baseline: float | None = None
) -> float:
    """Total G-mean lost in the `rows` records from drift `start`.

    The sum of (pre-drift mean - G-mean), counting only records below the
    pre-drift mean. Unlike recovery time it also measures how deep the drop is,
    which matters for gradual drift. NaN if there is no pre-drift G-mean.
    Pass one shared `baseline` when comparing methods, as in recovery_time.
    """
    gmean = np.asarray(gmean, dtype=float)
    if rows < 1 or baseline_window < 1 or not 0 < start <= len(gmean) - rows:
        raise ValueError("need baseline_window >= 1 and `rows` >= 1 records from start")
    if baseline is None:
        baseline = _mean_before(gmean, start, baseline_window)
    return float(np.maximum(baseline - gmean[start : start + rows], 0).sum())


def gmean_levels(gmean, start: int, rows: int, baseline_window: int = 1000) -> dict[str, float]:
    """Raw G-mean levels around a drift. No level depends on another one.

    after    mean over the `rows` records from the drift: the primary metric
    before   mean over the `baseline_window` records before the drift
    lowest   minimum over the same records as `after`
    overall  mean over the whole stream, without unscored records
    """
    gmean = np.asarray(gmean, dtype=float)
    if rows < 1 or baseline_window < 1 or not 0 < start <= len(gmean) - rows:
        raise ValueError("need baseline_window >= 1 and `rows` >= 1 records from start")
    after = gmean[start : start + rows]
    return dict(
        after=float(after.mean()),
        before=_mean_before(gmean, start, baseline_window),
        lowest=float(after.min()),
        overall=float(np.nanmean(gmean)),
    )
