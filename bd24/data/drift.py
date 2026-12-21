"""Inject known drift points into a stationary stream."""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

KINDS = ("abrupt", "gradual", "imbalance")


@dataclass(frozen=True)
class DriftEvent:
    """One drift, lasting from `start` until the end of the stream.

    Permuting features moves only the minority class on the synthetic streams,
    whose majority is the same noise in every column (minority-only drift). A
    `shift` is added to every record, so it moves both classes.

    `end` is where the transition completes: equal to `start` except for
    gradual drift. An imbalance shift lasts until the next imbalance shift.
    """

    kind: str
    start: int
    end: int | None = None
    features: tuple[int, ...] = ()  # abrupt / gradual: columns to permute
    minority_ratio: float | None = None  # imbalance: new fraction of the minority
    shift: tuple[float, ...] = ()  # abrupt / gradual: added to the first columns

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown drift kind {self.kind!r}, expected one of {KINDS}")
        object.__setattr__(self, "features", tuple(int(f) for f in self.features))
        object.__setattr__(self, "shift", tuple(float(v) for v in self.shift))
        if self.kind == "imbalance" and self.shift:
            raise ValueError("imbalance drift cannot shift features")
        if self.end is None:
            object.__setattr__(self, "end", self.start)
        if self.kind == "gradual":
            if self.end <= self.start:
                raise ValueError("gradual drift needs end > start")
        elif self.end != self.start:
            raise ValueError(f"{self.kind} drift must not set a separate end")
        if self.kind == "imbalance":
            if self.minority_ratio is None or not 0 < self.minority_ratio < 1:
                raise ValueError("imbalance drift needs 0 < minority_ratio < 1")
        elif len(self.features) < 2 or len(set(self.features)) != len(self.features):
            raise ValueError(f"{self.kind} drift needs at least two distinct features")


def inject_drift(
    X: np.ndarray,
    y: np.ndarray,
    events: list[DriftEvent],
    minority_label: int = 1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[DriftEvent]]:
    """Return (X, y, log); the inputs are not modified.

    Event positions refer to the input stream. Imbalance shifts drop rows, so
    the returned log holds the positions in the *output* stream: use those.
    """
    n = len(y)
    if len(X) != n:
        raise ValueError("X and y have different lengths")
    for event in events:
        if not 0 < event.start < n or event.end > n:
            raise ValueError(f"event outside the stream of {n} rows: {event}")

    rng = np.random.default_rng(seed)
    events = sorted(events, key=lambda e: e.start)
    X = X.copy()
    for event in events:
        if event.kind != "imbalance":
            apply_concept(X, event, rng)

    keep = np.ones(n, dtype=bool)
    shifts = [e for e in events if e.kind == "imbalance"]
    for i, event in enumerate(shifts):
        stop = shifts[i + 1].start if i + 1 < len(shifts) else n
        _drop_to_ratio(keep, y == minority_label, event, stop, rng)

    # new_position[p] = number of kept rows before input position p
    new_position = np.concatenate([[0], np.cumsum(keep)])
    log = [
        replace(e, start=int(new_position[e.start]), end=int(new_position[e.end]))
        for e in events
    ]
    return X[keep], y[keep], log


def apply_concept(X, event, rng=None):
    """Change rows of X in place to the new concept: rotate the chosen columns
    by one place, then add the shift. Only gradual drift needs `rng`."""
    rows = np.arange(event.start, len(X))
    if event.kind == "gradual":
        p_new = (rows - event.start) / (event.end - event.start)
        rows = rows[rng.random(len(rows)) < p_new]
    source = np.roll(event.features, -1)
    X[np.ix_(rows, event.features)] = X[np.ix_(rows, source)]
    if event.shift:
        X[rows, : len(event.shift)] += event.shift


def _drop_to_ratio(keep, is_minority, event, stop, rng):
    """Drop random rows of whichever class is too common in [start, stop)."""
    segment = np.arange(event.start, stop)
    minority = segment[is_minority[segment]]
    majority = segment[~is_minority[segment]]
    if len(minority) == 0 or len(majority) == 0:
        raise ValueError(f"both classes must be present in [{event.start}, {stop})")

    odds = event.minority_ratio / (1 - event.minority_ratio)
    if len(minority) > odds * len(majority):
        too_common, target = minority, round(odds * len(majority))
    else:
        too_common, target = majority, round(len(minority) / odds)
    if target == 0:
        raise ValueError(f"minority_ratio {event.minority_ratio} leaves an empty class")
    dropped = rng.choice(too_common, size=len(too_common) - target, replace=False)
    keep[dropped] = False


def save_drift_log(log: list[DriftEvent], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(e) for e in log], indent=2), encoding="utf-8")


def load_drift_log(path: str | Path) -> list[DriftEvent]:
    return [DriftEvent(**e) for e in json.loads(Path(path).read_text(encoding="utf-8"))]
