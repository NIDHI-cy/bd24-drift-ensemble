"""Random oversampling of rare classes, for training data only."""

import copy

import numpy as np


class RecentRows:
    """The latest original records of each class, with their stream rows.

    Used for batches that lack a class and to warm-start new members.
    `capacity` is one number for all classes or one per class.
    """

    def __init__(self, n_classes: int, capacity: int | tuple[int, ...] = 100):
        capacities = (capacity,) * n_classes if isinstance(capacity, int) else tuple(capacity)
        if len(capacities) != n_classes or min(capacities) < 1:
            raise ValueError("capacity must be at least 1, for every class")
        self._capacities = capacities
        self._records = [None] * n_classes
        self._rows = [np.empty(0, dtype=np.int64) for _ in range(n_classes)]
        self._next_row = 0

    def add(self, X: np.ndarray, y: np.ndarray, rows: np.ndarray | None = None) -> None:
        """Without `rows`, records are numbered in the order they are added."""
        if rows is None:
            rows = np.arange(self._next_row, self._next_row + len(y))
        if len(rows):
            self._next_row = int(rows[-1]) + 1
        for c, size in enumerate(self._capacities):
            new = X[y == c][-size:]
            if len(new):
                old = self._records[c]
                joined = new if old is None else np.concatenate([old, new])
                self._records[c] = joined[-size:].copy()
                self._rows[c] = np.concatenate([self._rows[c], rows[y == c]])[-size:]

    def get(self, c: int) -> np.ndarray | None:
        """Records of class `c`, oldest first, or None if there are none."""
        records = self._records[c]
        return records if records is not None and len(records) else None

    def rows(self, c: int) -> np.ndarray:
        """Stream rows of the records of class `c`."""
        return self._rows[c]

    def limited(self, c: int, size: int) -> "RecentRows":
        """A view that has only the latest `size` records of class `c`."""
        view = copy.copy(self)
        view._records, view._rows = list(self._records), list(self._rows)
        if view._records[c] is not None:
            view._records[c], view._rows[c] = view._records[c][-size:], view._rows[c][-size:]
        return view

    def drop_before(self, row: int) -> None:
        """Forget every record from before `row`."""
        for c, records in enumerate(self._records):
            if records is not None:
                keep = self._rows[c] >= row
                self._records[c], self._rows[c] = records[keep], self._rows[c][keep]

    def emptied(self, c: int) -> bool:
        """True if class `c` was seen before but all its records were dropped."""
        return self._records[c] is not None and len(self._records[c]) == 0


def random_oversample(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    recent: RecentRows,
    n_classes: int = 2,
    ratio: float = 1.0,
    fixed_copies: tuple[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate rows until every class has `ratio` times the largest class.

    Duplicates are drawn with replacement from the batch, or from `recent` when
    the batch has no row of that class. A class found in neither is skipped.
    Original rows are always kept; the result is not shuffled.

    `fixed_copies` = (class, copies) instead repeats the batch's own rows of that
    class a fixed number of times on average, however many there are (variant G).
    Batches without the class still draw on `recent`, up to `ratio`.
    """
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    counts = np.bincount(y, minlength=n_classes)
    target = round(ratio * counts.max())
    X_parts, y_parts = [X], [y]
    for c in range(n_classes):
        missing = target - counts[c]
        if fixed_copies and c == fixed_copies[0] and counts[c]:
            missing = round((fixed_copies[1] - 1) * counts[c])
        pool = X[y == c] if counts[c] else recent.get(c)
        if missing > 0 and pool is not None:
            X_parts.append(pool[rng.integers(len(pool), size=missing)])
            y_parts.append(np.full(missing, c, dtype=y.dtype))
    return np.concatenate(X_parts), np.concatenate(y_parts)
