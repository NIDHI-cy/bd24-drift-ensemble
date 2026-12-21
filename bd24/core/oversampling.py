"""Random oversampling of rare classes, for training data only."""

import numpy as np


class RecentRows:
    """The last `capacity` rows of each class, for batches that lack a class."""

    def __init__(self, n_classes: int, capacity: int = 100):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._rows = [None] * n_classes

    def add(self, X: np.ndarray, y: np.ndarray) -> None:
        for c, old in enumerate(self._rows):
            new = X[y == c][-self.capacity :]
            if len(new):
                joined = new if old is None else np.concatenate([old, new])
                self._rows[c] = joined[-self.capacity :].copy()

    def get(self, c: int) -> np.ndarray | None:
        """Rows of class `c`, oldest first, or None if none were ever seen."""
        return self._rows[c]


def random_oversample(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    recent: RecentRows,
    n_classes: int = 2,
    ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate rows until every class has `ratio` times the largest class.

    Duplicates are drawn with replacement from the batch, or from `recent` when
    the batch has no row of that class. A class found in neither is skipped.
    Original rows are always kept; the result is not shuffled.
    """
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    counts = np.bincount(y, minlength=n_classes)
    target = round(ratio * counts.max())
    X_parts, y_parts = [X], [y]
    for c in range(n_classes):
        missing = target - counts[c]
        pool = X[y == c] if counts[c] else recent.get(c)
        if missing > 0 and pool is not None:
            X_parts.append(pool[rng.integers(len(pool), size=missing)])
            y_parts.append(np.full(missing, c, dtype=y.dtype))
    return np.concatenate(X_parts), np.concatenate(y_parts)
