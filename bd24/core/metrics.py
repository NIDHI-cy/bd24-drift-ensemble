"""Prequential (predict-then-train) metrics."""

import math

import numpy as np


class PrequentialMetrics:
    """Per-class recall with exponential fading, and their geometric mean.

    Each class fades only when a sample of that class arrives, so a flood of
    majority samples does not erase what is known about the minority. The
    effective memory is about 1 / (1 - fading) samples *per class*.
    """

    def __init__(self, n_classes: int = 2, fading: float = 0.99):
        if n_classes < 2:
            raise ValueError("need at least two classes")
        if not 0 < fading <= 1:
            raise ValueError("fading must be in (0, 1]")
        self.n_classes = n_classes
        self.fading = fading
        self._hits = [0.0] * n_classes
        self._seen = [0.0] * n_classes

    def update(self, y_true, y_pred) -> np.ndarray:
        """Add records in stream order; return the G-mean after each one."""
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.ndim != 1 or y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must be 1-D and the same length")
        if len(y_true) and not (0 <= y_true.min() and y_true.max() < self.n_classes):
            raise ValueError(f"labels must be in [0, {self.n_classes})")

        trace = np.empty(len(y_true))
        for i, (label, hit) in enumerate(zip(y_true.tolist(), (y_true == y_pred).tolist())):
            self._hits[label] = self.fading * self._hits[label] + hit
            self._seen[label] = self.fading * self._seen[label] + 1
            trace[i] = self.gmean
        return trace

    @property
    def recalls(self) -> list[float]:
        """Faded recall per class; NaN for a class not seen yet."""
        return [h / s if s else math.nan for h, s in zip(self._hits, self._seen)]

    @property
    def gmean(self) -> float:
        """NaN until every class has been seen at least once."""
        return math.prod(self.recalls) ** (1 / self.n_classes)
