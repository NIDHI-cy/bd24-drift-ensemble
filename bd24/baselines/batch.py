"""Prequential replay of a batch baseline, frozen or periodically retrained.

Every batch is predicted before its labels are used. A retrained model is
rebuilt at batch boundaries, only from rows whose labels have been seen.
"""

import time
from dataclasses import dataclass

import numpy as np

RETRAIN_EVERY = 50  # batches (50,000 rows): fixed before any real-data result
# window: as many of the latest labelled rows as the warm-up has


@dataclass(frozen=True)
class BatchResult:
    predictions: np.ndarray  # -1 during warm-up
    trainings: list[tuple[int, int]]  # (first row, end row) of each training set
    fit_seconds: list[float]
    predict_seconds: np.ndarray  # per scored batch


def run_batch(X, y, make_model, warmup_rows: int, batch_size: int = 1000,
              retrain_every: int | None = None, window: int | None = None,
              label_delay: int = 0) -> BatchResult:  # fmt: skip
    """`make_model()` gives an unfitted model. Without `retrain_every` the model is
    trained once on the warm-up (frozen); otherwise it is rebuilt every
    `retrain_every` scored batches on the latest `window` rows (default: warm-up size).
    `label_delay` (follow-up F2): a row's label is known only `label_delay` rows after
    it is predicted, so a retraining window ends that many rows before the batch."""
    n = len(y)
    if warmup_rows % batch_size or not 0 < warmup_rows < n:
        raise ValueError("warm-up must be a whole number of batches inside the stream")
    window = window or warmup_rows
    predictions = np.full(n, -1, dtype=np.int64)
    trainings, fit_seconds, predict_seconds = [], [], []

    def train(end, start=None):
        start = max(0, end - window) if start is None else start
        t = time.perf_counter()
        model = make_model().fit(X[start:end], y[start:end])
        fit_seconds.append(time.perf_counter() - t)
        trainings.append((start, end))
        return model

    model = train(warmup_rows, start=0)  # the whole warm-up, frozen or not
    for i, start in enumerate(range(warmup_rows, n, batch_size)):
        known = max(warmup_rows, start - label_delay)  # warm-up labels are labelled history
        if retrain_every and i and i % retrain_every == 0 and len(np.unique(y[max(0, known - window) : known])) == 2:
            model = train(known)  # rows before `known` are labelled
        stop = min(start + batch_size, n)
        t = time.perf_counter()
        predictions[start:stop] = model.predict(X[start:stop])
        predict_seconds.append(time.perf_counter() - t)
    return BatchResult(predictions, trainings, fit_seconds, np.array(predict_seconds))
