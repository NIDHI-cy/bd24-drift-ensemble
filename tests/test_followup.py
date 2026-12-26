"""Follow-up F1: the decision threshold is chosen from the warm-up only, maximises
F1 there, and the default settings are untouched."""

import numpy as np

from bd24.core.pipeline import Pipeline
from bd24.runners.local import run
from test_runner import config, drifting

BLOCK, WARMUP = 1000, 15


def thresholded(X, y, **settings):
    return run(X, y, config("C", decision_threshold="warmup_f1", **settings), batch_size=BLOCK, warmup_batches=WARMUP)


def threshold_event(result):
    events = [e for e in result.events if e["type"] == "threshold"]
    assert len(events) == 1
    return events[0]


def test_the_threshold_depends_on_the_warmup_only():
    X, y, _ = drifting()
    first = thresholded(X, y)
    X2, y2 = X.copy(), y.copy()
    rng = np.random.default_rng(1)
    after = slice(WARMUP * BLOCK, None)
    X2[after] = rng.normal(size=X2[after].shape)  # everything after the warm-up changed
    y2[after] = rng.permutation(y2[after])
    second = thresholded(X2, y2)
    assert threshold_event(first)["threshold"] == threshold_event(second)["threshold"]
    assert threshold_event(first)["scored_rows"] == (WARMUP - 10) * BLOCK  # blocks 11 to 15


def test_the_threshold_maximises_f1_and_ties_go_to_the_highest():
    p = Pipeline(config("C", decision_threshold="warmup_f1"))
    scores = np.array([0.9, 0.8, 0.8, 0.4, 0.3, 0.1])
    labels = np.array([1, 0, 1, 1, 0, 0])
    p._warm_scores = [(scores, labels)]
    p._choose_threshold()

    def f1(t):
        flag = scores >= t
        tp = (flag & (labels == 1)).sum()
        return 2 * tp / (flag.sum() + labels.sum())

    best = max(f1(t) for t in scores)
    assert f1(p.threshold) == best
    assert p.threshold == max(t for t in scores if f1(t) == best)


def test_no_minority_in_the_warmup_scores_falls_back_to_one_half():
    p = Pipeline(config("C", decision_threshold="warmup_f1"))
    p._warm_scores = [(np.array([0.2, 0.7]), np.array([0, 0]))]
    p._choose_threshold()
    assert p.threshold == 0.5


def test_default_settings_have_no_threshold_and_unchanged_predictions():
    X, y, _ = drifting(n=8_000)
    plain = run(X, y, config("C"), batch_size=BLOCK, warmup_batches=5)
    assert not [e for e in plain.events if e["type"] == "threshold"]
    again = run(X, y, config("C", decision_threshold=None, oversample_ratio=1.0), batch_size=BLOCK, warmup_batches=5)
    assert np.array_equal(plain.predictions, again.predictions)


def test_a_lower_oversampling_ratio_flags_fewer_records():
    X, y, _ = drifting(n=12_000)
    full = run(X, y, config("A"), batch_size=BLOCK, warmup_batches=5).predictions
    low = run(X, y, config("A", oversample_ratio=0.05), batch_size=BLOCK, warmup_batches=5).predictions
    assert (low[5 * BLOCK :] == 1).sum() < (full[5 * BLOCK :] == 1).sum()
