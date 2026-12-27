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


# ---------------------------------------------------------------- follow-up F2: label delay


def test_no_label_is_used_before_delay_more_rows_were_predicted(monkeypatch):
    X, y, _ = drifting(n=14_000)
    delay = 3_000
    p = Pipeline(config("C", label_delay=delay))
    for start in range(0, 5 * BLOCK, BLOCK):
        p.warm_up(X[start : start + BLOCK], y[start : start + BLOCK])
    learned = []
    original = Pipeline._learn

    def spy(self, X_, y_, *args, **kw):
        learned.append((self.next_row + len(y_), self._predicted_end))  # (end of the learned rows, rows predicted)
        return original(self, X_, y_, *args, **kw)

    monkeypatch.setattr(Pipeline, "_learn", spy)
    for start in range(5 * BLOCK, len(y), BLOCK):
        p.process(X[start : start + BLOCK], y[start : start + BLOCK])
    assert learned and all(end + delay <= predicted for end, predicted in learned)
    assert len(learned) == (len(y) - 5 * BLOCK - delay) // BLOCK  # the last `delay` rows are never learned


def test_delayed_labels_update_the_weights_only_of_members_that_voted(monkeypatch):
    """A batch predicted before a replacement carries the retired members' votes: its
    labels must not update the new members' recall weights or ranking (audit R7)."""
    from bd24.core.voting import MemberRecalls

    X, y, _ = drifting(n=16_000)
    p = Pipeline(config("C", label_delay=3 * BLOCK))
    for start in range(0, 5 * BLOCK, BLOCK):
        p.warm_up(X[start : start + BLOCK], y[start : start + BLOCK])
    voted = []  # member ids at prediction time, one list per batch
    predict = p.predict_members
    monkeypatch.setattr(p, "predict_members", lambda X_: (voted.append([m.member_id for m in p.members]), predict(X_))[1])
    updates = {id(p.recalls): [], id(p.ranking): []}  # per batch: (member ids now, positions whose state changed)
    original = MemberRecalls.update

    def spy(self, votes, y_, *args, **kw):
        before = self._seen.copy()
        original(self, votes, y_, *args, **kw)
        if id(self) in updates:
            updates[id(self)].append(([m.member_id for m in p.members], set(np.flatnonzero((self._seen != before).any(axis=1)))))

    monkeypatch.setattr(MemberRecalls, "update", spy)
    for start in range(5 * BLOCK, len(y), BLOCK):
        p.process(X[start : start + BLOCK], y[start : start + BLOCK])
    assert [e for e in p.events if e["type"] == "replacement"], "the stream must cause a replacement"
    stale_batches = 0
    for calls in updates.values():
        assert len(calls) == len(voted) - 3  # the last 3 batches are never labelled
        for (now, changed), then in zip(calls, voted):
            stale = {i for i, (a, b) in enumerate(zip(now, then)) if a != b}
            stale_batches += bool(stale)
            assert not changed & stale
            assert changed == set(range(len(now))) - stale  # every member that voted is updated
    assert stale_batches  # the case was exercised


def test_a_missing_f2_run_is_an_error_not_the_k0_run(tmp_path, monkeypatch):
    """Audit R8: only KF50 at k = 0 off seed 100 falls back to Step 4's run."""
    import pickle

    import pytest

    from bd24.eval import followup as fu

    monkeypatch.setattr(fu, "FOLLOWUP", tmp_path)
    monkeypatch.setattr(fu, "f2_reference", lambda *a: dict(variant="KF50", reference=True))
    with pytest.raises(SystemExit, match="missing"):
        fu.f2_record("credit_control", "C", "R1", 10_000, 100)
    with pytest.raises(SystemExit, match="missing"):
        fu.f2_record("credit_control", "KF50", "R1", 0, 100)  # seed 100 was rerun, so it must exist
    assert fu.f2_record("credit_control", "KF50", "R1", 0, 101)["reference"]
    path = fu.f2_path("credit_control", "C", "R1", 10_000, 100)
    path.parent.mkdir(parents=True)
    path.write_bytes(pickle.dumps(dict(error="Traceback ...")))
    assert not fu.finished(path)  # audit R9: f2-run would run it again
    assert fu.f2_record("credit_control", "C", "R1", 10_000, 100)["error"]  # and f2-report stops on it


def test_a_delay_longer_than_the_stream_freezes_the_model_after_the_warmup():
    X, y, _ = drifting(n=10_000)
    frozen = Pipeline(config("A"))
    for start in range(0, 5 * BLOCK, BLOCK):
        frozen.warm_up(X[start : start + BLOCK], y[start : start + BLOCK])
    expected = frozen.predict(X[5 * BLOCK :])
    delayed = run(X, y, config("A", label_delay=len(y)), batch_size=BLOCK, warmup_batches=5)
    assert np.array_equal(delayed.predictions[5 * BLOCK :], expected)


def test_kf50_retrains_only_on_labelled_rows_and_is_unchanged_without_delay():
    from bd24.baselines.batch import run_batch
    from bd24.baselines.kdtree import KDTreeBaseline

    X, y, _ = drifting(n=12_000)
    make = lambda: KDTreeBaseline("forest", seed=0)  # noqa: E731
    plain = run_batch(X, y, make, 4 * BLOCK, BLOCK, retrain_every=2)
    zero = run_batch(X, y, make, 4 * BLOCK, BLOCK, retrain_every=2, label_delay=0)
    assert np.array_equal(plain.predictions, zero.predictions) and plain.trainings == zero.trainings
    delayed = run_batch(X, y, make, 4 * BLOCK, BLOCK, retrain_every=2, label_delay=3 * BLOCK)
    starts = range(4 * BLOCK, len(y), BLOCK)
    retrain_starts = [s for i, s in enumerate(starts) if i and i % 2 == 0]
    assert [end for _, end in delayed.trainings[1:]] == [max(4 * BLOCK, s - 3 * BLOCK) for s in retrain_starts]
