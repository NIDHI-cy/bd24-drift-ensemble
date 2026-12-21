import copy
import pathlib
import pickle

import numpy as np
import pytest

from bd24.core.detectors import Alarm
from bd24.core.oversampling import RecentRows
from bd24.core.pipeline import MEMBER_MIX, VARIANTS, Config, Pipeline
from bd24.core.replacement import ReplacementPolicy, worst_members
from bd24.core.voting import MemberRecalls
from bd24.data.drift import DriftEvent, inject_drift
from bd24.data.synthetic import make_stream
from bd24.eval.experiment import signed_minority
from bd24.eval.reference import TrueChangeTrigger

NAN = float("nan")


class Scripted:
    """A trigger that raises given alarms: {row: (kind, change_row)}."""

    def __init__(self, alarms):
        self.alarms = alarms

    def update(self, rows, y_true, y_pred):
        return [
            Alarm("scripted", kind, 1, row, 0, change, NAN, NAN)
            for row, (kind, change) in self.alarms.items()
            if rows[0] <= row <= rows[-1]
        ]


def play(alarms, variant="C", ratio=0.05, n=6000, X=None, y=None, **settings):
    """Run 1,000-row batches (2 warm-up) with scripted alarms."""
    if X is None:
        X, y = make_stream(n, minority_ratio=ratio)
    trigger = Scripted(alarms)
    p = Pipeline(Config(**{**VARIANTS[variant], **settings}), trigger)
    for i in range(0, len(y), 1000):
        batch = slice(i, i + 1000)
        p.warm_up(X[batch], y[batch]) if i < 2000 else p.process(X[batch], y[batch])
    return p


def events(p, kind):
    return [e for e in p.events if e["type"] == kind]


# --- which members ---------------------------------------------------------


def test_worst_members_are_the_lowest_scores():
    scores = np.array([0.9, 0.2, 0.8, 0.1, 0.7, 0.3, 0.6, 0.5, 0.95, 0.4])
    worst, tied = worst_members(scores, 3, np.random.default_rng(0))
    assert worst.tolist() == [1, 3, 5] and not tied


def test_ties_are_reported_and_broken_by_the_seed():
    scores = np.array([0.1, 0.5, 0.5, 0.5, 0.9])
    picks = [tuple(worst_members(scores, 2, np.random.default_rng(s))[0]) for s in range(30)]
    assert worst_members(scores, 2, np.random.default_rng(0))[1]
    assert set(picks) == {(0, 1), (0, 2), (0, 3)}
    assert picks[0] == tuple(worst_members(scores, 2, np.random.default_rng(0))[0])
    # a tie that does not affect who is replaced is not reported
    assert not worst_members(np.array([0.1, 0.1, 0.5]), 2, np.random.default_rng(0))[1]


def test_exactly_the_worst_three_of_ten_are_replaced():
    p = play({3500: ("error", 3100)}, n=4000)
    (event,) = events(p, "replacement")
    scores = np.array(event["scores"])
    assert len(event["positions"]) == 3
    others = np.delete(scores, event["positions"])
    assert scores[event["positions"]].max() <= others.min()
    ids = [m.member_id for m in p.members]
    assert sorted(set(range(10)) - set(ids)) == event["replaced"]
    assert [ids[i] for i in event["positions"]] == event["new"] == [10, 11, 12]


def test_new_members_get_new_seeds_and_feature_subsets():
    p = play({3500: ("error", 3100)}, n=4000, feature_fraction=0.5)
    subsets = {tuple(m.features) for m in p.members if m.member_id >= 10}
    assert len(subsets) > 1


# --- when ------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["C", "S"])
def test_ratio_alarms_never_change_anything(variant):
    p = play({3500: ("ratio", 3100)}, variant)
    quiet = play({}, variant)
    assert events(p, "replacement") == []
    X, _ = make_stream(1000, seed=9)
    assert np.array_equal(p.predict_members(X), quiet.predict_members(X))


def test_replacement_takes_effect_after_the_batch_with_the_alarm():
    p = play({3500: ("error", 3100)})
    (event,) = events(p, "replacement")
    assert (event["alarm_row"], event["change_row"], event["row"]) == (3500, 3100, 4000)


def test_waits_until_enough_minority_records_after_the_change():
    X, y = make_stream(6000, minority_ratio=0.05)
    y[3000:4000] = 0
    y[[3400, 3450, 3990]] = 1  # only 3 since the change
    p = play({3500: ("error", 3400)}, X=X, y=y, min_warm_minority=5)
    (event,) = events(p, "replacement")
    assert event["row"] == 5000  # one batch later than usual
    assert event["minority_available"] == 3 + (y[4000:5000] == 1).sum()


def test_policy_repeats_only_while_still_low_and_only_as_often_as_allowed():
    good = (np.array([0, 1] * 30), np.array([0, 1] * 30))
    bad = (np.array([0, 1] * 30), np.zeros(60, dtype=int))

    def repeats(*batches):
        policy = ReplacementPolicy(min_minority=1, cooldown=30, still_low=0.9, max_repeats=1)
        policy.alarm(100, 120, reference=0.8)
        done = []
        for batch in batches:
            order = policy.take(10)
            if order:
                done.append(order.repeat)
                policy.replaced(order, n_classes=2)
            policy.observe(*batch, minority_label=1)
        return done + ([policy.order.repeat] if policy.order else [])

    assert repeats(good, good) == [0]
    assert repeats(bad, bad, bad) == [0, 1]
    short = tuple(a[:40] for a in bad)  # 20 minority records: cooldown not over
    assert repeats(short) == [0]
    assert repeats(short, short) == [0, 1]


# --- what new members learn from -------------------------------------------


@pytest.fixture
def trained_on(monkeypatch):
    """member_id -> list of first columns it was trained on (a row id)."""
    seen = {}
    from bd24.core.ensemble import Member

    fit = Member._fit

    def spy(self, X, y, rng):
        seen.setdefault(self.member_id, []).append(X[:, 0].copy())
        fit(self, X, y, rng)

    monkeypatch.setattr(Member, "_fit", spy)
    return seen


def numbered_stream(n, **kwargs):
    """Column 0 is the row number (scaled down, so models stay stable)."""
    X, y = make_stream(n, **kwargs)
    X[:, 0] = np.arange(n) / 1e6
    return X, y


def row_ids(parts):
    return np.unique(np.round(np.concatenate(parts) * 1e6).astype(int))


@pytest.mark.parametrize("change_row", [2700, 3000, 3200])
def test_warm_start_uses_only_records_after_the_change(trained_on, change_row):
    X, y = numbered_stream(4000, minority_ratio=0.05)
    play({3500: ("error", change_row)}, X=X, y=y)
    for new in (10, 11, 12):
        used = row_ids(trained_on[new])
        assert used.min() >= change_row and used.max() <= 3999
        expected = change_row + np.flatnonzero(y[change_row:] == 1)
        assert set(expected) <= set(used)  # every minority record is used


def test_new_members_do_not_train_on_the_current_batch_again(trained_on):
    X, y = numbered_stream(5000, minority_ratio=0.05)
    p = play({3500: ("error", 3100)}, X=X, y=y, warm_start_records=1)
    # one warm-start pass over rows 3100-3999, then one ordinary batch
    assert len(trained_on[10]) == 2
    assert row_ids(trained_on[10][:1]).tolist() == list(range(3100, 4000))
    assert row_ids(trained_on[10][1:]).min() >= 4000
    survivor = next(m.member_id for m in p.members if m.member_id < 10)
    assert len(trained_on[survivor]) == 5  # nobody else skips a batch


def test_alarm_discards_old_minority_rows_for_every_reaction():
    for variant in ("C", "H", "S"):
        p = play({3500: ("error", 3100)}, variant, n=4000)
        for c in (0, 1):
            assert p.recent.rows(c).min() >= 3100
    assert play({}, "A", n=4000).recent.rows(1).min() < 3100


def test_h_clears_rows_but_keeps_all_members():
    p = play({3500: ("error", 3100)}, "H")
    assert [m.member_id for m in p.members] == list(range(10))
    assert events(p, "replacement") == []


def test_batch_is_skipped_when_clearing_left_no_minority_rows(trained_on):
    X, y = numbered_stream(5000, minority_ratio=0.05)
    y[3000:5000] = 0  # no minority record after the change
    p = play({3500: ("error", 3400)}, "H", X=X, y=y)
    assert [e["row"] for e in events(p, "training_skipped")] == [3000, 4000]
    assert row_ids(trained_on[0]).max() < 3000


def test_recent_rows_drops_old_rows_and_remembers_being_emptied():
    recent = RecentRows(2, capacity=(5, 3))
    X, y = np.arange(8.0).reshape(-1, 1), np.array([0, 1, 0, 1, 0, 1, 1, 0])
    recent.add(X, y, np.arange(100, 108))
    assert recent.rows(1).tolist() == [103, 105, 106]
    assert not recent.emptied(1)
    recent.drop_before(105)
    assert recent.rows(1).tolist() == [105, 106] and recent.get(1).ravel().tolist() == [5, 6]
    recent.drop_before(200)
    assert recent.get(1) is None and recent.emptied(1)
    assert RecentRows(2).get(1) is None and not RecentRows(2).emptied(1)


# --- vote weights ----------------------------------------------------------


def test_new_member_starts_at_survivors_average_and_blends_in_its_own_results():
    r = MemberRecalls(3, 2, fading=1)
    y = np.array([1] * 8 + [0] * 8)
    votes = np.stack([y, np.where(np.arange(16) % 4 == 0, 1 - y, y), 1 - y])
    r.update(votes, y)
    average = r.values[:2].mean(axis=0)
    r.restart([2], strength=5)
    np.testing.assert_allclose(r.values[2], average)
    # 5 records at the average (plus the usual prior of 2) and 7 misses
    r.update(np.zeros((3, 7), dtype=int), np.ones(7, dtype=int))
    assert r.values[2, 1] == pytest.approx(average[1] * 7 / 14)
    assert r.values[2, 0] == pytest.approx(average[0])


def test_larger_strength_changes_more_slowly():
    after = []
    for k in (3, 20):
        r = MemberRecalls(2, 2)
        r.update(np.ones((2, 50), dtype=int), np.ones(50, dtype=int))
        r.restart([1], strength=k)
        r.update(np.zeros((2, 5), dtype=int), np.ones(5, dtype=int))
        after.append(r.values[1, 1])
    assert after[0] < after[1]


# --- logs, state and the reference -----------------------------------------


def test_comparison_and_agreement_are_logged():
    p = play({3500: ("error", 3100)}, n=7000)
    (event,) = events(p, "replacement")
    assert set(event["comparison"]) == {10, 20, 50}
    for scores in event["comparison"].values():
        assert [len(scores[k]) for k in ("new", "replaced", "survivors")] == [3, 3, 7]
        assert all(0 <= s <= 1 for group in scores.values() for s in group)
    assert 0 < event["agreement_before"] <= 1 and 0 < event["agreement_after"] <= 1


def test_logging_does_not_change_the_method():
    X, _ = make_stream(1000, seed=9)
    a, b = (play({3500: ("error", 3100)}, log_comparison=on) for on in (True, False))
    assert np.array_equal(a.predict_members(X), b.predict_members(X))


@pytest.mark.parametrize("variant", ["C", "H", "S"])
def test_real_variants_react_to_drift_and_survive_pickling(variant):
    X, y = make_stream(12_000, n_informative=8, minority_ratio=0.1, separation=1.5)
    X, y, _ = inject_drift(X, y, [DriftEvent("abrupt", 6000, features=(0, 7, 1, 6))])

    def continue_from(p, start):
        for i in range(start, 12_000, 1000):
            p.process(X[i : i + 1000], y[i : i + 1000])
        return p

    p = Pipeline(Config(**VARIANTS[variant]))
    p.warm_up(X[:1000], y[:1000])
    for i in range(1000, 7000, 1000):
        p.process(X[i : i + 1000], y[i : i + 1000])
    twins = [pickle.loads(pickle.dumps(p)), copy.deepcopy(p)]
    continue_from(p, 7000)
    assert [e for e in events(p, "alarm") if e["row"] >= 6000]
    for twin in twins:
        continue_from(twin, 7000)
        assert str(twin.events) == str(p.events)
        assert np.array_equal(twin.predict(X), p.predict(X))


def test_true_change_trigger_waits_for_ten_minority_records():
    rows, y = np.arange(1000), (np.arange(1000) % 20 == 0).astype(int)
    trigger = TrueChangeTrigger([DriftEvent("abrupt", 401, features=(0, 1))])
    alarms = []
    for i in range(0, 1000, 100):
        alarms += trigger.update(rows[i : i + 100], y[i : i + 100], y[i : i + 100])
    (alarm,) = alarms
    assert (alarm.change_row, alarm.row) == (401, 600)  # 420, 440, ..., 600


def test_core_never_uses_true_positions():
    for path in pathlib.Path("bd24/core").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "bd24.eval" not in text and "drift_log" not in text and "DriftEvent" not in text


def test_signed_change_error_counts_lost_or_kept_minority_records():
    minority = np.array([40, 45, 50, 55, 60])
    assert signed_minority(minority, 50, 50) == 0
    assert signed_minority(minority, 48, 50) == 0  # dated at the first new record: none lost
    assert signed_minority(minority, 50, 56) == 2
    assert signed_minority(minority, 50, 45) == -1


@pytest.mark.parametrize("max_lookback, expected", [(5, "limited"), (None, "estimate"), (10**6, "estimate")])
def test_change_point_is_limited_to_the_latest_minority_records(max_lookback, expected):
    X, y = make_stream(4000, minority_ratio=0.05, seed=0)
    alarm_row, estimate = 3500, 1200
    trigger = Scripted({alarm_row: ("error", estimate)})
    p = Pipeline(Config(**VARIANTS["C"] | dict(max_lookback=max_lookback)), trigger=trigger)
    p.warm_up(X[:1000], y[:1000])
    for i in range(1000, 4000, 1000):
        p.process(X[i : i + 1000], y[i : i + 1000])

    minority = np.flatnonzero(y == 1)
    fifth_last = minority[minority <= alarm_row][-5]
    used = fifth_last if expected == "limited" else estimate
    alarm = next(e for e in p.events if e["type"] == "alarm")
    replacement = next(e for e in p.events if e["type"] == "replacement")
    assert (alarm["change_row"], alarm["used_change_row"]) == (estimate, used)
    assert replacement["change_row"] == used
    assert p.recent.rows(0).min() >= used and p.recent.rows(1).min() >= used


def test_limit_never_moves_a_recent_change_point():
    X, y = make_stream(4000, minority_ratio=0.05, seed=0)
    trigger = Scripted({3500: ("error", 3400)})
    p = Pipeline(Config(**VARIANTS["H"]), trigger=trigger)
    p.warm_up(X[:3000], y[:3000])
    p.process(X[3000:], y[3000:])
    assert p.events[0]["used_change_row"] == 3400


def test_new_members_inherit_the_settings_of_those_they_replace():
    X, y = make_stream(4000, minority_ratio=0.05, seed=0)
    trigger = Scripted({3500: ("error", 2500)})
    config = Config(**VARIANTS["C"] | dict(member_mix=MEMBER_MIX))
    p = Pipeline(config, trigger=trigger)
    p.warm_up(X[:3000], y[:3000])
    p.process(X[3000:], y[3000:])
    assert sum(e["type"] == "replacement" for e in p.events) == 1
    assert [(m.recent_rows, m.learning_rate) for m in p.members] == list(MEMBER_MIX)
    assert sum(m.member_id >= 10 for m in p.members) == 3


def test_a_uniform_mix_equals_no_mix():
    X, y = make_stream(6000, minority_ratio=0.002, seed=1)  # many batches use the buffer
    results = []
    for mix in (None, ((100, 0.01),) * 10):
        p = Pipeline(Config(**VARIANTS["A"] | dict(member_mix=mix)))
        p.warm_up(X[:2000], y[:2000])
        results.append(
            [p.process(X[i : i + 200], y[i : i + 200]).predictions for i in range(2000, 6000, 200)]
        )
    assert np.array_equal(*results)


def test_member_buffer_limits_only_the_minority():
    recent = RecentRows(2, (50, 20))
    y = np.tile([0, 0, 1], 30)
    recent.add(np.arange(90.0)[:, None], y)
    view = recent.limited(1, 10)
    assert view.rows(1).tolist() == recent.rows(1)[-10:].tolist()
    assert np.array_equal(view.get(1), recent.get(1)[-10:])
    assert len(view.get(0)) == 50 and len(recent.get(1)) == 20  # the original is unchanged
