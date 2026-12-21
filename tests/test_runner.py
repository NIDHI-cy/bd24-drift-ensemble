import json

import numpy as np
import pytest

from bd24.core.oversampling import RecentRows, random_oversample
from bd24.core.pipeline import VARIANTS, Config, Pipeline
from bd24.core.replacement import FixedInterval
from bd24.data.drift import DriftEvent, inject_drift
from bd24.data.synthetic import make_stream
from bd24.runners.local import run, save_events

SCHEDULE = dict(fixed_schedule=(4000, 500))


def drifting(n=16_000, ratio=0.05, seed=0):
    X, y = make_stream(n, n_features=10, n_informative=4, minority_ratio=ratio, seed=seed)
    drift = DriftEvent("abrupt", n // 2, features=(0, 3, 1, 2))
    return inject_drift(X, y, [drift], seed=seed)


def config(variant, **settings):
    extra = SCHEDULE if variant == "E" else {}
    return Config(**{**VARIANTS[variant], **extra, **settings})


def test_steps_run_in_the_documented_order(monkeypatch):
    X, y, _ = drifting()
    p = Pipeline(config("C"))
    p.warm_up(X[:1000], y[:1000])
    calls = []

    def spy(owner, name, label):
        original = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: (calls.append(label), original(*a, **k))[1])

    spy(p, "predict_members", "predict")
    spy(p.metrics, "update", "metrics")
    spy(p.trigger, "update", "detectors")
    spy(p.recalls, "update", "weights")
    spy(p, "_replace_if_due", "replace")
    spy(p, "train_members", "train")
    p.process(X[1000:2000], y[1000:2000])
    assert calls == ["predict", "metrics", "detectors", "weights", "replace", "train"]


@pytest.mark.parametrize("variant", ["B", "D", "E", "G"])
def test_variants_are_repeatable_and_replace_three_members(variant):
    X, y, _ = drifting()
    a, b = (run(X, y, config(variant)) for _ in range(2))
    assert np.array_equal(a.predictions, b.predictions)
    replaced = [e for e in a.events if e["type"] == "replacement"]
    assert replaced and all(len(e["replaced"]) == 3 for e in replaced)


def test_events_file_has_every_alarm_and_replacement(tmp_path):
    X, y, log = drifting()
    result = run(X, y, config("C"))
    save_events(tmp_path / "run" / "events.json", result.events, variant="C")
    saved = json.loads((tmp_path / "run" / "events.json").read_text(encoding="utf-8"))
    assert "immediately" in saved["labels"] and saved["variant"] == "C"
    assert [e["type"] for e in saved["events"]] == [e["type"] for e in result.events]
    alarm = next(e for e in saved["events"] if e["type"] == "alarm")
    assert alarm["detector"] == "adwin" and alarm["label"] in (0, 1)
    assert log[0].start <= alarm["row"] < len(y)
    replacement = next(e for e in saved["events"] if e["type"] == "replacement")
    assert replacement["alarm_row"] == alarm["row"] < replacement["row"]
    assert (replacement["detector"], replacement["label"]) == (alarm["detector"], alarm["label"])
    worst = sorted(replacement["scores"])[:3]
    assert sorted(replacement["replaced_scores"]) == pytest.approx(worst)
    assert len(replacement["replaced"]) == 3


def test_events_file_writes_nan_as_null(tmp_path):
    save_events(tmp_path / "events.json", [dict(type="x", v=float("nan"), n=np.int64(3), a=np.arange(2))])
    (event,) = json.loads((tmp_path / "events.json").read_text())["events"]
    assert event == dict(type="x", v=None, n=3, a=[0, 1])


def test_fixed_interval_ignores_errors_and_is_evenly_spaced():
    rows, y = np.arange(1000, 6000), np.zeros(5000, dtype=int)
    alarms = [
        [a for i in range(0, 5000, size) for a in FixedInterval_update(trigger, rows, y, i, size)]
        for size, trigger in ((1000, FixedInterval(700, 50, seed=1)), (130, FixedInterval(700, 50, seed=1)))
    ]
    assert alarms[0] == alarms[1]  # independent of batch size
    positions = [row for row, _ in alarms[0]]
    assert 1000 <= positions[0] < 1700 and set(np.diff(positions)) == {700}
    assert all(change == row - 50 for row, change in alarms[0])
    assert FixedInterval(700, 50, seed=2)._wait != FixedInterval(700, 50, seed=1)._wait


def FixedInterval_update(trigger, rows, y, i, size):
    batch = slice(i, i + size)
    return [(a.row, a.change_row) for a in trigger.update(rows[batch], y[batch], 1 - y[batch])]


def test_fixed_copies_follow_the_batch_count():
    X = np.arange(100.0)[:, None]
    recent = RecentRows(2)
    for n in (1, 7):
        y = (np.arange(100) < n).astype(int)
        _, y_new = random_oversample(X, y, np.random.default_rng(0), recent, 2, 1.0, (1, 19.0))
        assert np.bincount(y_new).tolist() == [100 - n, 19 * n]


def test_g_updates_its_copies_only_on_ratio_alarms():
    X, y = make_stream(60_000, minority_ratio=0.01, seed=0)
    event = DriftEvent("imbalance", 30_000, minority_ratio=0.002)
    X, y, _ = inject_drift(X, y, [event])
    result = run(X, y, config("G"))
    copies = [e["copies"] for e in result.events if e["type"] == "duplication"]
    ratio_alarms = [e for e in result.events if e["type"] == "alarm" and e["kind"] == "ratio"]
    assert len(copies) == 5 + len(ratio_alarms)  # once per warm-up batch
    assert 60 < copies[4] < 160  # 99 copies balance 1%
    assert copies[-1] > 2 * copies[4]  # the minority became rarer
    assert not any(e["type"] == "duplication" for e in run(X[:9000], y[:9000], config("C")).events)


def test_schedule_and_detector_exclude_each_other():
    with pytest.raises(ValueError):
        Config(detector="adwin", **SCHEDULE)
    with pytest.raises(ValueError):
        Config(duplication="ratio")


def test_n_is_a_without_resampling_or_detector():
    assert {**VARIANTS["A"], "oversample_ratio": None} == VARIANTS["N"]
    X, y, _ = drifting(ratio=0.01)
    recall = {}
    for variant in ("N", "A"):
        result = run(X, y, config(variant))
        assert result.events == []
        recall[variant] = np.nanmean(result.recalls[:, 1])
    assert recall["N"] < recall["A"]
