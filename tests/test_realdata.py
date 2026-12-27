import pickle

import numpy as np
import pytest

from bd24.eval import realdata as rd


def test_replays_differ_by_seed_and_keep_about_90_percent():
    a, b = rd.replay_mask(100_000, 0), rd.replay_mask(100_000, 1)
    assert (a == rd.replay_mask(100_000, 0)).all() and (a != b).any()
    assert 0.80 < a.mean() < 0.91


def test_rates_and_blocks():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    p = np.array([0, 1, 1, 0, 0, 1, 0, 0])
    r = rd.rates(p, y, np.ones(8, bool))
    assert r["recall"] == pytest.approx(2 / 3) and r["fpr"] == pytest.approx(1 / 5)
    kind = np.array([0, 0, 1, 1, 0, 2, 0, 0])
    blocks = rd.block_scores(p, y, kind, ["x", "z"], warm=1)
    assert blocks["x"]["recall"] == 0.5 and blocks["x"]["window_end"] == 4
    assert blocks["z"]["window_gmean"] == 1.0  # one flow, no benign rows inside


@pytest.mark.parametrize("delay", [0, 3_000])
def test_alarms_split_into_drift_and_ratio_as_the_pipeline_logged_them(tmp_path, monkeypatch, delay):
    """Audit R1: the split from labels alone matches the kinds in the event log."""
    from bd24.core.pipeline import Config, VARIANTS
    from bd24.runners.local import run
    from test_runner import drifting

    monkeypatch.setattr(rd, "DATA", tmp_path)  # the ratio-alarm cache
    X, y, _ = drifting(n=20_000, ratio=0.05)
    y[12_000:16_000] = np.where(np.arange(4_000) % 4 == 0, 1, y[12_000:16_000])  # a ratio shift
    result = run(X, y, Config(**VARIANTS["C"], label_delay=delay), batch_size=1000, warmup_batches=5)
    alarms = [e for e in result.events if e["type"] == "alarm"]
    record = dict(stream="s", variant="C", method="C", seed=0, delay=delay, alarms=[e["row"] for e in alarms])
    drift, ratio = rd.split_alarms(record, y, 5_000)
    assert sorted(drift) == sorted(e["row"] for e in alarms if e["kind"] == "error")
    assert sorted(ratio) == sorted(e["row"] for e in alarms if e["kind"] == "ratio")
    assert ratio and drift
    assert rd.split_alarms(record | dict(variant="A", method="A", alarms=[]), y, 5_000) == ([], [])
    with pytest.raises(ValueError):  # a ratio alarm missing from the log is an error
        rd.split_alarms(record | dict(alarms=drift), y, 5_000)


def test_benign_stretches_are_whole_batches_without_attacks(monkeypatch):
    monkeypatch.setattr(rd, "BATCH", 4)
    y = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    assert rd.benign_stretches(y, warm=4).tolist() == [False] * 8 + [True] * 4


def test_drift_scores_windows_and_recovery(monkeypatch):
    monkeypatch.setattr(rd, "WINDOW", 4)
    monkeypatch.setattr(rd, "ROLLING", 2)
    y = np.tile([0, 1], 20)  # positives at odd rows
    p = y.copy()
    p[21:29] = 0  # misses the first 4 positives after the drift at row 20
    out = rd.drift_scores(p, y, drift=20, warm=2)
    assert out["gmean_before"] == 1.0 and out["gmean_after"] == 0.0
    assert out["positives_before"] == 9 and out["positives_after"] == 10
    assert out["recovery_status"] == "recovered" and out["recovery_positives"] == 6


def tiny_stream(folder, name="credit_drift"):
    rng = np.random.default_rng(0)
    n, warm = 12_000, 4_000
    y = (rng.random(n) < 0.02).astype(np.int8)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    X[y == 1, :3] += 2
    (folder / "streams").mkdir(parents=True)
    np.save(folder / "streams" / f"{name}_0_X.npy", X)
    meta = dict(stream=name, seed=0, rows=n, warmup=warm, y=y, first=np.ones(n, bool), kind_names=["fraud"],
                kind=y.astype(np.int16), change_points={}, drift_row=8_000, injected=True)  # fmt: skip
    with open(folder / "streams" / f"{name}_0.pkl", "wb") as f:
        pickle.dump(meta, f)
    return meta


@pytest.mark.parametrize("variant", ["C", "KF50"])
def test_tasks_save_predictions_and_timing(tmp_path, variant):
    meta = tiny_stream(tmp_path)
    rd.run_task((tmp_path, "credit_drift", variant, 0))
    with open(tmp_path / "runs" / f"credit_drift_{variant}_0.pkl", "rb") as f:
        record = pickle.load(f)
    assert record["error"] is None
    p = record["predictions"]
    assert (p[:4000] == -1).all() and set(np.unique(p[4000:])) <= {0, 1}
    assert len(record["batch_seconds"]) == 8 and record["total_seconds"] > 0
    row = rd.score_run(meta, record)
    assert row["rows_per_second"] > 0 and row["gmean_before"] > 0.5
    if variant == "KF50":
        assert record["trainings"] == [(0, 4000)]  # 8 scored batches: no retraining yet


def test_errors_are_recorded_not_raised(tmp_path, monkeypatch):
    tiny_stream(tmp_path)
    monkeypatch.setattr(rd, "run", lambda *a, **k: 1 / 0)
    assert "ERROR" in rd.run_task((tmp_path, "credit_drift", "A", 0))


def test_an_errored_run_is_run_again_on_resume(tmp_path, monkeypatch):
    """Audit R9: an errored record does not count as finished."""
    tiny_stream(tmp_path)
    real_run = rd.run
    monkeypatch.setattr(rd, "run", lambda *a, **k: 1 / 0)
    rd.run_task((tmp_path, "credit_drift", "A", 0))
    path = tmp_path / "runs" / "credit_drift_A_0.pkl"
    assert path.exists() and not rd.finished(path)
    monkeypatch.setattr(rd, "run", real_run)
    assert "exists" not in rd.run_task((tmp_path, "credit_drift", "A", 0))
    assert rd.finished(path) and "exists" in rd.run_task((tmp_path, "credit_drift", "A", 0))


def test_only_the_planned_variants_run():
    assert "KF200" in rd.variants_for("cic_natural") and "KF200" not in rd.variants_for("credit_drift")
    assert "KF50" not in rd.variants_for("cic_thinned_drift")
    assert not {"F", "G"} & set(rd.variants_for("credit_control"))


def test_peak_memory_is_measured():
    before = rd.peak_memory_gb()
    block = np.ones(50_000_000, dtype=np.uint8)  # 50 MB
    assert block.sum() and rd.peak_memory_gb() >= before + 0.04 and before > 0.01


def test_retrain_rule_needs_both_runs_within_limits():
    def rows(gap, block_gap):
        out = []
        for stream in ("cic_natural", "cic_thinned"):
            out += [dict(stream=stream, variant="KF50", post_drift_gmean=0.8, **{"recall[x]": 0.5}),
                    dict(stream=stream, variant="KF200", post_drift_gmean=0.8 - gap, **{"recall[x]": 0.5 + block_gap})]  # fmt: skip
        return out

    assert rd.retrain_rule(rows(0.004, 0.02))["use_200"]
    assert not rd.retrain_rule(rows(0.006, 0.0))["use_200"]
    assert not rd.retrain_rule(rows(0.0, 0.03))["use_200"]


def test_estimate_is_never_shorter_than_the_longest_run():
    rows = [dict(variant="A", total_seconds=3600.0), dict(variant="KF50", total_seconds=36000.0),
            dict(variant="KF200", total_seconds=1e9)]  # fmt: skip
    e = rd.estimate(rows, workers=100, replays=1)
    assert e["cpu_hours"] == 11 and e["wall_hours"] == 10


def test_full_run_drops_kk50_and_kf200():
    for stream in rd.STREAMS:
        full = rd.variants_for(stream, full=True)
        assert "KK50" not in full and "KF200" not in full and "KK" in full and "C" in full
    assert "KF50" in rd.variants_for("cic_natural", full=True)


def test_full_run_order():
    tasks = [(s, v, seed) for _, s, v, seed in rd.full_tasks("x", (100, 101))]
    streams = [s for s, _, _ in tasks]
    assert streams.index("cic_natural") > max(i for i, s in enumerate(streams) if s.startswith("credit"))
    assert streams.index("cic_thinned") > max(i for i, s in enumerate(streams) if s == "cic_natural")
    natural = [v for s, v, _ in tasks if s == "cic_natural"][::2]
    assert natural[:7] == ["N", "A", "C", "H", "S", "KF", "KF50"]
    assert sorted(natural[7:]) == ["A10", "B", "D", "E", "KK"]
    assert {seed for *_, seed in tasks} == {100, 101} and len(tasks) == len(set(tasks))


def test_run_resumes_skipping_finished_and_redoing_partial(tmp_path):
    tiny_stream(tmp_path)
    rd.run_task((tmp_path, "credit_drift", "A", 0))
    finished = tmp_path / "runs" / "credit_drift_A_0.pkl"
    stamp = finished.stat().st_mtime_ns
    partial = tmp_path / "runs" / "credit_drift_N_0.pkl.part"
    partial.write_bytes(b"cut off")
    tasks = [(tmp_path, "credit_drift", v, 0) for v in ("A", "N")]
    rd.run_all(tmp_path, (0,), 1, tasks, expected={("credit_drift", "N"): 5.0})
    assert finished.stat().st_mtime_ns == stamp and not partial.exists()
    with open(tmp_path / "runs" / "credit_drift_N_0.pkl", "rb") as f:
        assert pickle.load(f)["error"] is None
    log = (tmp_path / "progress.log").read_text()
    assert "1 of 2 finished before" in log and "1/1 credit_drift_N_0.pkl" in log and "left" in log


def test_paired_differences_and_lost_to_drift():
    rows = [dict(stream="credit_drift", variant=v, seed=s, prequential_gmean=g, gmean_after=g)
            for v, s, g in (("C", 1, 0.9), ("A", 1, 0.8), ("C", 2, 0.7), ("A", 2, 0.75))]  # fmt: skip
    rows += [dict(stream="credit_control", variant="C", seed=1, gmean_after=0.95)]
    assert rd.paired(rows, "credit_drift", "prequential_gmean", "C", "A") == pytest.approx([0.1, -0.05])
    rd.add_control(rows)
    assert rows[0]["lost_after"] == pytest.approx(0.05) and np.isnan(rows[2]["lost_after"])


def test_alerts_count_false_positives_per_true_positive():
    y = np.array([1, 1, 0, 0, 0, 1])
    p = np.array([1, 0, 1, 1, 0, 1])
    out = rd.alerts(p, y, np.ones(6, bool))
    assert out == dict(precision=0.5, true_positives=2, false_positives=2, fp_per_tp=1.0)
    none = rd.alerts(np.zeros(6, int), y, np.ones(6, bool))
    assert np.isnan(none["precision"]) and np.isnan(none["fp_per_tp"]) and none["false_positives"] == 0
    assert rd.spread_n([0.5, np.nan, 0.7]) == "0.600 [0.500, 0.700] (2 of 3)"
