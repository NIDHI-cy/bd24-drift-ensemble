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
