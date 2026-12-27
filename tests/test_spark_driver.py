"""The Spark runner's driver logic, without Spark: block alignment, skipping of
re-delivered rows, and resuming from saved state."""

import numpy as np
import pytest

from bd24.runners.local import run
from bd24.runners.spark import StreamDriver
from test_runner import config, drifting

BLOCK, WARMUP_BLOCKS = 1000, 5


def micro_batches(n, seed=0):
    """Irregular micro-batch sizes, rows shuffled inside each one."""
    rng, start, out = np.random.default_rng(seed), 0, []
    while start < n:
        stop = min(n, start + int(rng.integers(300, 2500)))
        rows = rng.permutation(np.arange(start, stop))
        out.append(rows)
        start = stop
    return out


def feed(driver, X, y, batches, first_id=0):
    for i, rows in enumerate(batches, start=first_id):
        driver.on_rows(rows.astype(np.int64), y[rows], X[rows], i, 0.0, {})


@pytest.fixture(scope="module")
def stream():
    X, y, _ = drifting(n=12_500)
    X = X.astype(np.float32)  # as in Step 4 and in the Kafka messages
    reference = run(X, y, config("C"), batch_size=BLOCK, warmup_batches=WARMUP_BLOCKS).predictions
    return X, y, reference


def test_irregular_micro_batches_give_the_local_runner_predictions(tmp_path, stream):
    X, y, reference = stream
    driver = StreamDriver(tmp_path, len(y), config("C"), BLOCK, WARMUP_BLOCKS)
    feed(driver, X, y, micro_batches(len(y)))
    assert driver.done and np.array_equal(driver.predictions(), reference.astype(np.int8))
    assert driver.state["blocks"] == 13  # 12 full blocks and a last block of 500 rows


def test_resume_after_a_crash_matches_an_uninterrupted_run(tmp_path, stream):
    X, y, _ = stream
    batches = micro_batches(len(y), seed=1)
    whole = StreamDriver(tmp_path / "whole", len(y), config("C"), BLOCK, WARMUP_BLOCKS)
    feed(whole, X, y, batches)

    first = StreamDriver(tmp_path / "cut", len(y), config("C"), BLOCK, WARMUP_BLOCKS)
    feed(first, X, y, batches[:6])
    with open(first.pred_path, "ab") as f:
        f.write(b"\x01" * 777)  # a crash in the middle of writing the next micro-batch
    resumed = StreamDriver(tmp_path / "cut", len(y), config("C"), BLOCK, WARMUP_BLOCKS)
    assert resumed.resumed and resumed.state["restarts"] == 1
    feed(resumed, X, y, batches[5:], first_id=5)  # Spark delivers the last committed batch again
    assert resumed.done and np.array_equal(resumed.predictions(), whole.predictions())
    assert sum(1 for line in open(resumed.time_path)) == len(batches) + 1  # the re-delivered batch is logged as skipped


def test_a_gap_in_the_rows_stops_the_run(tmp_path, stream):
    X, y, _ = stream
    driver = StreamDriver(tmp_path, len(y), config("C"), BLOCK, WARMUP_BLOCKS)
    rows = np.arange(0, 800)
    driver.on_rows(rows, y[rows], X[rows], 0, 0.0, {})
    later = np.arange(900, 1500)
    with pytest.raises(RuntimeError, match="rows missing"):
        driver.on_rows(later, y[later], X[later], 1, 0.0, {})


def test_a_replayed_batch_id_is_skipped(tmp_path, stream):
    X, y, _ = stream
    driver = StreamDriver(tmp_path, len(y), config("C"), BLOCK, WARMUP_BLOCKS)
    batches = micro_batches(len(y), seed=2)
    feed(driver, X, y, batches[:3])
    before = (driver.state["next_row"], driver.state["blocks"], driver.pred_path.stat().st_size)
    rows = batches[2]
    driver.on_rows(rows.astype(np.int64), y[rows], X[rows], 2, 0.0, {})  # batch 2 again
    assert (driver.state["next_row"], driver.state["blocks"], driver.pred_path.stat().st_size) == before
    assert driver.last["skipped_batch"] is True


class Killed(Exception):
    pass


@pytest.mark.parametrize("point,n", [("mid", 7), ("replacement", 1), ("save", 4), ("after_save", 5)])
def test_a_kill_at_each_point_resumes_to_identical_predictions(tmp_path, stream, monkeypatch, point, n):
    X, y, reference = stream
    batches = micro_batches(len(y), seed=3)

    def die(self, where):
        if self.kill and self.kill[0] == where and self.state["restarts"] == 0:
            raise Killed(where)

    monkeypatch.setattr(StreamDriver, "_pause", die)
    first = StreamDriver(tmp_path, len(y), config("C"), BLOCK, WARMUP_BLOCKS, kill=(point, n))
    with pytest.raises(Killed):
        feed(first, X, y, batches)
    if point == "save":
        assert (tmp_path / "state.pkl.part").exists()  # a half-written state, never read
    resumed = StreamDriver(tmp_path, len(y), config("C"), BLOCK, WARMUP_BLOCKS)
    done = resumed.state["last_batch_id"]
    feed(resumed, X, y, batches[max(done, 0):], first_id=max(done, 0))  # Spark re-delivers the uncommitted batch
    assert resumed.done and np.array_equal(resumed.predictions(), reference.astype(np.int8))
    events = [(e["type"], e["row"]) for e in resumed.state["pipeline"].events]
    whole = StreamDriver(tmp_path / "whole", len(y), config("C"), BLOCK, WARMUP_BLOCKS)
    feed(whole, X, y, batches)
    assert events == [(e["type"], e["row"]) for e in whole.state["pipeline"].events]


# ---------------------------------------------------------------- follow-up F3: votes from executors


def feed_with_votes(driver, X, y, batches, corrupt=False):
    """As Spark does in --distributed mode: votes from the members as they stand when
    the micro-batch arrives, in the micro-batch's (shuffled) row order."""
    for i, rows in enumerate(batches):
        votes = None
        if driver.scoring_next():
            votes = np.stack([m.predict(X[rows]) for m in driver.state["pipeline"].members]).astype(np.int64)
            if corrupt:
                votes = 1 - votes
        driver.on_rows(rows.astype(np.int64), y[rows], X[rows], i, 0.0, {}, votes=votes)


def aligned(n, block=BLOCK, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.permutation(np.arange(s, min(n, s + block))) for s in range(0, n, block)]


def test_executor_votes_give_identical_predictions_and_count_fallbacks(tmp_path, stream):
    X, y, reference = stream
    driver = StreamDriver(tmp_path / "a", len(y), config("C"), BLOCK, WARMUP_BLOCKS, distributed=True)
    feed_with_votes(driver, X, y, aligned(len(y)))
    assert driver.done and np.array_equal(driver.predictions(), reference.astype(np.int8))
    # 8 scored blocks: 7 full ones from the executors, the last 500-row block on the driver
    assert (driver.state["executor_blocks"], driver.state["fallback_blocks"]) == (7, 1)

    irregular = StreamDriver(tmp_path / "b", len(y), config("C"), BLOCK, WARMUP_BLOCKS, distributed=True)
    feed_with_votes(irregular, X, y, micro_batches(len(y)))
    assert np.array_equal(irregular.predictions(), reference.astype(np.int8))
    assert irregular.state["executor_blocks"] + irregular.state["fallback_blocks"] == 8
    assert irregular.state["fallback_blocks"] >= 7  # misaligned micro-batches fall back to the driver


def test_executor_votes_are_really_used(tmp_path, stream):
    X, y, reference = stream
    driver = StreamDriver(tmp_path, len(y), config("C"), BLOCK, WARMUP_BLOCKS, distributed=True)
    feed_with_votes(driver, X, y, aligned(len(y)), corrupt=True)
    assert not np.array_equal(driver.predictions(), reference.astype(np.int8))
