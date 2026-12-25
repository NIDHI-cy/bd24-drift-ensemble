"""Spark Structured Streaming runner: Kafka -> foreachBatch -> bd24.core on the driver.

    spark-submit --master local[1] --driver-memory 2g /app/bd24/runners/spark.py credit_control C 0

The ensemble runs on the Spark driver: Spark provides ingestion from Kafka and
micro-batching, not parallel learning. Every micro-batch (at most `--block` rows,
`maxOffsetsPerTrigger`) is collected to the driver, decoded and handed to the
unchanged pipeline in exact `--block`-row blocks aligned to row 0, the same
blocks as the local runner of Step 4. Warm-up blocks train only; later blocks
predict, score, detect, update weights, replace and train.

After every micro-batch the driver appends the new predictions and the batch's
timings to their files, then saves its state (pipeline, next row, held-over
rows, file lengths) atomically. Spark's checkpoint keeps the Kafka offsets. On a
restart the files are cut back to the lengths in the state and rows already
processed are skipped, so a resumed run gives the same predictions as an
uninterrupted one. A gap in the rows stops the run.

Work files live in /work (a Docker volume); results are copied to
BD24_DATA/step5/runs/<run> at the end, with a parity check against Step 4.
"""

import argparse
import json
import os
import pickle
import platform
import shutil
import time
from pathlib import Path

import numpy as np

from bd24.core.pipeline import Config, Pipeline
from bd24.eval.experiment import DATA, settings_for
from bd24.eval.realdata import BATCH, SCHEDULE_RATIO, load_meta, save_atomic
from bd24.runners.codec import decode, topic_name
from bd24.runners.producer import replay_folder

WORK = Path(os.environ.get("BD24_WORK", "/work"))


def method_config(stream: str, variant: str, seed: int) -> Config:
    """Exactly as in Step 4 (`bd24.eval.realdata.run_task`)."""
    return Config(seed=seed, **settings_for(variant, SCHEDULE_RATIO.get(stream, 0.002)))


class StreamDriver:
    """Turns micro-batches of rows into pipeline blocks; resumable.

    `on_rows` takes the decoded rows of one micro-batch in any order. Everything
    needed to continue is in `self.state`, saved after every micro-batch.
    """

    def __init__(self, work: Path, rows: int, config: Config, block: int, warmup_blocks: int):
        self.work, self.rows, self.block, self.warmup_blocks = work, rows, block, warmup_blocks
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_path = work / "state.pkl"
        self.pred_path, self.time_path = work / "predictions.bin", work / "timings.jsonl"
        self.resumed = self.state_path.exists()
        if self.resumed:
            with open(self.state_path, "rb") as f:
                self.state = pickle.load(f)
            self._cut(self.pred_path, self.state["predictions_bytes"])
            self._cut(self.time_path, self.state["timings_bytes"])
        else:
            for path in (self.pred_path, self.time_path):
                path.write_bytes(b"")  # start empty: a micro-batch may complete no block
            self.state = dict(pipeline=Pipeline(config), next_row=0, held_X=None, held_y=None, blocks=0,
                              micro_batches=0, predictions_bytes=0, timings_bytes=0, restarts=0)  # fmt: skip
        if self.resumed:
            self.state["restarts"] += 1
        self.done = self.state["next_row"] >= rows and self.state["held_X"] is None

    @staticmethod
    def _cut(path: Path, size: int) -> None:
        with open(path, "ab") as f:
            f.truncate(size)

    def on_rows(self, seq, y, X, batch_id: int, received_at: float, timings: dict) -> None:
        s = self.state
        order = np.argsort(seq, kind="stable")
        seq, y, X = seq[order], y[order], X[order]
        new = seq >= s["next_row"]  # rows of a batch delivered again after a restart are skipped
        skipped = int((~new).sum())
        seq, y, X = seq[new], y[new], X[new]
        if len(seq) and (seq[0] != s["next_row"] or (np.diff(seq) != 1).any()):
            raise RuntimeError(f"rows missing: expected row {s['next_row']}, got {seq[0]}")
        if len(seq):
            s["next_row"] = int(seq[-1]) + 1
            if s["held_X"] is not None:
                X, y = np.concatenate([s["held_X"], X]), np.concatenate([s["held_y"], y])
            s["held_X"], s["held_y"] = X, y
        started, out, process_seconds, blocks = time.perf_counter(), [], 0.0, 0
        while s["held_X"] is not None and (len(s["held_y"]) >= self.block or s["next_row"] >= self.rows):
            Xb, yb = s["held_X"][: self.block], s["held_y"][: self.block]
            rest = len(s["held_y"]) - len(yb)
            s["held_X"], s["held_y"] = (s["held_X"][self.block :], s["held_y"][self.block :]) if rest else (None, None)
            t = time.perf_counter()
            if s["blocks"] < self.warmup_blocks:
                s["pipeline"].warm_up(Xb, yb)
                out.append(np.full(len(yb), -1, dtype=np.int8))
            else:
                out.append(s["pipeline"].process(Xb, yb).predictions.astype(np.int8))
            process_seconds += time.perf_counter() - t
            s["blocks"] += 1
            blocks += 1
        t = time.perf_counter()
        if out:
            with open(self.pred_path, "ab") as f:
                f.write(np.concatenate(out).tobytes())
        s["micro_batches"] += 1
        record = dict(batch_id=batch_id, rows=int(len(seq)), skipped=skipped, blocks=blocks, process_s=process_seconds,
                      received_at=received_at, previous_save_s=s.get("last_save_s"), **timings)  # fmt: skip
        record["handled_s"] = time.perf_counter() - started
        with open(self.time_path, "ab") as f:
            f.write((json.dumps(record) + "\n").encode())
        s["predictions_bytes"], s["timings_bytes"] = self.pred_path.stat().st_size, self.time_path.stat().st_size
        save_started = time.perf_counter()
        save_atomic(self.state_path, lambda f: pickle.dump(s, f, protocol=pickle.HIGHEST_PROTOCOL))
        s["last_save_s"] = time.perf_counter() - save_started  # logged with the next micro-batch (the file is final before the save)
        self.last = record
        self.done = s["next_row"] >= self.rows and s["held_X"] is None

    def predictions(self) -> np.ndarray:
        return np.fromfile(self.pred_path, dtype=np.int8)


def parity(stream: str, variant: str, seed: int, predictions: np.ndarray, events: list[dict]) -> dict:
    """Row-for-row comparison with the saved Step 4 run of the same replay."""
    path = replay_folder(seed) / "runs" / f"{stream}_{variant}_{seed}.pkl"
    with open(path, "rb") as f:
        step4 = pickle.load(f)
    ref = np.asarray(step4["predictions"], dtype=np.int8)
    same = len(ref) == len(predictions) and bool((ref == predictions).all())
    differ = np.flatnonzero(ref != predictions) if len(ref) == len(predictions) else np.array([], int)
    alarms = [e["row"] for e in events if e["type"] == "alarm"]
    replacements = [e["row"] for e in events if e["type"] == "replacement"]
    return dict(reference=str(path), rows=len(ref), spark_rows=len(predictions), identical=same,
                rows_differing=int(len(differ)), first_differing=[int(i) for i in differ[:10]],
                alarms_identical=alarms == list(step4["alarms"]), replacements_identical=replacements == list(step4["replacements"]),
                alarms=len(alarms), replacements=len(replacements))  # fmt: skip


def run_name(stream, variant, seed, block, cores, tag="") -> str:
    return f"{stream}_{variant}_{seed}_b{block}_c{cores}" + (f"_{tag}" if tag else "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kafka + Spark Structured Streaming runner")
    parser.add_argument("stream")
    parser.add_argument("variant")
    parser.add_argument("seed", type=int)
    parser.add_argument("--block", type=int, default=BATCH, help="rows per block and per micro-batch")
    parser.add_argument("--bootstrap", default="kafka:9092")
    parser.add_argument("--tag", default="", help="added to the run name")
    parser.add_argument("--fresh", action="store_true", help="discard this run's state and checkpoint first")
    parser.add_argument("--stop-after", type=int, default=0, help="restart test: exit hard after this many micro-batches")
    args = parser.parse_args()

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("bd24").config("spark.ui.enabled", "false").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    cores = spark.sparkContext.defaultParallelism
    spark.conf.set("spark.sql.shuffle.partitions", str(cores))
    name = run_name(args.stream, args.variant, args.seed, args.block, cores, args.tag)
    work = WORK / name
    if args.fresh and work.exists():
        shutil.rmtree(work)
    meta = load_meta(replay_folder(args.seed), args.stream, args.seed)
    if meta["warmup"] % args.block:
        raise SystemExit(f"warm-up of {meta['warmup']:,} rows is not a whole number of {args.block}-row blocks")
    driver = StreamDriver(work / "state", meta["rows"], method_config(args.stream, args.variant, args.seed),
                          args.block, meta["warmup"] // args.block)  # fmt: skip
    print(f"{name}: {'resuming at row ' + str(driver.state['next_row']) if driver.resumed else 'starting'}", flush=True)
    calls_here = 0

    def on_batch(df, batch_id):
        nonlocal calls_here
        received = time.time()
        t = time.perf_counter()
        rows = df.select("value", "timestamp").collect()
        collect_s = time.perf_counter() - t
        t = time.perf_counter()
        seq, y, X = decode([bytes(r.value) for r in rows])
        decode_s = time.perf_counter() - t
        last_ts = max((r.timestamp.timestamp() for r in rows), default=None)
        driver.on_rows(seq, y, X, batch_id, received, dict(collect_s=collect_s, decode_s=decode_s, kafka_last_ts=last_ts))
        calls_here += 1
        if args.stop_after and calls_here >= args.stop_after:
            print(f"restart test: exiting hard after {calls_here} micro-batches at row {driver.state['next_row']}", flush=True)
            os._exit(17)

    start = time.time()
    if not driver.done:
        stream = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", args.bootstrap)
                  .option("subscribe", topic_name(args.stream, args.seed)).option("startingOffsets", "earliest")
                  .option("maxOffsetsPerTrigger", args.block).option("failOnDataLoss", "true").load())  # fmt: skip
        query = stream.writeStream.foreachBatch(on_batch).option("checkpointLocation", str(work / "checkpoint")).start()
        while query.isActive and not driver.done:
            time.sleep(0.1)
        if query.exception() is not None:
            raise SystemExit(f"query failed: {query.exception()}")
        query.stop()
    wall = time.time() - start
    spark_version = spark.version
    spark.stop()

    predictions, events = driver.predictions(), driver.state["pipeline"].events
    out = DATA / "step5" / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "predictions.npy", predictions)
    shutil.copyfile(driver.time_path, out / "timings.jsonl")
    result = dict(run=name, stream=args.stream, variant=args.variant, seed=args.seed, block=args.block, cores=cores,
                  rows=meta["rows"], warmup=meta["warmup"], micro_batches=driver.state["micro_batches"],
                  blocks=driver.state["blocks"], restarts=driver.state["restarts"], wall_seconds_this_process=wall,
                  python=platform.python_version(), spark=spark_version, state_bytes=driver.state_path.stat().st_size)  # fmt: skip
    if args.block == BATCH:
        result["parity"] = parity(args.stream, args.variant, args.seed, predictions, events)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
