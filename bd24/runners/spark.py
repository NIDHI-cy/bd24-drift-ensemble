"""Spark Structured Streaming runner: Kafka -> foreachBatch -> bd24.core on the driver.

    spark-submit --master local[1] --driver-memory 2g /app/bd24/runners/spark.py credit_control C 0

The ensemble runs on the Spark driver: Spark provides ingestion from Kafka and
micro-batching, not parallel learning. Every micro-batch (at most `--block` rows,
`maxOffsetsPerTrigger`) is collected to the driver, decoded and handed to the
unchanged pipeline in exact `--block`-row blocks aligned to row 0, the same
blocks as the local runner of Step 4. Warm-up blocks train only; later blocks
predict, score, detect, update weights, replace and train.

Fault tolerance: after every micro-batch the driver appends the new predictions
and the batch's timings to their files, then saves its state (pipeline, last
applied batch ID, next row, held-over rows, file lengths) to a temporary file
and renames it. Spark's checkpoint keeps the Kafka offsets. On a restart the
files are cut back to the lengths in the state, and any batch with an ID at or
below the last applied one is skipped, so a batch delivered again is never
learned twice and the resumed run gives the same predictions as an
uninterrupted one. A gap in the rows stops the run. `--no-save` turns the state
saving off, to measure its cost.

A topic filled in advance is read with the `availableNow` trigger, so the query
ends by itself after the last row. `--live` reads a topic still being filled
(end-to-end latency runs) and stops the query once it is idle.

Work files live in /work (a Docker volume); results go to BD24_DATA/step5/runs/<run>
(`--out-root` changes step5 to another folder under BD24_DATA).

`--distributed` (follow-up F3): each scored micro-batch is decoded and voted on by
the executors. The driver broadcasts the current members (the previous broadcast
is destroyed), `mapInPandas` returns every member's vote per row, and the driver
hands those votes to the unchanged pipeline step. Training, detectors and weights
stay on the driver. The rows are split into as many partitions as cores (the topic
has one partition). Executor votes are used only for a block that is exactly the
micro-batch's rows, since members change after every block; any other scored
block is voted on by the driver and counted as a fallback.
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
from bd24.eval.realdata import BATCH, SCHEDULE_RATIO, load_meta
from bd24.runners.codec import decode, topic_name
from bd24.runners.producer import replay_folder

WORK = Path(os.environ.get("BD24_WORK", "/work"))
MARKERS = DATA / "step5" / "markers"
KILL_POINTS = ("mid", "replacement", "save", "after_save")


def method_config(stream: str, variant: str, seed: int) -> Config:
    """Exactly as in Step 4 (`bd24.eval.realdata.run_task`)."""
    return Config(seed=seed, **settings_for(variant, SCHEDULE_RATIO.get(stream, 0.002)))


class StreamDriver:
    """Turns micro-batches of rows into pipeline blocks; resumable and idempotent.

    `kill` = (point, n) pauses the first process for a hard kill from outside
    (restart test): "mid" in the n-th micro-batch after its blocks are processed
    and before anything is written, "replacement" right after the n-th micro-batch
    with a member replacement is processed, "save" halfway through writing the
    state of the n-th micro-batch, "after_save" once the n-th micro-batch's state
    is saved but before Spark commits the batch (so Spark delivers it again and it
    must be skipped).
    """

    def __init__(self, work: Path, rows: int, config: Config, block: int, warmup_blocks: int,
                 save: bool = True, kill: tuple[str, int] | None = None, marker: Path | None = None,
                 distributed: bool = False):  # fmt: skip
        self.work, self.rows, self.block, self.warmup_blocks, self.save = work, rows, block, warmup_blocks, save
        self.distributed = distributed
        self.kill, self.marker = kill, marker
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_path = work / "state.pkl"
        self.pred_path, self.time_path = work / "predictions.bin", work / "timings.jsonl"
        self.resumed = self.state_path.exists()
        if self.resumed:
            with open(self.state_path, "rb") as f:
                self.state = pickle.load(f)
            self._cut(self.pred_path, self.state["predictions_bytes"])
            self._cut(self.time_path, self.state["timings_bytes"])
            self.state["restarts"] += 1
        else:
            for path in (self.pred_path, self.time_path):
                path.write_bytes(b"")  # start empty: a micro-batch may complete no block
            self.state = dict(pipeline=Pipeline(config), last_batch_id=-1, next_row=0, held=None, blocks=0,
                              micro_batches=0, replacement_batches=0, predictions_bytes=0, timings_bytes=0,
                              restarts=0, last_save_s=None, executor_blocks=0, fallback_blocks=0)  # fmt: skip
        self.done = self.state["next_row"] >= rows and self.state["held"] is None

    @staticmethod
    def _cut(path: Path, size: int) -> None:
        with open(path, "ab") as f:
            f.truncate(size)

    def _pause(self, point: str) -> None:
        """Restart test: tell the orchestrator where we are, then wait to be killed."""
        if self.kill and self.kill[0] == point and self.state["restarts"] == 0 and self.marker:
            self.marker.parent.mkdir(parents=True, exist_ok=True)
            info = dict(point=point, micro_batches=self.state["micro_batches"], next_row=self.state["next_row"],
                        last_batch_id=self.state["last_batch_id"], at=time.time())  # fmt: skip
            self.marker.write_text(json.dumps(info))
            time.sleep(3600)

    def _due(self, point: str, count: int) -> bool:
        return bool(self.kill) and self.kill[0] == point and self.kill[1] == count and self.state["restarts"] == 0

    def scoring_next(self) -> bool:
        """Whether the next block is scored (not warm-up): only then are executor votes useful."""
        return self.state["blocks"] >= self.warmup_blocks

    def on_rows(self, seq, y, X, batch_id: int, received_at: float, timings: dict, kafka_ts=None, votes=None) -> None:
        """`votes` (F3): members x rows, in the same order as `seq`, from the executors."""
        s = self.state
        if batch_id <= s["last_batch_id"]:  # delivered again after a restart: already applied
            self._finish(dict(batch_id=batch_id, skipped_batch=True, rows=int(len(seq)), received_at=received_at), [])
            return
        kafka_ts = np.zeros(len(seq)) if kafka_ts is None else np.asarray(kafka_ts, dtype=float)
        order = np.argsort(seq, kind="stable")
        seq, y, X, kafka_ts = seq[order], y[order], X[order], kafka_ts[order]
        new = seq >= s["next_row"]  # a safety net; batch IDs normally catch re-deliveries
        skipped = int((~new).sum())
        seq, y, X, kafka_ts = seq[new], y[new], X[new], kafka_ts[new]
        if votes is not None:
            votes = votes[:, order][:, new]
        # executor votes fit only a block made of exactly this micro-batch's rows, scored first
        fits = votes is not None and s["held"] is None and len(seq) == self.block
        if len(seq) and (seq[0] != s["next_row"] or (np.diff(seq) != 1).any()):
            raise RuntimeError(f"rows missing: expected row {s['next_row']}, got {seq[0]}")
        if len(seq):
            s["next_row"] = int(seq[-1]) + 1
            held = s["held"]
            s["held"] = (X, y, kafka_ts) if held is None else tuple(np.concatenate([a, b]) for a, b in zip(held, (X, y, kafka_ts)))
        started, out, blocks, scored, replaced = time.perf_counter(), [], [], 0, False
        stages = dict.fromkeys(("predict", "score", "detect", "weights", "replace", "train"), 0.0)
        pipeline = s["pipeline"]
        while s["held"] is not None and (len(s["held"][1]) >= self.block or s["next_row"] >= self.rows):
            Xh, yh, th = s["held"]
            Xb, yb, tb = Xh[: self.block], yh[: self.block], th[: self.block]
            s["held"] = (Xh[self.block :], yh[self.block :], th[self.block :]) if len(yh) > self.block else None
            if s["blocks"] < self.warmup_blocks:
                pipeline.warm_up(Xb, yb)
                out.append(np.full(len(yb), -1, dtype=np.int8))
            else:
                events_before = len(pipeline.events)
                use = votes if fits and not blocks else None
                if self.distributed:
                    s["executor_blocks" if use is not None else "fallback_blocks"] += 1
                out.append(pipeline.process(Xb, yb, votes=use).predictions.astype(np.int8))
                for k, v in pipeline.batches[-1]["stages"].items():
                    stages[k] += v
                replaced |= any(e["type"] == "replacement" for e in pipeline.events[events_before:])
                scored += len(yb)
            blocks.append([float(tb.max()) if len(tb) else None, time.time(), s["blocks"] >= self.warmup_blocks])  # newest row's Kafka time, done, scored
            s["blocks"] += 1
        process_s = time.perf_counter() - started
        s["last_batch_id"] = batch_id
        s["replacement_batches"] += replaced
        if self._due("mid", s["micro_batches"] + 1):
            self._pause("mid")
        if replaced and self._due("replacement", s["replacement_batches"]):
            self._pause("replacement")
        record = dict(batch_id=batch_id, rows=int(len(seq)), skipped_rows=skipped, scored=scored, process_s=process_s,
                      stages=stages, replaced=replaced, received_at=received_at, blocks=blocks, **timings)  # fmt: skip
        self._finish(record, out)

    def _finish(self, record: dict, out: list) -> None:
        s = self.state
        t = time.perf_counter()
        if out:
            with open(self.pred_path, "ab") as f:
                f.write(np.concatenate(out).tobytes())
        record["predictions_write_s"] = time.perf_counter() - t
        s["micro_batches"] += 1
        record["previous_save_s"] = s["last_save_s"]  # the save of this batch happens after its record is final
        record["written_at"] = time.time()
        with open(self.time_path, "ab") as f:
            f.write((json.dumps(record) + "\n").encode())
        s["predictions_bytes"], s["timings_bytes"] = self.pred_path.stat().st_size, self.time_path.stat().st_size
        if self.save:
            t = time.perf_counter()
            self._save_state()
            s["last_save_s"] = time.perf_counter() - t
            if self._due("after_save", s["micro_batches"]):
                self._pause("after_save")
        self.last = record
        self.done = s["next_row"] >= self.rows and s["held"] is None

    def _save_state(self) -> None:
        """Write to state.pkl.part, then rename: state.pkl is always a complete state."""
        data = pickle.dumps(self.state, protocol=pickle.HIGHEST_PROTOCOL)
        tmp = self.state_path.with_name("state.pkl.part")
        with open(tmp, "wb") as f:
            if self._due("save", self.state["micro_batches"]):
                f.write(data[: len(data) // 2])
                f.flush()
                self._pause("save")
                f.write(data[len(data) // 2 :])
            else:
                f.write(data)
        os.replace(tmp, self.state_path)

    def predictions(self) -> np.ndarray:
        return np.fromfile(self.pred_path, dtype=np.int8)


def executor_votes(spark, df, members, cores: int):
    """F3: decode and vote on the executors; returns (seq, y, X, kafka_ts, votes, broadcast_s)."""
    import pandas as pd

    t = time.perf_counter()
    shared = spark.sparkContext.broadcast(members)
    broadcast_s = time.perf_counter() - t

    def vote(frames):
        from bd24.runners.codec import decode as decode_rows

        ensemble = shared.value
        for frame in frames:
            values = [bytes(v) for v in frame["value"]]
            seq, _, X = decode_rows(values)
            v = np.stack([m.predict(X) for m in ensemble]).astype(np.int64) if len(values) else np.empty((len(ensemble), 0), np.int64)
            yield pd.DataFrame({"value": values, "timestamp": frame["timestamp"], "votes": [v[:, i].tobytes() for i in range(v.shape[1])]})

    source = df.select("value", "timestamp")
    if cores > 1:
        source = source.repartition(cores)
    rows = source.mapInPandas(vote, "value binary, timestamp timestamp, votes binary").collect()
    shared.destroy()
    seq, y, X = decode([bytes(r.value) for r in rows])
    votes = np.frombuffer(b"".join(bytes(r.votes) for r in rows), dtype=np.int64).reshape(len(rows), len(members)).T if rows else None
    return seq, y, X, [r.timestamp.timestamp() for r in rows], votes, broadcast_s


def parity(stream: str, variant: str, seed: int, predictions: np.ndarray, events: list[dict]) -> dict:
    """Row-for-row comparison with the saved Step 4 run of the same replay."""
    path = replay_folder(seed) / "runs" / f"{stream}_{variant}_{seed}.pkl"
    with open(path, "rb") as f:
        step4 = pickle.load(f)
    ref = np.asarray(step4["predictions"], dtype=np.int8)
    same_length = len(ref) == len(predictions)
    differ = np.flatnonzero(ref != predictions) if same_length else np.array([], int)
    alarms = [e["row"] for e in events if e["type"] == "alarm"]
    replacements = [e["row"] for e in events if e["type"] == "replacement"]
    return dict(reference=str(path), rows=len(ref), spark_rows=len(predictions), identical=same_length and len(differ) == 0,
                rows_differing=int(len(differ)) if same_length else None, first_differing=[int(i) for i in differ[:10]],
                alarms_identical=alarms == list(step4["alarms"]), replacements_identical=replacements == list(step4["replacements"]),
                alarms=len(alarms), replacements=len(replacements))  # fmt: skip


def environment(spark) -> dict:
    """CPU, memory and container limits seen from inside the container."""
    def read(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None

    cpu = next((line.split(":", 1)[1].strip() for line in (read("/proc/cpuinfo") or "").splitlines() if line.startswith("model name")), None)
    mem = next((int(line.split()[1]) * 1024 for line in (read("/proc/meminfo") or "").splitlines() if line.startswith("MemTotal")), None)
    docker = DATA / "step5" / "docker_info.json"
    conf = spark.sparkContext.getConf()
    return dict(cpu_model=cpu, cpu_count_visible=os.cpu_count(), memory_total_bytes=mem, cgroup_memory_max=read("/sys/fs/cgroup/memory.max"),
                cgroup_cpu_max=read("/sys/fs/cgroup/cpu.max"), spark_master=conf.get("spark.master"),
                spark_driver_memory=conf.get("spark.driver.memory", "default"), python=platform.python_version(),
                kernel=platform.release(), docker=json.loads(docker.read_text()) if docker.exists() else None)  # fmt: skip


def read_only(spark, args, name, work, meta, cores) -> None:
    """A query that only collects and decodes: the Kafka-to-Spark read time on its own."""
    if work.exists():
        shutil.rmtree(work)
    timings = []

    def on_batch(df, batch_id):
        t = time.perf_counter()
        rows = df.select("value").collect()
        collect_s = time.perf_counter() - t
        t = time.perf_counter()
        seq, _, _ = decode([bytes(r.value) for r in rows])
        timings.append(dict(batch_id=batch_id, rows=len(seq), collect_s=collect_s, decode_s=time.perf_counter() - t, at=time.time()))

    start = time.time()
    reader = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", args.bootstrap)
              .option("subscribe", topic_name(args.stream, args.seed)).option("startingOffsets", "earliest")
              .option("maxOffsetsPerTrigger", args.block).option("failOnDataLoss", "true").load())  # fmt: skip
    query = (reader.writeStream.foreachBatch(on_batch).option("checkpointLocation", str(work / "checkpoint"))
             .trigger(availableNow=True).start())  # fmt: skip
    query.awaitTermination()
    wall = time.time() - start
    rows = sum(t["rows"] for t in timings)
    if rows != meta["rows"]:
        raise SystemExit(f"read {rows} rows of {meta['rows']}")
    env, version = environment(spark), spark.version
    spark.stop()
    out = DATA / "step5" / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "timings.jsonl").write_text("".join(json.dumps(t) + "\n" for t in timings))
    result = dict(run=name, stream=args.stream, seed=args.seed, block=args.block, cores=cores, read_only=True, rows=rows,
                  micro_batches=len(timings), wall_seconds_this_process=wall,
                  rows_per_second_first_to_last=rows / (timings[-1]["at"] - timings[0]["at"] + timings[0]["collect_s"] + timings[0]["decode_s"]),
                  collect_ms_median=1000 * float(np.median([t["collect_s"] for t in timings])),
                  decode_ms_median=1000 * float(np.median([t["decode_s"] for t in timings])), spark=version, environment=env)  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "environment"}, indent=2), flush=True)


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
    parser.add_argument("--no-save", action="store_true", help="do not save the model state (measures its cost)")
    parser.add_argument("--live", action="store_true", help="the topic is still being filled (latency runs)")
    parser.add_argument("--read-only", action="store_true", help="only collect and decode (Kafka-to-Spark read time)")
    parser.add_argument("--kill", default="", help="restart test: point:n, point in mid, replacement, save, after_save")
    parser.add_argument("--distributed", action="store_true", help="follow-up F3: vote on the executors with mapInPandas")
    parser.add_argument("--out-root", default="step5", help="results folder under BD24_DATA (follow-up F3: followup/f3)")
    args = parser.parse_args()

    from pyspark.sql import SparkSession
    from pyspark.sql.streaming import StreamingQueryListener

    spark = SparkSession.builder.appName("bd24").config("spark.ui.enabled", "false").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    cores = spark.sparkContext.defaultParallelism
    spark.conf.set("spark.sql.shuffle.partitions", str(cores))
    name = run_name(args.stream, args.variant, args.seed, args.block, cores, args.tag)
    work = WORK / name
    if args.fresh and work.exists():
        shutil.rmtree(work)
    meta = load_meta(replay_folder(args.seed), args.stream, args.seed)
    throughput_only = args.block != BATCH
    warmup_blocks = round(meta["warmup"] / args.block) if throughput_only else meta["warmup"] // args.block
    kill = None
    if args.kill:
        point, n = args.kill.split(":")
        if point not in KILL_POINTS:
            raise SystemExit(f"--kill point must be one of {KILL_POINTS}")
        kill = (point, int(n))
    if args.read_only:
        return read_only(spark, args, name, work, meta, cores)
    driver = StreamDriver(work / "state", meta["rows"], method_config(args.stream, args.variant, args.seed), args.block,
                          warmup_blocks, save=not args.no_save, kill=kill, marker=MARKERS / f"{name}.{args.kill.split(':')[0]}.ready",
                          distributed=args.distributed)  # fmt: skip
    print(f"{name}: {'resuming at row ' + str(driver.state['next_row']) if driver.resumed else 'starting'}", flush=True)

    progress = []

    class Progress(StreamingQueryListener):
        def onQueryStarted(self, event):
            pass

        def onQueryProgress(self, event):
            p = event.progress
            progress.append(dict(batch_id=p.batchId, rows=p.numInputRows, duration_ms=dict(p.durationMs), timestamp=p.timestamp,
                                 processed_rows_per_second=p.processedRowsPerSecond))  # fmt: skip

        def onQueryIdle(self, event):
            pass

        def onQueryTerminated(self, event):
            pass

    spark.streams.addListener(Progress())

    def on_batch(df, batch_id):
        received = time.time()
        if args.distributed and driver.scoring_next() and batch_id > driver.state["last_batch_id"]:
            t = time.perf_counter()
            seq, y, X, kafka_ts, votes, broadcast_s = executor_votes(spark, df, driver.state["pipeline"].members, cores)
            timings = dict(collect_s=time.perf_counter() - t - broadcast_s, decode_s=0.0, broadcast_s=broadcast_s, executor_votes=True)
            driver.on_rows(seq, y, X, batch_id, received, timings, kafka_ts, votes=votes)
            return
        t = time.perf_counter()
        rows = df.select("value", "timestamp").collect()
        collect_s = time.perf_counter() - t
        t = time.perf_counter()
        seq, y, X = decode([bytes(r.value) for r in rows])
        kafka_ts = [r.timestamp.timestamp() for r in rows]
        decode_s = time.perf_counter() - t
        driver.on_rows(seq, y, X, batch_id, received, dict(collect_s=collect_s, decode_s=decode_s), kafka_ts)

    start = time.time()
    if not driver.done:
        reader = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", args.bootstrap)
                  .option("subscribe", topic_name(args.stream, args.seed)).option("startingOffsets", "earliest")
                  .option("maxOffsetsPerTrigger", args.block).option("failOnDataLoss", "true").load())  # fmt: skip
        writer = reader.writeStream.foreachBatch(on_batch).option("checkpointLocation", str(work / "checkpoint"))
        if args.live:
            query = writer.start()
            MARKERS.mkdir(parents=True, exist_ok=True)
            (MARKERS / f"{name}.started").write_text(str(time.time()))
            while query.isActive and not driver.done:
                time.sleep(0.05)
            while query.isActive and query.status["isTriggerActive"]:  # let the last batch commit before stopping
                time.sleep(0.05)
            query.stop()
        else:
            query = writer.trigger(availableNow=True).start()  # ends by itself after the rows present at start
            query.awaitTermination()
        if query.exception() is not None:
            raise SystemExit(f"query failed: {query.exception()}")
        if not driver.done:
            raise SystemExit(f"the stream ended at row {driver.state['next_row']} of {meta['rows']}")
    wall = time.time() - start
    env = environment(spark)
    spark_version = spark.version
    spark.stop()

    predictions, events = driver.predictions(), driver.state["pipeline"].events
    out = DATA / args.out_root / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "predictions.npy", predictions)
    shutil.copyfile(driver.time_path, out / "timings.jsonl")
    with open(out / "progress.jsonl", "a") as f:  # appended across restarts
        f.writelines(json.dumps(p) + "\n" for p in progress)
    (out / "events.json").write_text(json.dumps([{k: v for k, v in e.items() if k in ("type", "row")} for e in events]))
    result = dict(run=name, stream=args.stream, variant=args.variant, seed=args.seed, block=args.block, cores=cores,
                  throughput_only=throughput_only, warmup_blocks=warmup_blocks, state_saving=not args.no_save, live=args.live,
                  rows=meta["rows"], warmup=meta["warmup"], micro_batches=driver.state["micro_batches"],
                  blocks=driver.state["blocks"], restarts=driver.state["restarts"], wall_seconds_this_process=wall,
                  distributed=args.distributed, executor_blocks=driver.state.get("executor_blocks", 0),
                  fallback_blocks=driver.state.get("fallback_blocks", 0),
                  spark=spark_version, state_bytes=driver.state_path.stat().st_size if driver.state_path.exists() else None,
                  environment=env)  # fmt: skip
    if not throughput_only:
        result["parity"] = parity(args.stream, args.variant, args.seed, predictions, events)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "environment"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
