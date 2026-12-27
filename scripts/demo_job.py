"""Viva demo (Spark job, run by scripts/demo.ps1 inside the Spark image).

Streams 50,000 credit-card rows through Kafka and Spark Structured Streaming with
method C and prints, per micro-batch, live throughput, latency, alarms and
replacements. Replay: credit_drift, seed 0 (the Step 4 pilot replay, a tuning seed;
no reported result uses it). The driver first catches up on rows 0-109,999 (the
50,000-row warm-up plus 60 scored blocks) without Kafka, so that the streamed rows
110,000-159,999 contain the injected drift (row 130,214), alarms and replacements.
A producer thread sends those rows to a fresh topic at 2,500 rows/s (about half the
measured capacity). At the end the streamed predictions, alarms and replacements are
compared with the saved Step 4 run. Nothing is written to the results folders.
"""

import shutil
import threading
import time
from pathlib import Path

import numpy as np

from bd24.eval.realdata import BATCH, load_meta
from bd24.runners.codec import decode, encode
from bd24.runners.producer import replay_folder
from bd24.runners.spark import StreamDriver, method_config

STREAM, VARIANT, SEED = "credit_drift", "C", 0
START, ROWS, RATE = 110_000, 50_000, 2_500
TOPIC, BOOTSTRAP = "bd24.demo", "kafka:9092"
WORK = Path("/work/demo")


def make_topic():
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})
    if TOPIC in admin.list_topics(timeout=30).topics:
        admin.delete_topics([TOPIC])[TOPIC].result()
        while TOPIC in admin.list_topics(timeout=30).topics:
            time.sleep(0.5)
    admin.create_topics([NewTopic(TOPIC, num_partitions=1, replication_factor=1)])[TOPIC].result()
    return admin


def produce(X, y, ready: threading.Event):
    from confluent_kafka import Producer

    producer = Producer({"bootstrap.servers": BOOTSTRAP, "linger.ms": 5})
    ready.wait()
    values = encode(np.arange(START, START + ROWS), y[START : START + ROWS], X[START : START + ROWS])
    t0 = time.perf_counter()
    for i, value in enumerate(values):
        if i % 100 == 0:
            wait = t0 + i / RATE - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        while True:
            try:
                producer.produce(TOPIC, value=value)
                break
            except BufferError:
                producer.poll(0.05)
        producer.poll(0)
    producer.flush()


def main():
    from pyspark.sql import SparkSession

    t_begin = time.time()
    folder = replay_folder(SEED)
    meta = load_meta(folder, STREAM, SEED)
    X = np.asarray(np.load(folder / "streams" / f"{STREAM}_{SEED}_X.npy", mmap_mode="r"))
    y = meta["y"].astype(np.int64)
    if WORK.exists():
        shutil.rmtree(WORK)
    driver = StreamDriver(WORK / "state", START + ROWS, method_config(STREAM, VARIANT, SEED), BATCH,
                          meta["warmup"] // BATCH, save=True)  # fmt: skip
    pipeline = driver.state["pipeline"]

    print(f"[demo] catching up on rows 0-{START - 1:,} on the driver (warm-up {meta['warmup']:,} rows) ...", flush=True)
    for i, lo in enumerate(range(0, START, BATCH)):
        rows = np.arange(lo, lo + BATCH)
        driver.on_rows(rows, y[rows], X[rows], i, time.time(), {})
    driver.state["last_batch_id"] = -1  # Spark's batch IDs start at 0
    seen_events = len(pipeline.events)
    print(f"[demo] ready: {sum(e['type'] == 'replacement' for e in pipeline.events)} replacements so far. "
          f"Streaming rows {START:,}-{START + ROWS - 1:,} through Kafka at {RATE:,} rows/s; injected drift at row {meta['drift_row']:,}.", flush=True)  # fmt: skip

    make_topic()
    spark = SparkSession.builder.appName("bd24-demo").config("spark.ui.enabled", "false").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    ready = threading.Event()
    sender = threading.Thread(target=produce, args=(X, y, ready), daemon=True)
    sender.start()
    stats = dict(first=None, rows=0, latencies=[], alarms=0, error_alarms=0, replacements=0)

    def on_batch(df, batch_id):
        nonlocal seen_events
        received = time.time()
        rows = df.select("value", "timestamp").collect()
        if not rows:
            return
        seq, yb, Xb = decode([bytes(r.value) for r in rows])
        ts = [r.timestamp.timestamp() for r in rows]
        driver.on_rows(seq, yb, Xb, batch_id, received, {}, ts)
        now = time.time()
        stats["first"] = stats["first"] or received
        stats["rows"] += len(seq)
        latency = [b[1] - b[0] for b in driver.last.get("blocks", []) if b[2] and b[0]]
        stats["latencies"] += latency
        new = pipeline.events[seen_events:]
        seen_events = len(pipeline.events)
        notes = []
        for e in new:
            if e["type"] == "alarm":
                stats["alarms"] += 1
                stats["error_alarms"] += e["kind"] == "error"
                notes.append(f"ALARM ({'drift' if e['kind'] == 'error' else e['kind']}) at row {e['row']:,}")
            elif e["type"] == "replacement":
                stats["replacements"] += 1
                notes.append(f"REPLACEMENT at row {e['row']:,}")
        rate = stats["rows"] / max(now - stats["first"], 1e-9)
        lat = f"{1000 * np.median(latency):5.0f} ms" if latency else "    -   "
        print(f"[stream] batch {batch_id:3d} | rows {driver.state['next_row']:>7,} | {rate:6,.0f} rows/s | latency {lat}"
              + (" | " + "; ".join(notes) if notes else ""), flush=True)  # fmt: skip

    query = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", BOOTSTRAP).option("subscribe", TOPIC)
             .option("startingOffsets", "earliest").option("maxOffsetsPerTrigger", BATCH).load()
             .writeStream.foreachBatch(on_batch).option("checkpointLocation", str(WORK / "checkpoint")).start())  # fmt: skip
    time.sleep(3)  # let the query subscribe before rows arrive
    ready.set()
    while query.isActive and not driver.done:
        time.sleep(0.1)
    while query.isActive and query.status["isTriggerActive"]:
        time.sleep(0.05)
    query.stop()
    spark.stop()

    import pickle

    with open(folder / "runs" / f"{STREAM}_{VARIANT}_{SEED}.pkl", "rb") as f:
        saved = pickle.load(f)
    preds = driver.predictions()[START : START + ROWS]
    same = np.array_equal(preds, np.asarray(saved["predictions"], dtype=np.int8)[START : START + ROWS])
    in_window = lambda rows: [r for r in rows if START <= r < START + ROWS]  # noqa: E731
    alarms = in_window([e["row"] for e in pipeline.events if e["type"] == "alarm"])
    repl = in_window([e["row"] for e in pipeline.events if e["type"] == "replacement"])
    lat = np.array(stats["latencies"]) * 1000
    span = time.time() - stats["first"] if stats["first"] else float("nan")
    print("\n[demo] summary", flush=True)
    print(f"  streamed rows      : {stats['rows']:,} in {span:.1f} s ({stats['rows'] / span:,.0f} rows/s, producer rate {RATE:,})")
    print(f"  latency per block  : median {np.median(lat):.0f} ms, p95 {np.percentile(lat, 95):.0f} ms, max {lat.max():.0f} ms")
    print(f"  alarms             : {stats['alarms']} ({stats['error_alarms']} drift alarms, the rest class-ratio alarms)")
    print(f"  replacements       : {stats['replacements']}")
    print(f"  same as Step 4 run : predictions {'identical' if same else 'DIFFERENT'} on all {ROWS:,} rows; "
          f"alarms {'identical' if alarms == in_window(list(saved['alarms'])) else 'DIFFERENT'}; "
          f"replacements {'identical' if repl == in_window(list(saved['replacements'])) else 'DIFFERENT'}")  # fmt: skip
    print(f"  job time           : {time.time() - t_begin:.0f} s", flush=True)
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
