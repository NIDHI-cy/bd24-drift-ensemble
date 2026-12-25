"""Replay a prepared Step 4 replay into Kafka, one message per row, in order.

    python -m bd24.runners.producer credit_control 0            # fill the topic as fast as possible
    python -m bd24.runners.producer cic_natural 100 --rate 20000  # rows per second, for latency runs

Reads the replay saved by Step 4 (`streams/{stream}_{seed}_X.npy` and `.pkl`):
the same rows, features and labels every Step 4 variant saw. The topic has one
partition, so Kafka keeps the row order. Runs inside the Spark image (Docker).
"""

import argparse
import time

import numpy as np
from bd24.eval.experiment import DATA
from bd24.eval.realdata import load_meta
from bd24.runners.codec import encode, topic_name

CHUNK = 10_000


def replay_folder(seed: int):
    """Seed 0 is the pilot replay; 100 and up are the final replays."""
    return DATA / ("step4_full" if seed >= 100 else "step4_pilot")


def end_offset(bootstrap: str, topic: str) -> int:
    from confluent_kafka import Consumer, TopicPartition

    consumer = Consumer({"bootstrap.servers": bootstrap, "group.id": "bd24-check", "enable.auto.commit": False})
    try:
        return consumer.get_watermark_offsets(TopicPartition(topic, 0), timeout=30)[1]
    finally:
        consumer.close()


def ensure_topic(admin, bootstrap: str, topic: str, rows: int, recreate: bool) -> bool:
    """True if the topic must be filled. A topic already holding exactly the
    replay is kept; anything else needs --recreate."""
    from confluent_kafka.admin import NewTopic

    if topic in admin.list_topics(timeout=30).topics:
        held = end_offset(bootstrap, topic)
        if held == rows and not recreate:
            return False
        if not recreate:
            raise SystemExit(f"{topic} holds {held:,} of {rows:,} rows: rerun with --recreate")
        admin.delete_topics([topic])[topic].result()
        for _ in range(60):  # deletion is asynchronous
            if topic not in admin.list_topics(timeout=30).topics:
                break
            time.sleep(1)
    new = NewTopic(topic, num_partitions=1, replication_factor=1, config={"retention.ms": "-1", "retention.bytes": "-1"})
    admin.create_topics([new])[topic].result()
    return True


def produce(stream: str, seed: int, bootstrap: str, rate: float, recreate: bool, create_only: bool = False) -> dict:
    from confluent_kafka import KafkaException, Producer  # imported here: the Kafka client exists only in the image
    from confluent_kafka.admin import AdminClient

    folder = replay_folder(seed)
    meta = load_meta(folder, stream, seed)
    X = np.load(folder / "streams" / f"{stream}_{seed}_X.npy", mmap_mode="r")
    y, n, topic = meta["y"], meta["rows"], topic_name(stream, seed)
    admin = AdminClient({"bootstrap.servers": bootstrap})
    if create_only:  # an empty topic for a live run: the Spark job subscribes before rows arrive
        ensure_topic(admin, bootstrap, topic, n, recreate=True)
        return dict(topic=topic, rows=0, note="created empty")
    if rate > 0:
        if topic not in admin.list_topics(timeout=30).topics or end_offset(bootstrap, topic) != 0:
            raise SystemExit(f"--rate fills an existing empty topic: create it first with --create-only")
    elif not ensure_topic(admin, bootstrap, topic, n, recreate):
        return dict(topic=topic, rows=n, produced=0, seconds=0.0, note="topic already holds the replay")
    producer = Producer({"bootstrap.servers": bootstrap, "enable.idempotence": True, "acks": "all",
                         "linger.ms": 20, "batch.num.messages": 10_000, "queue.buffering.max.messages": 1_000_000})  # fmt: skip
    errors = []
    start = time.perf_counter()
    for lo in range(0, n, CHUNK):
        hi = min(lo + CHUNK, n)
        values = encode(np.arange(lo, hi), y[lo:hi], X[lo:hi])
        for i, value in enumerate(values, start=lo):
            if rate > 0 and i % 100 == 0:  # keep to the schedule: row i is due at start + i / rate
                wait = start + i / rate - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            while True:
                try:
                    producer.produce(topic, value=value, on_delivery=lambda err, _: err and errors.append(err))
                    break
                except BufferError:
                    producer.poll(0.05)
            producer.poll(0)
    producer.flush()
    seconds = time.perf_counter() - start
    if errors:
        raise KafkaException(errors[0])
    held = end_offset(bootstrap, topic)
    if held != n:
        raise SystemExit(f"{topic} holds {held:,} rows after producing {n:,}")
    return dict(topic=topic, rows=n, produced=n, seconds=seconds, rows_per_second=n / seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stream")
    parser.add_argument("seed", type=int)
    parser.add_argument("--bootstrap", default="kafka:9092")
    parser.add_argument("--rate", type=float, default=0, help="rows per second; 0 = as fast as possible")
    parser.add_argument("--recreate", action="store_true", help="delete and refill an existing topic")
    parser.add_argument("--create-only", action="store_true", help="create the topic empty (live runs)")
    args = parser.parse_args()
    print(produce(args.stream, args.seed, args.bootstrap, args.rate, args.recreate, args.create_only), flush=True)


if __name__ == "__main__":
    main()
