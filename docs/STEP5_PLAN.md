# Step 5 plan: Kafka + Spark Structured Streaming (proposal, not started)

**Goal:** run the frozen method as a real streaming system and measure throughput and micro-batch latency. This step makes no new accuracy claims.
- **Correctness test:** the Spark runner must give the same predictions as the local runner (parity).
- **Settings:** method settings stay frozen, and the batch size stays 1,000 rows.

## What runs where

All services run in Docker Compose on the development machine (Linux containers, which avoids native-Windows Spark problems).

| Part | Where | What it does |
|---|---|---|
| Kafka | container, 1 broker in KRaft mode | Topic per replay, **1 partition** (strict order) |
| Producer (`bd24/runners/producer.py`) | container | Reads a prepared replay saved in Step 4 (`*_X.npy` + `.pkl`, mounted read-only from `BD24_DATA`) and writes one message per row: key = row number (`seq`), value = row number, label and float32 features packed as bytes |
| Spark job (`bd24/runners/spark.py`) | container, Spark 3.5.x, Python 3.10, `local[N]` | `readStream` from Kafka; `foreachBatch` calls the unchanged `bd24.core` pipeline |
| Ensemble state | the Spark driver | Members, detectors, recall weights and buffers live in the driver process between micro-batches |
| Outputs | `BD24_DATA/step5/...` (outside OneDrive) | Predictions, per-batch timings and Spark progress events, one file per run; checkpoints in the same place |

`bd24/core` stays free of Spark and Kafka imports.

## How batches map to micro-batches

- **One Step 4 batch is one micro-batch.**
  - `maxOffsetsPerTrigger = 1000` with one partition and `startingOffsets = earliest`, so each micro-batch holds exactly the next 1,000 rows in order. The last one holds the remainder.
  - The topic is filled before the query starts, so every trigger finds a full batch.
- **Inside `foreachBatch`:**
  - decode the rows and sort them by `seq`;
  - check that the batch starts exactly where the previous one ended (otherwise the run stops with an error);
  - then follow the Step 4 order: warm-up batches call `warm_up`, and later ones call `process` (predict, score, detect, update weights, replace, train).
- **Labels arrive with their rows**, as in Step 4: the same stated assumption.
- **Failures:** `foreachBatch` can deliver a batch again after a failure. A failed run is restarted from the beginning with a new checkpoint, never resumed (architecture §8).
- **Two execution modes**, both measured:
  1. **Driver mode:** the whole batch is handled in the driver. This is the parity reference and likely the fastest at 1,000 rows.
  2. **Parallel scoring:** the ensemble is broadcast and rows are scored with `mapInPandas` across `N` cores, as planned in the architecture. At 1,000 rows per batch, Spark's per-task overhead may outweigh the gain. That outcome would be reported, not hidden.

## Parity test

- **Test:** for the same replay and variant, Spark predictions must equal the saved Step 4 predictions row for row, and alarms and replacements must occur at the same rows. Both runners call the same core code on identical batches, so any difference is a bug.
- **Coverage:**
  - all 9 method variants on the credit-card and CIC-thinned replays of tuning seed 0 (the pilot replays);
  - C and A on one CIC natural replay.
- **Fast check:** a small parity test on a few thousand rows runs inside the container, so it doesn't need a local pyspark install.

## Measurements

**Throughput:**
- Scored rows ÷ wall time from the start of the first scored micro-batch to the end of the last one, measured in the driver.
- Spark's own `processedRowsPerSecond` is reported beside it; it includes trigger overhead.
- The topic is filled first, so the producer is never the bottleneck.

**Micro-batch latency:**
- **Processing time per micro-batch:** Spark's `durationMs.triggerExecution` and `addBatch` from the query progress events.
  - Shown as median and 95th percentile, over scored batches only.
  - Broken down by stage using the pipeline's own timers: decode, predict, score, detect, weights, replace, train.
  - Batches with a member replacement are reported separately; they are the slow tail.
- **End-to-end latency:** time from the Kafka timestamp of a batch's last record to the moment its predictions are written.
  - Measured with the producer sending at a fixed rate, at about 50% and 80% of the measured maximum throughput.
  - Producer and Spark share one Docker host clock.
  - Reported as median and 95th percentile; growing latency means the system can't keep up at that rate.

**Scaling:** `local[1]`, `local[2]` and `local[4]` for both modes, and Kafka-to-Spark read time on its own (a query that only decodes and counts).

**What gets measured:**
- C (our method) and A (the same ensemble without drift handling), on the credit-card, CIC thinned and CIC natural replays.
- 3 replays per stream, each run once. The batch baselines are not streaming systems and are not run here; their Step 4 runtimes stand as the comparison.
- Every result records the machine, the Docker memory limit, the core count and the commit.

## Constraints and risks

- **Memory:** only about 5 GB is free when the machine is idle, and Step 4 repeatedly hit the low-memory limit.
  - Planned caps: Docker (WSL) at about 4 GB, Kafka heap at 512 MB, Spark driver at 2 GB.
  - Runs go one at a time.
  - If that isn't enough, the fix is closing other programs, not smaller batches.
- **Timing noise:** Step 4's timings varied up to 8× under memory pressure. Every measured configuration repeats on 3 replays, and the ranges are reported.
- **Docker Desktop on Windows** adds a virtualisation layer. The absolute throughput figures describe this setup, not a cluster.

## Deliverables

- `docker-compose.yml` and a Spark image Dockerfile;
- `bd24/runners/producer.py` and `bd24/runners/spark.py`;
- the parity test;
- a measurement script;
- `docs/STEP5_ANALYSIS_PLAN.md`, committed before measuring;
- results and `docs/RESULTS_STEP5.md`.

## Decisions needed before starting

1. **Replays for the measurements:**
   - use tuning seed 0 plus replays 100-102 (parity against the saved final predictions is then a strong check, and no accuracy is re-reported);
   - or keep Step 5 entirely on seed 0.
2. **Variants:** measure C and A only (proposed), or all 9 methods.
3. **Batch size:** keep 1,000 rows only (proposed), or add a throughput-only scaling run at 5,000 and 10,000 rows. That run would be clearly labelled, with no accuracy claims, because batch size is a method setting.
4. **Docker memory:** about 4 GB is proposed, which may mean closing other programs during runs.
