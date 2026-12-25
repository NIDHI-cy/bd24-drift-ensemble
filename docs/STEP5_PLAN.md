# Step 5 plan: Kafka + Spark Structured Streaming (approved 2026-12-25)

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
- **Failures:** `foreachBatch` can deliver a batch again after a failure. A failed run resumes from its saved state (see "Model state and restarts"); this replaced the first draft's rule of restarting from the beginning.
- **Execution mode:** driver mode only. The whole batch is handled in the driver; this is the parity reference.
  - *Not built:* parallel scoring with `mapInPandas` (the ensemble broadcast and rows scored across `N` cores) was proposed as an optional extra and was not built in this step.
- **Trigger:** a topic filled in advance is read with `Trigger.AvailableNow`, so the query ends by itself after the last row; nothing interrupts it. Live latency runs use the default trigger and stop the query once it is idle.

## Parity test

- **Test:** for the same replay and variant, Spark predictions must equal the saved Step 4 predictions row for row, and alarms and replacements must occur at the same rows. Both runners call the same core code on identical batches, so any difference is a bug.
- **Coverage (approved decisions 1 and 2, which replace the first draft):** C, A and H on all five streams of replays 0, 100, 101 and 102 (60 runs). Every other run with 1,000-row blocks (more cores, no state saving, live, restarted) is checked the same way.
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
- C (our method) and A (the same ensemble without drift handling), on the credit-card, CIC thinned and CIC natural replays; H at `local[1]` too, from its parity runs.
- C with and without saving the model state after each micro-batch, so the cost of fault tolerance is reported separately.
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

## Decisions (approved)

1. **Replays:** tuning seed 0 first, then final replays 100, 101 and 102. Parity means the Spark predictions match Step 4's saved predictions row for row on all four.
2. **Variants:** C, A and H only, for parity and for the measurements.
3. **Batch size:** 1,000 rows for parity and all main measurements. In addition, throughput-only runs at 5,000 and 10,000 rows per batch, for C only. They are labelled as throughput-only everywhere, and no accuracy claim is made from them: batch size is a method setting, frozen at 1,000.
4. **Memory:** Docker is limited to 4 GB through the WSL 2 limit in `C:\Users\honey\.wslconfig` (`[wsl2] memory=4GB`). It applies to every WSL 2 distro and takes effect at the next WSL start. Docker reports 4.1 GB total.

## Where the learning runs

- **The ensemble runs on the Spark driver.** Spark provides ingestion from Kafka and micro-batching, not parallel learning.
  - Every micro-batch is collected to the driver (1,000 rows) and handed to the unchanged `bd24.core` pipeline in one Python process.
  - Spark's cores are used only for reading and decoding.
- **Scaling:** `local[1]`, `local[2]` and `local[4]` are reported as they come out, even if they are flat. Flat results are the expected outcome of this design, not a failure.
- **Parallel scoring** with `mapInPandas` (the second mode above) is an optional extra in step (e), measured only for throughput. Parity applies to the driver mode.

## Model state and restarts

- **After every micro-batch, the driver saves its state:** the pipeline (members, detectors, weights, buffers), the next expected row and any rows held over. It is written to a temporary file and then renamed, so it is never half written.
  - Predictions and per-batch timings are appended to their own files before the state is saved, and the state records how long they were.
  - On restart, both files are cut back to the lengths the state records.
- **Spark's checkpoint** keeps the Kafka offsets. On restart the query continues from the last committed offset.
  - Rows the state shows as already processed are skipped, so a batch delivered again after a failure is not learned twice.
  - A gap (rows missing) stops the run with an error.
- **Micro-batches are aligned to Step 4 batches** by row number, not by trust in Spark's batch boundaries.
  - Rows are processed in exact 1,000-row blocks starting at row 0; a partial block waits in the state for the next micro-batch.
  - In a normal run every micro-batch is exactly one block. Micro-batches of any other size are counted and reported.
- **Idempotency:** the state also records the ID of the last micro-batch it applied. A batch with an ID at or below it is skipped on restart (Spark delivers it again when the state was saved but the batch was not yet committed). The row check above stays as a second safety net.
- **Restart test (step c):** C on cic_natural, replay 0 (the most replacements, 108).
  1. The Spark container is killed hard with `docker kill` (SIGKILL) at each of four points, one run per point: inside a micro-batch after its block was learned in memory and before anything was written (micro-batch 600); right after the micro-batch with the 20th replacement; halfway through writing the state file (micro-batch 1,000); after the state was saved but before Spark committed the batch (micro-batch 1,200).
  2. It is started again with the same checkpoint and state.
  3. Pass: predictions, alarm rows and replacement rows identical to the uninterrupted run on every row, one restart, and exactly one batch skipped by its ID in the last case (none in the others).
- This replaces the architecture's earlier rule ("restart from the beginning; do not resume").

## Pinned versions

| Component | Version |
|---|---|
| Docker engine (Docker Desktop, WSL 2) | 29.9.3 |
| Kafka | `apache/kafka:3.9.2` (KRaft, one broker) |
| Spark | `apache/spark:3.5.10-scala2.12-java17-python3-ubuntu` (Ubuntu 22.04, Java 17) |
| Spark Kafka connector | `spark-sql-kafka-0-10_2.12` 3.5.10, `kafka-clients` 3.4.1, `commons-pool2` 2.11.1 |
| Python (in the image) | 3.10.12 |
| Python packages (as in Steps 1-4) | numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, river 0.22.0, pandas 2.3.3, pyarrow 23.0.1 |
| Producer client | confluent-kafka 2.16.2 |

Step 4 ran on Windows with Python 3.10.0; the image runs Linux with Python 3.10.12 and the same package versions. If parity fails because of platform floating-point differences, the run stops and the difference is reported, without loosening the test.

## Build order

Commit after each step.
1. **(a)** Docker setup and producer.
2. **(b)** Spark job, with parity on seed 0 for C. **Stop and report the parity result.**
3. **(c)** Restart test.
4. **(d)** Remaining parity runs: C, A and H on seeds 0 and 100-102.
5. **(e)** Throughput and latency runs.
