# Step 5 analysis plan (written before any measurement run)

Step 5 makes no accuracy claims. It tests that the Kafka + Spark system gives the same predictions as Step 4, that it survives hard kills, and how fast it is on this machine. Settings stay frozen; the batch size stays 1,000 rows except in the labelled throughput-only runs.

## Checks (a failure stops the work)

| Check | Runs | Pass |
|---|---|---|
| Parity | C, A, H x 5 streams x replays 0, 100, 101, 102 (60 runs, `local[1]`, state saved) | predictions identical to Step 4 on every row; alarms and replacements at the same rows |
| Parity, other settings | every other run with 1,000-row blocks: `local[2]`, `local[4]`, no state saving, live, restarted | as above |
| Restart | C, cic_natural, replay 0, four hard kills (`docker kill`): mid, replacement, save, after_save | identical to the uninterrupted run on every row; one restart; one batch skipped by its ID for after_save, none otherwise |

## Measurements

Replays 100-102 of credit_control, cic_thinned and cic_natural, one run each, one job at a time. Cells: median [min, max] over the three replays. No p-values.

| Table | Runs |
|---|---|
| Variants | C, A, H at `local[1]` (the parity runs) |
| Scaling | C and A at `local[1]`, `local[2]`, `local[4]` |
| Kafka read time on its own | a query that only collects and decodes, `local[1]`, `local[2]`, `local[4]` |
| Cost of fault tolerance | C at `local[1]` with and without saving the state after each micro-batch |
| Stage breakdown | C at `local[1]`: collect, decode, predict, score, detect, weights, replace, train, predictions write, state save |
| Throughput only | C at 5,000 and 10,000 rows per micro-batch, `local[1]`; labelled throughput-only, no accuracy claims |
| End-to-end latency | C on replay 100, `local[1]`, producer at 50% and 80% of the C `local[1]` throughput measured on replay 100 |

## Definitions

- **Throughput:** scored rows / wall time from the start of the first scored micro-batch to the end of the last, measured in the driver. The topic is filled before the query starts, so the producer is never the bottleneck. Spark's `processedRowsPerSecond` (median over micro-batches) is shown beside it.
- **Micro-batch time:** Spark's `triggerExecution` per scored micro-batch, median and 95th percentile; `addBatch` (the `foreachBatch` part) beside it. Micro-batches with a member replacement are shown separately.
- **Stage times:** the driver's and pipeline's own timers, median per scored micro-batch.
- **State save cost:** the difference in throughput and micro-batch time between C with and without saving, plus the median save time and the state size.
- **End-to-end latency:** time from the Kafka timestamp of the newest row of a 1,000-row block to the moment its predictions are made; median, 95th percentile and maximum, and the medians of the first and second halves of the stream (a rising second half means the system falls behind at that rate). Producer and Spark share the Docker host clock.
- **Environment:** host CPU, RAM and OS, Docker version, CPUs and memory visible to Docker, the WSL 2 limit, the container's memory, the Spark master and driver memory, and the commit, recorded with every result.

## What the results can and cannot say

- The ensemble runs on the Spark driver: Spark provides ingestion and micro-batching, not parallel learning. Flat scaling with more cores is the expected outcome and is reported as it comes out.
- One machine, Docker Desktop on Windows: the absolute numbers describe this setup, not a cluster. Timing noise from other programs on the machine is shown by the ranges.
- Parallel scoring with `mapInPandas` was not built, so no result about it is reported.
