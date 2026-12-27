# Step 5 results: Kafka + Spark Structured Streaming

Step 5 makes no accuracy claims. It checks that the streaming system gives the same predictions as Step 4, that it survives hard kills, and how fast it is on this machine. Settings were frozen; the plan is `docs/STEP5_PLAN.md` and the analysis plan `docs/STEP5_ANALYSIS_PLAN.md`, written before any measurement. Full tables: `results/step5_parity.md`, `results/step5_restart.md`, `results/step5_measurements.md` (per-run records in the `.csv` files, the machine in `results/step5_environment.json`).

**Setup.** Intel Core i7-1355U (12 logical CPUs), 15.7 GiB RAM, Windows 11. Docker Desktop 29.9.3 on WSL 2 with a 4 GB limit (3.82 GiB and 12 CPUs visible). Kafka 3.9.2 (one broker, one partition per replay, 512 MB heap), Spark 3.5.10 in `local[N]` mode, driver memory 2 GB, Python 3.10.12, one job at a time. Measurements ran with no uncommitted changes: 88 of the 96 runs at commit `891a516` and the last 8 at `892e1ad`, which differs from it only in `step5.py`'s handling of pauses.

**Where the learning runs.** The ensemble runs on the Spark driver. Spark provides ingestion from Kafka and micro-batching, not parallel learning: each 1,000-row micro-batch is collected to the driver and handed to the unchanged `bd24.core` pipeline, in order, because every batch's predictions depend on the model trained on all earlier batches. Parallel scoring with `mapInPandas` was not built in Step 5; follow-up F3 built and measured it (`docs/RESULTS_FOLLOWUP.md`, F3).

## Correctness

- **Parity: 115 of 115 runs identical to Step 4.** The 60 main runs (C, A and H on all five streams of replays 0, 100, 101 and 102, `local[1]`) match the saved Step 4 predictions on every row, with alarms and replacements at the same rows. So do the 55 other runs with 1,000-row blocks (`local[2]`, `local[4]`, no state saving, live, restarted). Step 4 ran on Windows with Python 3.10.0 and the Spark job on Linux with Python 3.10.12; no floating-point difference appeared.
- **Restart: passed at all four hard-kill points.** C on cic_natural, replay 0 (1,843 micro-batches, 843 alarms: 119 drift and 724 class-ratio; 108 replacements), killed with `docker kill` (SIGKILL) inside a micro-batch, right after the 20th replacement, halfway through writing the state file, and after the save but before Spark's commit. Each resumed run: 0 of 1,842,246 rows differing from the uninterrupted run, same alarm and replacement rows; the batch Spark delivered again was skipped by its ID only in the last case, as it should be.

## Speed (median [min, max] over replays 100-102, `local[1]`, 1,000-row micro-batches)

| Stream | C rows/s | A rows/s | H rows/s | C micro-batch ms, median / p95 | C, batches with a replacement |
|---|---|---|---|---|---|
| credit_control | 4,814 [3,206, 4,910] | 5,035 | 4,926 | 192 / 285 | 300 ms |
| cic_thinned | 5,135 [3,511, 5,236] | 5,528 | 4,964 | 178 / 272 | 230 ms |
| cic_natural † | 3,168 [2,811, 3,169] | 3,591 † | 3,376 | 292 / 504 | 449 ms |

- **Spark's per-micro-batch overhead dominates.** A query that only reads and decodes reaches 5,000-6,500 rows/s, only 1.1-1.6 times the full method. Per C micro-batch (median ms): Spark `collect()` 48-69, the whole pipeline 32-66 (training 18-42, detection 8-15, prediction 4-6), state save 3-6; Spark's own trigger work (offsets, planning, commit) makes up the rest of the 180-290 ms.
- **More cores do not help** (as expected with the learning on the driver): C at `local[2]` and `local[4]` gives 3,127-4,540 rows/s on credit card and CIC thinned (lower than `local[1]`) and 4,486-4,497 on CIC natural (higher, but the `local[1]` CIC natural runs are flagged). The read-only query is flat across cores (within 4%).
- **Cost of fault tolerance: about 3-6 ms per micro-batch** (state save median 2.9 ms on credit card, 3.9 ms on CIC thinned, 6.1 ms on CIC natural; state 1.0-2.2 MB), about 2% of a micro-batch. Whole-run throughput with and without saving does not separate it: without saving was slower on credit card and CIC thinned and faster on CIC natural, because run-to-run timing noise (up to about 35%) is larger than the save itself.
- **Larger micro-batches (throughput only, no accuracy claims):** 5,000 rows give 7,000-11,300 rows/s and 10,000 rows give 8,400-15,400 rows/s (medians), because Spark's fixed per-batch overhead is spread over more rows. Batch size is a method setting frozen at 1,000, so these runs are not the method under test.

## End-to-end latency (C, replay 100, producer at a fixed rate, `local[1]`)

**Summary:** the pipeline keeps up live at about 2,500 rows/s with a median end-to-end latency of 300-400 ms, and falls behind at about 3,300 rows/s.

| Stream | Producer rate | Median | p95 | First-half / second-half median | Keeps up? |
|---|---|---|---|---|---|
| credit_control | 2,455 rows/s (50%) | 382 ms | 910 ms | 439 / 354 ms | yes |
| credit_control | 3,928 rows/s (80%) | 10.8 s | 14.4 s | 8.0 / 13.9 s | no: 3,251 rows/s processed |
| cic_thinned | 2,618 rows/s (50%) | 394 ms | 1.2 s | 357 / 463 ms | yes |
| cic_thinned | 4,189 rows/s (80%) | 47.8 s | 81.3 s | 33.4 / 69.6 s | no: 3,305 rows/s processed |
| cic_natural | 1,406 rows/s (50%) | 303 ms | 550 ms | 320 / 288 ms | yes |
| cic_natural | 2,249 rows/s (below a true 80%) | 259 ms | 455 ms | 256 / 266 ms | not evidence: the rate was below a true 80% (see below) |

Latency is measured from the Kafka timestamp of the newest row of a 1,000-row block to the moment its predictions are made. Rates are percentages of the C `local[1]` throughput measured on replay 100. At 50% every stream keeps up with sub-second medians. At 80% the credit card and CIC thinned runs fall behind: with the producer sending at the same time on the same machine, the job processed about 3,300 rows/s, below the 4,900-5,200 rows/s measured from a pre-filled topic, so latency grows through the run. The CIC natural "80%" rate was below a true 80%: it came from a maximum (2,811 rows/s) measured in a run flagged for memory pressure, while the unflagged CIC natural runs reached about 3,200 rows/s. That it kept up is therefore not evidence of keeping up at 80%.

## Flagged runs (kept, marked † in the tables)

Six runs overlap one of the three periods when Claude Code stopped the measurement stage for low memory (from 10 minutes before the last log line ahead of a stop to when the stop was seen): CIC natural C and A `local[1]` on replay 100, C `local[1]` on 101, and A `local[2]`, A `local[4]` and C without saving on 102. No run was under half the median throughput of its setting, and no live run was flagged, so none was rerun. Windows logged no resource-exhaustion events. One `local[2]` run was hit by the machine sleeping overnight (a 31,038 s pause between micro-batches); it was voided and run again, and only the rerun is reported.

## Limits

- One laptop under Docker Desktop: absolute numbers describe this setup, not a cluster. Timing varied by up to about 35% between replays of the same setting, which is why every figure is a median with its range.
- The ensemble runs on one driver thread, so Spark's cores cannot speed up learning. The result is a correct, restartable streaming system whose throughput at 1,000-row micro-batches is bounded mainly by Spark's per-micro-batch overhead.
