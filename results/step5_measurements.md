# Step 5 throughput and latency

**Setup.** Host: 13th Gen Intel(R) Core(TM) i7-1355U, 12 logical CPUs, 15.7 GiB RAM, Windows-10-10.0.26300-SP0. Docker 29.9.3 (Docker Desktop, kernel 6.18.58.1-microsoft-standard-WSL2): 12 CPUs and 3.82 GiB visible (WSL 2 limit `memory=4GB`). Kafka 3.9.2 (one broker, 512 MB heap), Spark 3.5.10, driver memory 2 GB, Python 3.10.12, one job at a time. Every run's CPU, memory, Docker and Spark settings are recorded with its result (`results/step5_measurements.csv`, `result.json`).

**What runs where.** The ensemble runs on the Spark driver: Spark provides ingestion from Kafka and micro-batching, not parallel learning. Rows are processed one 1,000-row micro-batch at a time, in order, because each batch's predictions depend on the model trained on all earlier batches.

**Definitions.** Cells are median [min, max] over replays 100-102 (one run each). Throughput: scored rows / wall time from the start of the first scored micro-batch to the end of the last, measured in the driver; the topic is filled before the query starts. Spark rows/s: Spark's own `processedRowsPerSecond`, median over micro-batches. Micro-batch time: Spark's `triggerExecution` per scored micro-batch (read from Kafka, our `foreachBatch` work, offset commit); `addBatch` is the `foreachBatch` part. p95 = 95th percentile over micro-batches.


## credit_control: variants, local[1], 1,000-row micro-batches

| Variant | Throughput rows/s | Spark rows/s | Micro-batch ms, median | p95 | addBatch ms, median | median, batches with a replacement | median, without |
|---|---|---|---|---|---|---|---|
| A | 5,035 [3,606, 5,036] | 5,391 [3,817, 5,525] | 185 [181, 262] | 272 [262, 370] | 109 [107, 153] | - | 185 [181, 262] |
| C | 4,814 [3,206, 4,910] | 5,181 [3,546, 5,348] | 192 [187, 282] | 285 [280, 459] | 115 [114, 168] | 300 [194, 376] | 192 [187, 282] |
| H | 4,926 [3,344, 4,979] | 5,263 [3,559, 5,495] | 190 [182, 281] | 270 [269, 397] | 114 [110, 165] | - | 190 [182, 281] |

## cic_thinned: variants, local[1], 1,000-row micro-batches

| Variant | Throughput rows/s | Spark rows/s | Micro-batch ms, median | p95 | addBatch ms, median | median, batches with a replacement | median, without |
|---|---|---|---|---|---|---|---|
| A | 5,528 [3,691, 5,597] | 6,024 [4,016, 6,098] | 166 [164, 249] | 253 [246, 394] | 99 [99, 149] | - | 166 [164, 249] |
| C | 5,135 [3,511, 5,236] | 5,634 [3,745, 5,747] | 178 [174, 266] | 272 [268, 401] | 110 [109, 168] | 230 [218, 306] | 177 [173, 265] |
| H | 4,964 [3,511, 5,218] | 5,618 [3,774, 5,714] | 178 [175, 264] | 293 [261, 399] | 111 [108, 164] | - | 178 [175, 264] |

## cic_natural: variants, local[1], 1,000-row micro-batches

| Variant | Throughput rows/s | Spark rows/s | Micro-batch ms, median | p95 | addBatch ms, median | median, batches with a replacement | median, without |
|---|---|---|---|---|---|---|---|
| A † | 3,591 [2,326, 3,721] | 3,802 [2,976, 4,049] | 263 [247, 336] | 397 [388, 921] | 152 [148, 181] | - | 263 [247, 336] |
| C † | 3,168 [2,811, 3,169] | 3,425 [3,125, 3,472] | 292 [288, 320] | 504 [455, 571] | 188 [187, 200] | 449 [434, 453] | 287 [282, 312] |
| H | 3,376 [3,146, 4,821] | 3,584 [3,311, 5,168] | 279 [193, 302] | 423 [296, 450] | 178 [122, 190] | - | 279 [193, 302] |

## Scaling with Spark cores: local[1], local[2], local[4] (1,000-row micro-batches)

Only Kafka reading and Spark's own tasks can use more cores; the ensemble itself runs on the driver.

| Stream, variant, cores | Throughput rows/s | Micro-batch ms, median | p95 |
|---|---|---|---|
| cic_natural, A, local[1] † | 3,591 [2,326, 3,721] | 263 [247, 336] | 397 [388, 921] |
| cic_natural, A, local[2] † | 3,761 [3,553, 5,427] | 249 [169, 257] | 404 [258, 417] |
| cic_natural, A, local[4] † | 4,266 [3,526, 5,482] | 225 [166, 263] | 353 [255, 405] |
| cic_natural, C, local[1] † | 3,168 [2,811, 3,169] | 292 [288, 320] | 504 [455, 571] |
| cic_natural, C, local[2] | 4,486 [3,978, 4,498] | 203 [201, 224] | 340 [329, 399] |
| cic_natural, C, local[4] | 4,497 [2,994, 4,582] | 203 [199, 308] | 328 [316, 501] |
| cic_thinned, A, local[1] | 5,528 [3,691, 5,597] | 166 [164, 249] | 253 [246, 394] |
| cic_thinned, A, local[2] | 4,957 [4,846, 5,221] | 184 [174, 190] | 288 [267, 293] |
| cic_thinned, A, local[4] | 4,748 [3,889, 5,261] | 190 [174, 242] | 308 [268, 388] |
| cic_thinned, C, local[1] | 5,135 [3,511, 5,236] | 178 [174, 266] | 272 [268, 401] |
| cic_thinned, C, local[2] | 4,354 [3,247, 4,899] | 214 [188, 286] | 332 [285, 447] |
| cic_thinned, C, local[4] | 4,540 [3,440, 4,843] | 200 [191, 268] | 308 [276, 445] |
| credit_control, A, local[1] | 5,035 [3,606, 5,036] | 185 [181, 262] | 272 [262, 370] |
| credit_control, A, local[2] | 3,330 [3,202, 4,926] | 282 [187, 292] | 412 [292, 447] |
| credit_control, A, local[4] | 4,583 [3,334, 4,862] | 202 [188, 279] | 293 [287, 432] |
| credit_control, C, local[1] | 4,814 [3,206, 4,910] | 192 [187, 282] | 285 [280, 459] |
| credit_control, C, local[2] | 3,138 [3,046, 4,416] | 303 [204, 306] | 427 [314, 450] |
| credit_control, C, local[4] | 3,127 [2,872, 4,624] | 300 [199, 330] | 434 [295, 499] |

## Kafka-to-Spark read time on its own (a query that only collects and decodes)

| Stream, cores | Rows/s | collect ms, median | decode ms, median |
|---|---|---|---|
| cic_natural, local[1] | 5,027 [4,748, 7,013] | 62.7 [49.0, 67.1] | 1.8 [1.1, 1.8] |
| cic_natural, local[2] | 4,967 [4,804, 6,994] | 63.4 [49.3, 67.6] | 1.8 [1.1, 1.8] |
| cic_natural, local[4] | 4,963 [4,616, 7,007] | 63.2 [49.7, 67.9] | 1.8 [1.1, 1.8] |
| cic_thinned, local[1] | 6,511 [5,787, 6,854] | 52.2 [51.0, 60.1] | 1.1 [1.1, 1.2] |
| cic_thinned, local[2] | 6,530 [5,511, 6,822] | 52.0 [50.4, 59.9] | 1.1 [1.1, 1.2] |
| cic_thinned, local[4] | 6,516 [6,283, 6,761] | 51.8 [51.1, 53.4] | 1.1 [1.1, 1.1] |
| credit_control, local[1] | 5,390 [3,815, 5,958] | 57.9 [55.3, 78.4] | 1.0 [1.0, 1.8] |
| credit_control, local[2] | 5,528 [3,900, 5,889] | 58.6 [56.7, 80.5] | 1.0 [1.0, 1.7] |
| credit_control, local[4] | 5,620 [3,881, 5,977] | 57.2 [55.3, 80.5] | 1.0 [1.0, 1.9] |

## C: cost of fault tolerance (model state saved after every micro-batch, or not), local[1]

| Stream | Throughput rows/s | Micro-batch ms, median | p95 | State save ms, median | State bytes |
|---|---|---|---|---|---|
| cic_natural, state saved † | 3,168 [2,811, 3,169] | 292 [288, 320] | 504 [455, 571] | 6.1 [6.0, 6.1] | 2,185,489 [2,180,649, 2,187,811] |
| cic_natural, not saved † | 4,411 [3,110, 4,746] | 203 [188, 297] | 342 [311, 485] | 0.0 [0.0, 0.0] | - |
| cic_thinned, state saved | 5,135 [3,511, 5,236] | 178 [174, 266] | 272 [268, 401] | 3.9 [3.8, 5.4] | 1,989,405 [1,985,505, 1,989,745] |
| cic_thinned, not saved | 4,606 [2,809, 4,955] | 200 [186, 337] | 307 [284, 505] | 0.0 [0.0, 0.0] | - |
| credit_control, state saved | 4,814 [3,206, 4,910] | 192 [187, 282] | 285 [280, 459] | 2.9 [2.9, 3.9] | 1,017,454 [1,016,971, 1,063,560] |
| credit_control, not saved | 4,298 [3,214, 4,412] | 218 [211, 288] | 326 [322, 434] | 0.0 [0.0, 0.0] | - |

## C: where a micro-batch's time goes (median ms per scored micro-batch, local[1], state saved)

collect = Spark `collect()` of the batch to the driver; decode = bytes to arrays; predict, score, detect, weights, replace, train = the pipeline's own timers; predictions_write = appending predictions; save = writing the model state.

| Stream | collect | decode | predict | score | detect | weights | replace | train | predictions_write | save |
|---|---|---|---|---|---|---|---|---|---|---|
| cic_natural † | 69.1 [66.5, 74.8] | 3.5 [3.4, 3.6] | 5.9 [5.9, 6.0] | 2.1 [2.1, 2.1] | 15.2 [14.8, 15.6] | 1.0 [0.9, 1.0] | 0.0 [0.0, 0.0] | 42.1 [41.9, 42.2] | 0.2 [0.1, 0.2] | 6.1 [6.0, 6.1] |
| cic_thinned | 47.6 [47.3, 69.5] | 2.3 [2.2, 3.5] | 3.7 [3.6, 5.9] | 1.3 [1.3, 2.1] | 8.4 [8.3, 12.9] | 0.6 [0.6, 0.9] | 0.0 [0.0, 0.0] | 26.2 [26.2, 43.8] | 0.2 [0.1, 0.2] | 3.9 [3.8, 5.4] |
| credit_control | 56.0 [54.2, 78.6] | 2.2 [2.2, 3.3] | 3.5 [3.2, 5.2] | 1.4 [1.3, 2.2] | 8.4 [8.3, 12.7] | 0.7 [0.7, 1.0] | 0.0 [0.0, 0.0] | 18.3 [18.2, 31.9] | 0.2 [0.2, 0.2] | 2.9 [2.9, 3.9] |

## C: throughput-only runs at larger micro-batches (local[1])

**Throughput only, no accuracy claims.** Batch size is a method setting, frozen at 1,000 rows; at 5,000 and 10,000 rows the method's detectors, weights and replacement run on different blocks, so these runs are not the method under test.

| Stream, micro-batch | Throughput rows/s | Micro-batch ms, median | p95 |
|---|---|---|---|
| cic_natural, 1,000 rows † | 3,168 [2,811, 3,169] | 292 [288, 320] | 504 [455, 571] |
| cic_natural, 5,000 rows | 7,007 [6,063, 10,492] | 682 [459, 787] | 999 [691, 1,196] |
| cic_natural, 10,000 rows | 8,431 [8,369, 11,479] | 1,122 [854, 1,138] | 1,638 [1,188, 1,642] |
| cic_thinned, 1,000 rows | 5,135 [3,511, 5,236] | 178 [174, 266] | 272 [268, 401] |
| cic_thinned, 5,000 rows | 11,296 [6,973, 11,958] | 424 [403, 696] | 577 [530, 936] |
| cic_thinned, 10,000 rows | 13,539 [11,525, 15,146] | 712 [658, 820] | 881 [786, 1,214] |
| credit_control, 1,000 rows | 4,814 [3,206, 4,910] | 192 [187, 282] | 285 [280, 459] |
| credit_control, 5,000 rows | 10,858 [8,399, 12,138] | 452 [397, 578] | 622 [500, 713] |
| credit_control, 10,000 rows | 15,387 [10,583, 16,118] | 608 [592, 893] | 964 [743, 1,046] |

## C: end-to-end latency at a fixed producer rate (replay 100, local[1], state saved)

Time from the Kafka timestamp of the newest row in a 1,000-row block to the moment its predictions are made. It includes the time the block takes to fill at the producer's rate and Spark's trigger wait. A second-half median well above the first-half median would mean the system falls behind at that rate.

| Stream | Producer rate | Throughput rows/s | End-to-end ms, median | p95 | max | median, first half | median, second half |
|---|---|---|---|---|---|---|---|
| cic_natural | 50% of the measured maximum | 1,406 | 303 | 550 | 1,823 | 320 | 288 |
| cic_natural | 80% of the measured maximum | 2,249 | 259 | 455 | 1,758 | 256 | 266 |
| cic_thinned | 50% of the measured maximum | 2,617 | 394 | 1,209 | 3,390 | 357 | 463 |
| cic_thinned | 80% of the measured maximum | 3,305 | 47,796 | 81,311 | 84,053 | 33,360 | 69,581 |
| credit_control | 50% of the measured maximum | 2,443 | 382 | 910 | 1,417 | 439 | 354 |
| credit_control | 80% of the measured maximum | 3,251 | 10,820 | 14,422 | 15,351 | 8,023 | 13,874 |

## † Flagged runs (kept in the tables above)

A row marked † contains at least one flagged run. Flags: **memory pressure** = the run overlaps one of the three periods when Claude Code stopped the stage for low memory (from 10 minutes before the last log line ahead of the stop to when the stop was seen); **slow** = throughput under half the median of the same setting (stream, variant, cores, batch size, saving, mode) over the three replays. Windows logged no resource-exhaustion events. One run hit by the machine sleeping overnight (a 31,038 s pause) was voided and run again; only the rerun is in the tables.

| Run | Started | Rows/s | Flag |
|---|---|---|---|
| cic_natural_A_100_b1000_c1 | 2026-12-25 22:46 | 2,326 | memory pressure (stage stopped 1) |
| cic_natural_A_102_b1000_c2 | 2026-12-26 15:52 | 5,427 | memory pressure (stage stopped 3) |
| cic_natural_A_102_b1000_c4 | 2026-12-26 15:58 | 5,482 | memory pressure (stage stopped 3) |
| cic_natural_C_100_b1000_c1 | 2026-12-25 22:35 | 2,811 | memory pressure (stage stopped 1) |
| cic_natural_C_101_b1000_c1 | 2026-12-25 23:48 | 3,169 | memory pressure (stage stopped 2) |
| cic_natural_C_102_b1000_c1_nosave | 2026-12-26 16:03 | 4,746 | memory pressure (stage stopped 3) |
