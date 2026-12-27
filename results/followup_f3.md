# Follow-up F3: distributed scoring

**Follow-up experiment**, separate from the Step 3-5 results, which are unchanged. Plan: `docs/FOLLOWUP_PLAN.md` (F3, reduced).

Votes are computed on the Spark executors (`mapInPandas`, members broadcast every scored micro-batch); training, detectors and weights stay on the driver. A block that is not exactly one micro-batch is voted on by the driver (fallback).

## Parity (C, seed 0, local[1], against Step 4)

| Stream | Parity | Rows differing | Executor blocks | Driver fallback blocks |
|---|---|---|---|---|
| credit_control | identical | 0 | 200 | 1 |
| credit_drift | identical | 0 | 200 | 1 |
| cic_thinned | identical | 0 | 1,029 | 1 |
| cic_thinned_drift | identical | 0 | 1,029 | 1 |
| cic_natural | identical | 0 | 1,477 | 1 |

## Throughput (C, replay 100, 1,000-row micro-batches, state saving on)

Driver mode = the Step 5 run on the same replay, stream and cores. Ratio = distributed / driver throughput.

| Stream | Cores | Driver rows/s | Distributed rows/s | Ratio | Trigger ms, median (driver / distributed) | Trigger ms, p95 (driver / distributed) | Read + votes ms, median (driver / distributed) | Broadcast ms | Fallback blocks | Parity | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| credit_control | 1 | 4,910 | 1,943 | 0.40 | 187 / 462 | 280 / 661 | 60 / 251 | 5.8 | 1 | identical | - |
| credit_control | 2 | 3,046 | 1,814 | 0.60 | 306 / 492 | 450 / 766 | 91 / 297 | 5.1 | 1 | identical | - |
| credit_control | 4 | 2,872 | 1,713 | 0.60 | 330 / 554 | 499 / 669 | 97 / 367 | 5.1 | 1 | identical | - |
| cic_thinned | 1 | 5,236 | 2,258 | 0.43 | 174 / 418 | 268 / 571 | 53 / 231 | 4.6 | 1 | identical | - |
| cic_thinned | 2 | 4,354 | 1,858 | 0.43 | 214 / 493 | 332 / 779 | 62 / 290 | 4.7 | 1 | identical | - |
| cic_thinned | 4 | 4,540 | 1,782 | 0.39 | 200 / 545 | 308 / 654 | 60 / 351 | 4.6 | 1 | identical | low memory |
| cic_natural | 1 | 2,811 | 2,162 | 0.77 | 320 / 440 | 571 / 613 | 84 / 229 | 4.8 | 1 | identical | low memory |
| cic_natural | 2 | 3,978 | 1,892 | 0.48 | 224 / 499 | 399 / 695 | 60 / 287 | 4.6 | 1 | identical | low memory |
| cic_natural | 4 | 2,994 | 1,731 | 0.58 | 308 / 560 | 501 / 727 | 82 / 351 | 4.7 | 1 | identical | low memory |

Flag: host free memory below 1.0 GB at the start or end of the run (rule fixed before the runs). A run with a pause over 60 s between micro-batches is void and rerun by the stage.
