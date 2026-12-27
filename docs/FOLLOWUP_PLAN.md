# Follow-up experiments F1-F3 (plan, written and committed before any run)

These are **follow-up** experiments, labelled "follow-up" in every file name, table and heading. They are kept separate from the main results of Steps 3-5, which do not change: the new code paths are off by default, the default settings must reproduce Step 4's predictions exactly (checked, see "Correctness checks"), and outputs go to `BD24_DATA/followup/` and `results/followup_*`, never to the Step 3-5 files. Write-up: `docs/RESULTS_FOLLOWUP.md`.

Order: F1, then F2, then F3 (only if time allows). Commit after each. Seeds: 0-7 for choosing settings, 100-114 for reporting; 2 workers for local runs.

## F1. Precision on credit card (priority)

**Settings compared, for A and C** (all other settings frozen as in Step 4):

| Name | Oversampling (minority : majority after oversampling) | Decision |
|---|---|---|
| R1 (current) | 1:1 (`oversample_ratio` 1.0) | weighted vote, as now |
| R4 | 1:4 (0.25) | weighted vote |
| R10 | 1:10 (0.10) | weighted vote |
| R20 | 1:20 (0.05) | weighted vote |
| T | 1:1 | threshold chosen on the warm-up |

- The ratio applies wherever the method oversamples: every batch's training and C's warm starts of new members.
- **Threshold (T).** The ensemble's score for a record is the members' probabilities of fraud, averaged with the members' fraud-class voting weights: s = sum_m w_m p_m(fraud) / sum_m w_m. A record is flagged if s >= t. (A threshold on the share of votes would barely move, because the members are near-copies; Step 3 measured 99.6-99.7% agreement.)
  - **Choosing t on the warm-up only:** during the warm-up, each block from the 11th on (after 10,000 rows) is scored by the current ensemble *before* it is trained on, without changing anything. When the warm-up ends, t is set to the score that maximises F1 on those scores (candidates: every distinct score; ties go to the highest t). If they contain no fraud, t = 0.5. Nothing after the warm-up is used, and t then stays fixed.
  - The member votes used for recall weights and detectors are unchanged; only the ensemble's final decision uses t.
- **Streams:** credit_control and credit_drift.
- **Tuning:** seeds 0-7. Replays 1-7 are new, built with the unchanged Step 4 builder into `BD24_DATA/followup/streams` (seed 0 rebuilt there too and checked identical to the pilot replay).
- **Selection rule (applied to C; the same setting is then used for A):** for each setting, take the mean over the 8 seeds and both streams of prequential G-mean and of precision. Let G* be the best mean G-mean. Settings with mean G-mean >= G* - 0.02 are eligible; among them the one with the highest mean precision is chosen. A tie (precision within 0.005) goes to the setting closest to the current one, in the order R1, R4, R10, R20, T.
- **Report, once, on seeds 100-114**, both credit streams: C and A with the chosen setting, against Step 4's saved runs of N, KF50, and C and A at R1 (same replays, not rerun). Metrics over the scored rows: prequential G-mean, fraud recall, precision, false alerts per fraud caught (false positives / true positives) and false-positive rate. Median [min, max] over the 15 replays, plus paired differences per replay against KF50 and against C at R1, with the number of replays where each side is better. No p-values. The tuning table (all five settings, seeds 0-7) is reported beside it.

## F2. Delayed labels

- **Delay k:** 0 (current), 10,000 and 50,000 rows.
- **Definition:** every prediction is still scored against its true label at once (that is the evaluation, not the method). The method itself gets a row's label only k rows after the row was predicted: block b's labels are used for training, detectors, recall weights, replacement decisions and C's internal G-mean only after block b + k/1,000 has been predicted. Warm-up labels count as labelled history and are available at once. The last k labels of a stream are never used.
- **KF50 with delay k:** it still retrains every 50 batches on the latest warm-up-sized window, but the window ends k rows before the current batch (only labelled rows).
- **Runs:** A, C and KF50 on credit_control and cic_thinned, seeds 100-114.
  - k = 0 for A and C is run again with the new code and must be identical to Step 4 on every row.
  - KF50 at k = 0 is the Step 4 run (same replays); it is rerun on seed 100 only, as an identity check, to save about 2 CPU-hours.
  - **Added after F1 (approved 2026-12-26, before any F2 run):** C at 1:20, the setting F1 chose, on credit_control for every k (0, 10,000, 50,000), seeds 100-114, so the practical setting is tested too. Its k = 0 runs must be identical to the F1 final runs of the same replays.
- **Report:** prequential G-mean, fraud/attack recall and precision per k (also false positives per true positive), median [min, max] over the 15 replays, and paired differences against k = 0 per replay.

## F3. Distributed scoring (if time allows after F1 and F2)

- **Design:** in each micro-batch the members are broadcast from the driver (`sparkContext.broadcast`, refreshed after every update; the previous broadcast is released), and the micro-batch's rows are scored on the executors with `mapInPandas`, giving every member's vote per row. The driver collects the votes with their row numbers and passes them to the unchanged pipeline step in place of computing them itself. Training, detectors and weights stay on the driver. A micro-batch that does not line up with one 1,000-row block falls back to scoring on the driver (counted and reported).
- **Parity:** C, replay 0, all five streams, against Step 4, row for row (predictions, alarms, replacements). **If any row differs, stop and report.**
- ~~Throughput: C at `local[1]`, `local[2]` and `local[4]`, replays 100-102 of credit_control, cic_thinned and cic_natural.~~ Reduced on 2026-12-27, before any F3 run; see below.
- **Throughput (reduced, approved 2026-12-27):**
  - Runs: C on replay 100 only, for credit_control, cic_thinned and cic_natural, at `local[1]`, `local[2]` and `local[4]`: 9 runs.
  - Settings: the Step 5 definitions and settings (1,000-row micro-batches, state saving on, not live).
  - Comparison: each run against Step 5's driver-mode run on the same replay, stream and core count. The table shows throughput (rows/s), median and p95 trigger time, and the ratio of distributed to driver mode.
  - Kafka is started again for F3 and shut down afterwards.
- **Driver fallback:** the number of micro-batches scored on the driver instead of the executors is counted in every run, parity and throughput, and reported.
- **Reporting:** the result is reported whatever it is, including if distributed scoring is slower than driver mode. In Step 5, scoring took about 4 ms of a roughly 200 ms micro-batch, so a slowdown is the expected outcome.

## Correctness checks (a failure stops the work)

- Default settings (R1, no threshold, k = 0) reproduce the saved Step 4 predictions, alarms and replacements on every row: unit tests on the pilot replays, and every k = 0 run in F2.
- The threshold is set only from warm-up data (unit test: changing rows after the warm-up does not change t).
- With k > 0, no label is used before its row plus k has been predicted (unit test with a tracking stream).

## Runtime estimates (2 workers; Step 4 runtimes: credit A 5 s, C 8 s, KF50 32 s; CIC thinned A 29 s, C 40 s, KF50 495 s)

| Part | Work | Estimate |
|---|---|---|
| F1 code and tests | ratio already a setting; threshold mode | about 1 hour |
| F1 runs | build 14 replays (seeds 0-7); 160 tuning runs; 60 final runs | about 30 minutes |
| F2 code and tests | label-delay queue in the pipeline, delay in KF50 | about 1-2 hours |
| F2 runs | 30 KF50 runs on CIC thinned at about 500 s dominate; about 20,000 CPU-seconds in all (C at 1:20 adds 45 credit runs, about 10 minutes) | about 3 hours |
| F3 code and tests | broadcast and `mapInPandas` scoring | about 2 hours |
| F3 runs | parity on 5 streams (about 1 hour); 9 throughput runs (reduced; about 1-2 hours) | about 2-3 hours |
