# BD-24 Architecture

Status: steps 1 and 2 of the build order are done, and step 3 except its final experiments; the rest is planned. Numbers marked (default) are starting values to tune on the warm-up segment, not results.

## 1. Main idea

All learning logic lives in a plain Python package with no Spark or Kafka imports. Two thin runners drive it:

| Runner | Used for |
|---|---|
| **Local** (plain Python loop) | Tests, tuning, ablations, G-mean / recall / recovery results over many seeds |
| **Spark** (Kafka + Structured Streaming) | The actual system; throughput and micro-batch latency results |

Both cut the stream into identical micro-batches and call the same steps, so a parity test can check that they give the same predictions.

## 2. Data flow

```mermaid
flowchart LR
  RAW[Raw CSVs] --> PREP[Prepare: clean, scale, order]
  PREP --> INJ[Inject drift]
  INJ --> STREAM[(stream.parquet)]
  INJ --> LOG[(drift_log.json)]
  STREAM --> PROD[Replay producer] --> KAFKA[[Kafka topic]]
  KAFKA --> SPARK[Structured Streaming foreachBatch]
  STREAM --> LOCAL[Local runner]
  SPARK --> CORE[Core: ensemble, detectors, policy, metrics]
  LOCAL --> CORE
  CORE --> OUT[(runs/run_id/)]
  LOG --> EVAL[Evaluation and plots]
  OUT --> EVAL
```

Message schema: `seq` (int64, position in stream), `features` (array of float), `label` (int), `produced_at` (timestamp). Labels are assumed to arrive with the record; label delay is out of scope and should be stated as a limitation.

## 3. What happens in each micro-batch

The order matters: scoring always uses state from before the batch.

1. **Sort** the batch by `seq`.
2. **Predict** with every member, then combine by weighted vote. *(Spark: ensemble is broadcast, rows are scored in parallel with `mapInPandas`.)*
3. **Score**: update prequential metrics from the true labels.
4. **Detect**: feed the ensemble's errors to the drift detectors in `seq` order.
5. **Update weights**: update each member's per-class recall.
6. **Replace**: if drift fired, drop buffered rows from before the change point and swap out the weakest members. New members learn this batch in their warm start.
7. **Train**: each other member randomly oversamples the batch, then does an incremental update. *(Spark: batch is broadcast, one task per member.)*
8. **Log** metrics, events and stage timings.

**Assumption:** labels arrive immediately, with their records. In practice fraud labels can take weeks, which would delay detection and recovery.

`save_events` in `bd24/runners/local.py` writes `events.json`: every alarm (row, detector, class, estimated and used change point), every replacement (alarm row, row where it takes effect, detector, class, members replaced and their scores, new members, agreement before and after), skipped training, and duplication changes in variant G.

State (models, recalls, detectors, buffer) is held on the driver. It is small, and detectors need strictly ordered input.

## 4. Core components

### Ensemble members
- 10 members (default), each an incremental logistic regression (`SGDClassifier` with `partial_fit`), behind a small interface so another learner can be swapped in.
- The learning rate is constant (default 0.01). A decaying rate would stop the baselines adapting after a drift and make our method look better than it is.
- Diversity currently comes only from a different seed and oversampling draw per member.
- **Members are near-copies.** They agree on 99.7% of records, so recall voting changes nothing compared with uniform voting, and one SGD model with the same oversampling does as well as all ten.
- **Random feature subsets were tested and rejected as the default** (`feature_fraction`, still configurable). Eight seeds, 60,000 rows, 30 features of which 10 informative, 1% minority, 60% of features per member (`results/part0_subsets.csv`):

  | Prequential G-mean | No drift, subsets on | No drift, off | Abrupt, on | Abrupt, off |
  |---|---|---|---|---|
  | Uniform voting | 0.863 | 0.896 | 0.854 | 0.884 |
  | Recall voting | 0.862 | 0.896 | 0.854 | 0.884 |
  | Single SGD | 0.834 | 0.897 | 0.828 | 0.885 |

  Subsets lowered agreement to 89% but made every method worse on all 8 seeds, and recall voting still gained nothing. Members can only differ usefully once replacement gives them different training histories; variants B and C test that.

### Random oversampling
- Duplicates minority rows of the current batch, with replacement, up to a target ratio (default 1:1).
- With one or a few minority rows, those rows alone are duplicated up to the target.
- With none, draw from a buffer of the latest 100 minority rows instead. If no minority row was ever seen, train on the majority only. If an alarm emptied the buffer, skip training on that batch and log it: majority rows alone would push members towards the majority. After a drift this buffer still holds old-concept rows: at 0.2% minority it spans about 50 batches, and about 13.5% of 1,000-row batches have no minority row.
- Applied to training data only, after prediction and scoring.

### Class-weighted voting
For member *m* and class *c*, keep a recall `r[m,c]` with exponential fading, updated only when a true sample of class *c* arrives, so the majority cannot dilute it. A Beta(1,1) prior gives the first members a neutral 0.5.

A **replacement member** starts at the survivors' average recall, counted as *k* records of each class, and its own results are then blended in. *k* = 3, 5, 10 and 20 were compared for variant C on seeds 0-7: mean G-mean after the drift differed by at most 0.0007, and no value beat 5 on average by more than 0.00005, so it stays at 5.

```
score(c) = sum over m of r[m,c] * [member m predicts c]
prediction = argmax score(c)
```

Known weakness: a member that always predicts "fraud" has perfect fraud recall, so it votes fraud with full weight. We therefore also test a variant that multiplies the weight by the member's own G-mean, which is close to 0 for such a member.

### Drift detectors
Implemented in `bd24/core/detectors.py` on river 0.22.0 (pinned).
- ADWIN and Page-Hinkley behind one interface, **one detector per true class**, fed record by record with the ensemble's 0/1 errors. Rows must strictly increase, so oversampled duplicates are rejected.
- Only **rising** error raises an alarm. river's ADWIN also fires on improvement and then drops its window; that restarts the detector without an alarm.
- **ADWIN and Page-Hinkley only raise the alarm. A separate split method estimates the change point:** the most likely split of the stored errors into two constant rates. Both detectors' own estimates reached far back into the old concept.
- **ADWIN's deltas (1e-16 for the majority, 0.8 for the minority) are tuned sensitivities with no formal guarantee.** At 0.8, ADWIN's false-alarm bound means nothing; false alarms are measured instead.
- An alarm resets all class detectors, which then ignore the stream for 30 minority records (default).
- A separate **ratio detector** (ADWIN on "is this a minority record?") is log-only and never replaces members.

Settings were chosen on seeds 0-7 and checked on seeds 20-27, on variant A's errors (`bd24/eval/detection.py`, `results/part1_*.csv`). Cells are found / delay / late / change-point error. Delay, error and A's recovery are in minority records. "Late" means the alarm came after A had recovered. A positive error means the change was dated too late (new records thrown away), a negative one too early (old records kept).

| Ratio | Drift | Severity | A recovers | ADWIN | Page-Hinkley |
|---|---|---|---|---|---|
| 1% | Abrupt | Mild | 16 | 1/8, 28, 1, +1 | 1/8, 28, 1, +1 |
| 1% | Abrupt | Medium | 27 | 8/8, 8, 0, -1 | 8/8, 7, 0, -1 |
| 1% | Abrupt | Severe | 25 | 8/8, 8, 0, -1 | 8/8, 7, 0, -1 |
| 1% | Abrupt | **Both classes** | 25 | 8/8, 6, 0, 0 | 8/8, 10, 0, -1 |
| 1% | Gradual | Mild | 45 | 2/8, 97, 2, +30 | 1/8, 45, 1, +11 |
| 1% | Gradual | Medium | 105 | 6/8, 42, 0, +24 | 5/8, 39, 0, +21 |
| 1% | Gradual | Severe | 114 | 8/8, 32, 0, +20 | 8/8, 31, 0, +17 |
| 1% | Gradual | **Both classes** | 108 | 7/8, 48, 0, +30 | 8/8, 50, 0, +29 |
| 0.2% | Abrupt | Mild | 25 | 4/8, 40, 2, +37 | 6/8, 52, 5, +46 |
| 0.2% | Abrupt | Medium | 92 | 8/8, 18, 1, +11 | 8/8, 22, 1, +9 |
| 0.2% | Abrupt | Severe | 148 | 8/8, 12, 0, +6 | 8/8, 9, 0, -3 |
| 0.2% | Abrupt | **Both classes** | 110 | 8/8, 7, 0, +5 | 8/8, 10, 0, +7 |
| 0.2% | Gradual | Mild | 79 | 5/8, 101, 3, +89 | 5/8, 63, 4, +61 |
| 0.2% | Gradual | Medium | 162 | 8/8, 36, 0, +26 | 8/8, 34, 0, +25 |
| 0.2% | Gradual | Severe | 193 | 8/8, 27, 0, +20 | 8/8, 30, 0, +21 |
| 0.2% | Gradual | **Both classes** | 187 | 8/8, 25, 0, +20 | 8/8, 30, 0, +22 |

- False alarms per 60,000 rows without drift: ADWIN 0.08 (1%) and 0.18 (0.2%); Page-Hinkley 0.15 and 0.28. An imbalance shift also sets off the error detectors: 0.39 to 0.68.
- By chance alone, ADWIN would "detect" 13-25% and Page-Hinkley 20-37% of drifts at 0.2%, because the detection window there is 50,000-100,000 rows.
- The majority detectors were re-tuned on both-class drift. ADWIN kept its setting; Page-Hinkley's threshold went from 200, which found only 25% of drifts at 1% abrupt, to 150, at the cost of more false alarms.
- For gradual drift the error is measured from the start of the transition, so a positive error is expected.

### Replacement policy
Implemented in `bd24/core/replacement.py` and `Pipeline._replace_if_due`.
- **On an error alarm:** drop buffered rows from before the estimated change point, then replace the worst 3 of 10 by recent G-mean (minority recall fades at 0.9 per record, so it spans about 10). Exact ties are broken by a seeded random choice. Ratio alarms never replace members.
- **Safety limit:** an estimated change point may lie at most 50 minority records back, counted from the alarm (`max_lookback`). It applies to clearing and warm starts in every variant that estimates the change point. Alarms log both the estimate and the row actually used.
- **New members** get a new id, hence new random draws. They train on post-change records only, repeating oversampled passes up to 10,000 records, the size of the initial warm-up. The current batch is part of these records, so they skip its normal training step.
- **Fallback:** with fewer than 5 minority records after the change point, replacement waits for a later batch.
- **Repeat rule:** if, 30 minority records after a replacement, G-mean is still below 90% of its level before the change, replace another 3, once per alarm (`still_low`, `max_repeats`).
- Every variant with an alarm drops old rows the same way, so C minus H isolates replacement.
- Retired members keep training on the side only to log their G-mean next to the new members and the survivors. They never affect predictions.
- Trade-off to study: a larger buffer gives more fraud examples, but they may come from the old concept.

## 5. Datasets and drift injection

| Dataset | Task | Note |
|---|---|---|
| Credit-card fraud | Binary | 284,807 rows with only 492 frauds (0.172%) |
| CIC-IDS2017 | Binary, benign vs attack | Attacks are not rare overall, so subsample them to about 1% (default) |

Core code supports any number of classes. Multi-class CIC-IDS2017 is an extension: a few classes have only tens of rows, and one class with zero recall makes the G-mean 0.

**Preparation:** drop NaN/infinite rows, fit the scaler on the warm-up segment only, and shuffle with a fixed seed. Shuffling removes natural drift, so the injected points are the only known drifts.

**Injected drift types**, each recorded in `drift_log.json` with start, end and type:
1. **Abrupt**: from position *t*, permute a chosen set of informative features.
2. **Gradual**: the same change, with its probability rising from 0 to 1 over a window.
3. **Imbalance shift**: change the minority ratio (for example 1% to 0.2%) with the concept unchanged.

**Main risk:** at 492 frauds, a segment between drift points may hold only 100 to 150. Fraud-side detection will be slow and noisy. Use few drift points (2 or 3), several seeds, and report the spread.

### Which classes drift

- **Minority-only drift** (mild, medium, severe): permuting features changes only the minority, because the synthetic majority is symmetric noise.
- **Both-class drift**: the medium permutation plus a shift of all records by 1.0 along the old minority direction. Its size was fixed before seeing any result.

Results carry this label in the `affects` column.

### Drift severity and headroom

Proposed severity levels, defined by the cosine between the old and new class direction and chosen before looking at any results: **mild** 0.70, **medium** 0.02, **severe** -0.88 (`SEVERITIES` in `bd24/eval/headroom.py`). Results are reported for all of them.

Variant A (oversampling + recall voting, no replacement) already adapts by itself. For minority-only drift, minority records until its G-mean on fresh probe data is back at 95% of the pre-drift level, mean over 8 seeds (`results/headroom.csv`; a gradual transition itself lasts 100 minority records):

| Drift | Severity | 1% | 0.2% | 0.2%, 10-row buffer |
|---|---|---|---|---|
| Abrupt | Mild | 13 | 34 | 17 |
| Abrupt | Medium | 22 | 71 | 23 |
| Abrupt | Severe | 25 | 106 | 26 |
| Gradual | Mild | 90 (3 of 8 never dropped) | 90 | 66 |
| Gradual | Medium | 103 | 133 | 111 |
| Gradual | Severe | 107 | 201 | 119 |

- At 1%, abrupt drift leaves almost no room for replacement at any severity.
- At 0.2%, most of the slow recovery comes from the 100-row minority buffer replaying old-concept rows, not from slow learning. The smaller buffer costs G-mean when there is no drift (0.827 against 0.844).
- So a gain from replacement at 0.2% must be separated from the gain of simply discarding old buffer rows.

## 6. Methods compared

| Method | Oversampling | Voting | Replacement | Updates |
|---|---|---|---|---|
| **Ours** | Random | Per-class recall | On drift | Online |
| Baseline 1: no resampling | None | Uniform | None | Online |
| Baseline 2: random oversampling | Random | Uniform | None | Online |
| Single SGD | Random | n/a | None | Online |
| Baseline 3: batch KD-tree | KD-tree | n/a | None | Trained once on warm-up |

Baselines 1 and 2 use the same learner and ensemble size as ours, so differences come from our additions.

Ablations: ADWIN vs Page-Hinkley; recall voting vs uniform vs recall × G-mean; replacement on vs off.

Baseline 3 must follow the base paper's method. Read the paper before designing it; its details are not specified here.

Step 3 variants, all with 1,000-row batches, 1:1 oversampling and a 100-row minority buffer unless stated:

| Variant | On an alarm | Voting |
|---|---|---|
| N | Nothing (no detector), and no resampling | Recall |
| A | Nothing (no detector) | Recall |
| A10 | Nothing; 10-row buffer | Recall |
| B | ADWIN: clear old rows, replace 3 of 10 | Uniform |
| C (full method) | ADWIN: clear old rows, replace 3 of 10 | Recall |
| D | Page-Hinkley: clear old rows, replace 3 of 10 | Recall |
| E | Fixed interval with a random start; interval and change-point lag match C's average on the drift streams of seeds 0-7 (`configs/fixed_interval.json`); no repeats | Recall |
| F (true-change-point reference) | 10 minority records after the true change: clear old rows, replace 3 of 10. Not an upper bound | Recall |
| G | As C, but each minority row of a batch is repeated a fixed number of times: (1 - r) / r for the minority ratio r of the warm-up, updated on ratio alarms. Warm starts, and batches without minority rows, stay 1:1 | Recall |
| H | ADWIN: clear old rows only | Recall |
| S | One SGD model; ADWIN: clear old rows, replace the model | n/a |

### Final results of Step 3

See `RESULTS_STEP3.md`.

### Pilot of the Step 3 variants

Tuning seeds 0-7 only, so these are **not final results** (`bd24/eval/pilot.py`, `results/part2_*.csv`). Mean paired difference in the primary metric, G-mean after the drift, and seeds won out of 8. Positive is better for the first variant. All variants include the look-back limit.

| Stream | A | H-A | C-A | C-H | C-S | C-A10 | H-A10 | H-S |
|---|---|---|---|---|---|---|---|---|
| 0.2% abrupt medium | 0.812 | +0.0131 (7) | +0.0125 (7) | -0.0006 (0) | +0.0044 (7) | +0.0102 (8) | +0.0108 (8) | +0.0050 (7) |
| 0.2% abrupt severe | 0.757 | +0.0502 (8) | +0.0501 (8) | -0.0002 (3) | +0.0006 (3) | +0.0029 (5) | +0.0031 (4) | +0.0008 (3) |
| 0.2% gradual severe | 0.658 | +0.0141 (6) | +0.0106 (5) | -0.0035 (0) | -0.0056 (2) | -0.0005 (4) | +0.0030 (5) | -0.0021 (4) |
| 1% abrupt severe | 0.834 | 0 | +0.0001 (5) | +0.0001 (5) | -0.0053 (0) | +0.0001 (5) | 0 | -0.0054 (0) |

- **The gain at 0.2% comes from dropping old rows, not from replacing members.** C never beats H by more than 0.0001 on average, and loses to it on all 8 seeds under medium and gradual drift.
- At 1% nothing beats A except S, a single model that is replaced entirely.
- A10 is worse than C under medium drift and about equal under severe drift. Before the drift it is 0.015 lower. The first version of this table used G-mean lost against each variant's own pre-drift level, which made A10 look better than C.
- New members are at best slightly better than the ones they replace and often worse, since they learn from few minority records. The three worst are barely distinguishable: the 3rd and 4th worst usually differ by about 0.0001 in score.
- False alarms cost C at most 0.0017 G-mean over a whole no-drift stream.
- **Look-back limit:** it took effect on 2 of C's 90 error alarms, both at 1%, seed 7. New members after the worst of them started at G-mean 0.39 to 0.48 instead of 0, still far below the survivors' 0.81. Mean effect on C: 0 on five streams, and -0.0005 on the 1% imbalance shift, where it dropped useful rows.

### Varied members (one attempt)

The mix was written down before the first run and is not tuned. Buffer of latest minority rows / learning rate, by member:

| 0, 1 | 2, 3 | 4, 5 | 6 | 7 | 8, 9 |
|---|---|---|---|---|---|
| 100 / 0.003 | 100 / 0.03 | 30 / 0.003 | 30 / 0.03 | 10 / 0.003 | 10 / 0.03 |

The two rates lie a factor of about 3 below and above the default of 0.01. A new member inherits the settings of the one it replaces. V1: uniform voting, no detector. V2: V1 + recall voting. V3: V2 + clearing old rows on an alarm. V4: V3 + replacing the worst 3.

V4 joins the final experiments only if, on seeds 0-7, (1) its mean G-mean after the drift beats H's on at least 7 of 8 seeds, on at least 2 of the 3 drift streams at 0.2%, and (2) its pre-drift G-mean is at most 0.003 below H's.

**Result: rejected on both conditions.** V4 wins on 0 of 8 seeds on every stream, and its pre-drift G-mean is 0.052 below H's. Differences in the primary metric (seeds won):

| Stream | V2-V1 (voting) | V3-V2 (clearing) | V4-V3 (replacement) | V4-H | V4-S | Agreement V4 / H |
|---|---|---|---|---|---|---|
| Abrupt medium | -0.0003 (0) | +0.0011 (5) | -0.0020 (1) | -0.0427 (0) | -0.0377 (0) | 97.9% / 99.8% |
| Abrupt severe | -0.0037 (0) | +0.0136 (5) | -0.0008 (3) | -0.0390 (0) | -0.0383 (0) | 97.7% / 99.7% |
| Gradual severe | -0.0127 (0) | +0.0033 (4) | -0.0010 (4) | -0.0534 (0) | -0.0555 (0) | 96.0% / 99.5% |
| No drift | 0.0000 (0) | -0.0009 (3) | -0.0008 (0) | -0.0464 (0) | -0.0413 (0) | 98.3% / 99.8% |

**This fixed mix performed worse.** It does not show that diversity does not help: its pre-drift G-mean was already 0.052 lower, so weaker members may explain the result. Recall voting lowered G-mean after every drift, on all 8 seeds. Replacement again added nothing.

## 7. Metrics

| Metric | Definition |
|---|---|
| Prequential G-mean | Geometric mean of per-class faded recalls, predict-then-train |
| Minority recall | Faded recall of the minority class |
| Recovery time | Records from drift start until G-mean, having first fallen below 95% (default) of its pre-drift average, is back above it for a set number of consecutive records. In comparisons, every variant uses A's pre-drift average on the same seed. Other outcomes are reported by name: "no drop", "not recovered", or "no baseline" (G-mean was already 0 before the drift) |
| **G-mean after the drift (primary)** | Mean raw G-mean over the 200 minority records' worth of rows after the drift (100,000 rows at 0.2%, 20,000 at 1%), on fresh probe records. Reported with pre-drift, lowest and whole-stream G-mean. Under severe abrupt drift the lowest G-mean is 0 for every variant |
| Lost G-mean | Sum of (variant A's pre-drift mean on the same seed - G-mean), floored at 0, over the same rows |
| Detection delay, false alarms | From comparing detector events with `drift_log.json` |
| Throughput | Records per second, Spark runner only |
| Micro-batch latency | Median and p95 processing time, with per-stage breakdown, Spark runner only |

## 8. Platform

Checked on the development machine: Windows 11, 12 logical cores, 15.7 GB RAM, Java 17, Python 3.10, Docker Desktop installed but not running.

- **Kafka and Spark run in Docker Compose** (Linux containers). This avoids the Hadoop `winutils` problems of native Windows Spark.
- Spark 3.5.10 with Python 3.10.12 in the image, Kafka 3.9.2 (versions pinned in `docs/STEP5_PLAN.md`); one Kafka broker in KRaft mode. Spark runs as `local[N]`; vary N to show scaling.
- **One topic partition** with a fixed `maxOffsetsPerTrigger`, which gives strict order and repeatable batches. Parallel scoring across Spark tasks was considered and not built in Step 5.
- `foreachBatch` can re-deliver a batch after a failure. The driver saves the model state (with the last applied batch ID) after every micro-batch, atomically, and skips any batch at or below that ID, so a killed run resumes and gives the same predictions as an uninterrupted one (Step 5 plan, "Model state and restarts").
- The ensemble runs on the driver: Spark provides ingestion and micro-batching, not parallel learning.
- **Keep datasets, checkpoints and runs outside OneDrive**, at the path in the `BD24_DATA` environment variable, to avoid syncing and file locks.

## 9. Repository layout

```
bd24/
  core/        ensemble.py  voting.py  detectors.py  replacement.py
               oversampling.py  metrics.py  pipeline.py
  data/        synthetic.py  datasets.py  prepare.py  drift.py
  baselines/   kdtree.py  batch.py
  runners/     local.py  spark.py  producer.py
  eval/        recovery.py  headroom.py  detection.py  reference.py
               experiment.py  pilot.py  final.py  datachecks.py
               realdata.py  kkcheck.py  step5.py
configs/       one YAML per experiment
docker/        Dockerfile  compose.yaml
tests/
docs/          ARCHITECTURE.md  ANALYSIS_PLAN.md  DATA.md  STEP4_PLAN.md
```

## 10. Build order

| Step | Build | Done when |
|---|---|---|
| 1 | Synthetic stream, drift injection, metrics | Tests pass on hand-computed cases |
| 2 | Core ensemble, voting, oversampling, local runner | Runs end to end; baselines 1 and 2 work by config |
| 3 | Detectors and replacement | Detects a known synthetic drift; ablations run |
| 4 | Real datasets | Both prepared and replayed locally |
| 5 | Kafka and Spark runner | Parity test matches the local runner |
| 6 | Batch KD-tree baseline | Implemented from the paper |
| 7 | Full experiments, plots, report section | Every figure can be regenerated from configs |

Steps 1 to 3 need neither the datasets nor Docker.
