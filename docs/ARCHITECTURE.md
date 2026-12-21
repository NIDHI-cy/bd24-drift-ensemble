# BD-24 Architecture

Status: steps 1 and 2 of the build order are done; the rest is planned. Numbers marked (default) are starting values to tune on the warm-up segment, not results.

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
4. **Update weights**: update each member's per-class recall.
5. **Detect**: feed the ensemble's errors to the drift detectors in `seq` order.
6. **Replace**: if drift fired, swap out the weakest members.
7. **Train**: each member randomly oversamples the batch, then does an incremental update. *(Spark: batch is broadcast, one task per member.)*
8. **Log** metrics, events and stage timings.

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
- With none, draw from a buffer of the latest 100 minority rows instead. If that is empty too, train on the majority only. After a drift this buffer still holds old-concept rows: at 0.2% minority it spans about 50 batches, and about 13.5% of 1,000-row batches have no minority row.
- Applied to training data only, after prediction and scoring.

### Class-weighted voting
For member *m* and class *c*, keep a recall `r[m,c]` with exponential fading, updated only when a true sample of class *c* arrives, so the majority cannot dilute it. A Beta(1,1) prior gives new members a neutral 0.5.

```
score(c) = sum over m of r[m,c] * [member m predicts c]
prediction = argmax score(c)
```

Known weakness: a member that always predicts "fraud" has perfect fraud recall, so it votes fraud with full weight. We therefore also test a variant that multiplies the weight by the member's own G-mean, which is close to 0 for such a member.

### Drift detectors
- ADWIN and Page-Hinkley from the `river` library, behind one interface and selected by config.
- **One detector per class**, fed with 0/1 errors on that class's samples. A single detector on overall error would barely notice fraud recall collapsing.
- React only when error **rises**. ADWIN also fires on improvement, which must not trigger replacement.

### Replacement policy
- On drift: rank members by recent G-mean, replace the worst 30% (default).
- New members train on the current batch plus the capped minority buffer.
- A cool-down of a few batches prevents repeated replacement for one drift.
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

### Drift severity and headroom

Proposed severity levels, defined by the cosine between the old and new class direction and chosen before looking at any results: **mild** 0.70, **medium** 0.02, **severe** -0.88 (`SEVERITIES` in `bd24/eval/headroom.py`). Results are reported for all of them.

Variant A (oversampling + recall voting, no replacement) already adapts by itself. Minority records until its G-mean on fresh probe data is back at 95% of the pre-drift level, mean over 8 seeds (`results/headroom.csv`; a gradual transition itself lasts 100 minority records):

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

## 7. Metrics

| Metric | Definition |
|---|---|
| Prequential G-mean | Geometric mean of per-class faded recalls, predict-then-train |
| Minority recall | Faded recall of the minority class |
| Recovery time | Records from drift start until G-mean, having first fallen below 95% (default) of its pre-drift average, is back above it for a set number of consecutive records. Other outcomes are reported by name: "no drop", "not recovered", or "no baseline" (G-mean was already 0 before the drift) |
| Detection delay, false alarms | From comparing detector events with `drift_log.json` |
| Throughput | Records per second, Spark runner only |
| Micro-batch latency | Median and p95 processing time, with per-stage breakdown, Spark runner only |

## 8. Platform

Checked on the development machine: Windows 11, 12 logical cores, 15.7 GB RAM, Java 17, Python 3.10, Docker Desktop installed but not running.

- **Kafka and Spark run in Docker Compose** (Linux containers). This avoids the Hadoop `winutils` problems of native Windows Spark.
- Spark 3.5.x with Python 3.10 in the image; one Kafka broker in KRaft mode. Spark runs as `local[N]`; vary N to show scaling.
- **One topic partition** with a fixed `maxOffsetsPerTrigger`, which gives strict order and repeatable batches. Spark repartitions after reading, so scoring is still parallel.
- `foreachBatch` can re-deliver a batch after a failure. If a run fails, restart it from the beginning with a new checkpoint; do not resume it.
- **Keep datasets, checkpoints and runs outside OneDrive**, at the path in the `BD24_DATA` environment variable, to avoid syncing and file locks.

## 9. Repository layout

```
bd24/
  core/        ensemble.py  voting.py  detectors.py  replacement.py
               oversampling.py  metrics.py  pipeline.py
  data/        synthetic.py  prepare.py  drift.py
  baselines/   kdtree.py
  runners/     local.py  spark.py  producer.py
  eval/        recovery.py  compare.py  plots.py
configs/       one YAML per experiment
docker/        Dockerfile  compose.yaml
tests/
docs/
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
