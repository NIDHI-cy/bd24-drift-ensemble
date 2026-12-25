# Step 4 analysis plan (fixed before the pilot)

Decided before any real-data model was run. It will be completed before the pilot and committed before the full runs. Step 3 method settings are frozen; nothing is tuned on real data. Anything that cannot run unchanged is raised with the user first.

## Data and order

- Sources, versions, checksums and cleaning: `DATA.md`. Checks: `results/step4_data_checks.md`.
- Rows are replayed in time order, in batches of 1,000.
- **Positive class:** attack (CIC-IDS2017) or fraud, everywhere: detectors, recall voting and recall metrics, even where attacks outnumber benign rows. Oversampling balances whichever class is smaller in each batch (the Step 3 rule, unchanged).

## Warm-up (applies to every variant)

- **CIC-IDS2017:** Monday through the batch holding the last FTP-Patator flow: 458,000 rows, 3,972 attacks, ending Tuesday 13:22 UTC.
- **Credit card:** the first 20% of rows: 57,000 rows, 157 frauds.
- Scaling, medians, dropped constant columns and any other preparation are fitted on the warm-up only. Detectors and metrics start after the warm-up. Models train on the warm-up without being scored.

## CIC-IDS2017 runs

- **Main:** natural attack rates. Drift is the real attack blocks; the first flow of each attack type is a known change point, used only for evaluation.
- **Secondary, thinned:**
  - All benign rows are kept.
  - Each attack type is sampled at random with the replay's seed, so that it makes up about 1% of the benign rows plus itself within its own time span.
  - Types with fewer than 100 flows are kept whole. Kept counts per type are logged.
  - The warm-up ends at the same time point, rounded up to a whole batch.
- Benign traffic may drift too, so other alarms are not automatically called false.
- **One small injected-drift run** with an uninjected control, as the brief requires (details to be fixed before the pilot).

## Credit card

- Time is used only for ordering, never as a feature.
- **Drift position:** just after the middle fraud of the scored part, so both sides hold the same number of frauds (one more after if the count is odd). With all rows this is row 151,463: 167 frauds before, 168 after. Replays compute it the same way on their own rows.
- The drift is synthetic. Every result is shown beside the uninjected control.

## Duplicates

- Kept in training and in the main scoring.
- Also reported on first-appearance rows only (features and label not seen earlier in the stream): attack recall, benign false-positive rate and G-mean. Same run, no retraining.

## Batch KD-tree baselines

- **Main: KD-tree SMOTE + random forest**, the base paper's own pairing: leaf size 64, k = 5.
- **Extra: KD-tree SMOTE + KD-tree classifier**, labelled as our combination.
- The oversampled class is the smaller class of the training data, as in our method, while attack or fraud stays the positive class.
- Each is run **frozen** (trained once on the warm-up) and **retrained** periodically on rows whose labels have been seen. Both start from the same model, trained on the whole warm-up.
- **Retraining:** every 50 batches (50,000 rows), on the latest labelled rows, as many as the warm-up has (458,000 for CIC-IDS2017, 57,000 for credit card). A retraining is skipped if the window lacks a class. Fixed before any real-data result; see the runtime note in step (b).
- **Implementation:** a Python reimplementation of the paper's Algorithms 1-4 (`bd24/baselines/kdtree.py`), checked against the authors' Scala code (github.com/fsleeman/spark-knn, Apache-2.0); no code was copied. Settings not stated in the paper:
  - **Random forest:** scikit-learn's `RandomForestClassifier` set to Spark ML's defaults (20 trees, depth 5, square root of the features per split, Gini impurity, bootstrap), since the paper names none. It is not Spark ML itself. Known differences:
    - Spark bins each continuous feature into at most 32 candidate split points (`maxBins`); scikit-learn tries every threshold.
    - Spark draws its bootstrap by Poisson sampling per record; scikit-learn samples records with replacement.
    - The random numbers and the order of ties differ.
    - Spark's trees run distributed on executors; ours run in one process.
  - **KD-tree classifier:** leaf size 100, the authors' code default and one of the paper's tested values.
  - **Ties** among the k = 5 votes (only in leaves with fewer than 5 records) go to the positive class.
- **Two departures:**
  - The paper uses only features with more than two distinct values for the SMOTE tree; its code uses all features. We follow the paper.
  - With the 25% buffer and the features taken in turn, the classifier's tree only ever splits on the first features (about 20 levels deep). That is the paper's algorithm, kept as it is.

## Runtime of the KD-tree baselines (step b, single core)

Measured on synthetic data shaped like the real data, alone on the machine:
- CIC-IDS2017 scale: 458,000 rows, 79 features, 3,972 positives, balanced to about 908,000 rows.
  - Forest: fit 165 s, predict 1.4 ms per 1,000 rows.
  - KD-tree classifier: fit 54 s, predict 66 ms per 1,000 rows, 77 million stored row indices.
  - Both peak at about 1.8 GB.
- Step 3 stream (300,000 rows, 30 features, 0.2%, warm-up 60,000): the whole run took 14 s (forest, frozen), 137 s (forest, retrained), 14 s (KD-tree, frozen) and 24 s (KD-tree, retrained).

Estimated per CIC-IDS2017 replay (1,642 scored batches, 33 fits when retrained):

| Baseline | Frozen | Retrained |
|---|---|---|
| Forest | about 3 min | about 91 min |
| KD-tree | about 3 min | about 31 min |

That is about 2.1 hours per replay and run, so about 63 CPU hours for 15 replays of both CIC-IDS2017 runs. Memory allows about 6 workers at once (15.7 GB RAM), so about 11 hours. The credit-card runs are small (window of 57,000 rows).

## Variants

N, A, A10, B, C, D, E, H, S and the KD-tree baselines. F and G are left out.

## Reporting

- Ranges and paired differences across replays, not p-values.
- About 145 to 167 frauds on each side of the credit-card drift (167 with all rows, 145 in the pilot replay, which keeps 90% of the rows after skipping up to 10% at the start) cannot reveal small effects; this is stated with the results.
- **CIC-IDS2017 metrics:** per-block attack recall, false-positive rate in benign stretches, and prequential G-mean.

## Replays

Replay seed s (pilot: 0; final: 100-114) changes, identically for every variant:
1. the start: a random 0-10% of the rows is skipped;
2. the rows: a random 90% of the rest is kept, in order;
3. the thinned run's sample of each attack type;
4. the model seed of every variant.

Warm-ups follow the rules above on the replay's own rows. The credit-card drift row is computed by the middle-fraud rule on the replay's own rows. The replays share most of their rows, so they are not independent samples.

## Injected drift (credit card, and the small CIC-IDS2017 run)

- **Method:** abrupt, from the drift row to the end. The 4 prepared features with the largest gap between the class means in the warm-up are rotated by one place (the Step 3 `apply_concept`).
- **Severity:** set by this rule, not tuned. It is reported as the cosine between the class-mean gap before and after the rotation, measured on the warm-up.
- The drift is synthetic.
- **Credit card:** the uninjected control is the same replay without the rotation.
- **Small CIC-IDS2017 run:** the thinned stream with this drift at its middle scored attack. Its control is the thinned run of the same replay. To keep it small, it runs the method variants and the frozen baselines only.

## Metrics

All are computed from saved predictions by one function (`bd24/eval/realdata.py`, `score_run`), for methods and baselines alike, on scored rows only (after the warm-up). The positive class is attack or fraud.

**All streams:**
- **Prequential G-mean:** G-mean of the recall of attacks (or frauds) and of benign rows, over all scored rows. Every row is predicted before it is used for training.
- **Positive recall and false-positive rate** over all scored rows.

**CIC-IDS2017:**
- **Per-block attack recall:** recall over all scored flows of each attack type.
- **Post-drift G-mean:**
  - For each attack type, the G-mean over its first 100 scored flows (all of them if it has fewer), combining their recall with the benign rows' specificity in the same row span.
  - These are averaged over the attack types.
- **False-positive rate in benign stretches:** over scored batches that contain no attack.
- **First-appearance scores:** attack recall, false-positive rate and G-mean on rows whose features and label have not occurred earlier in the replay. Same run, no retraining.
- **Alarms:** an attack type counts as having an alarm if one falls between its first flow and the end of its 100-flow window. Other alarms are counted, but not called false.

**Injected drift:**
- **G-mean before and after:** G-mean over the 100 positives before the drift and the 100 after it, and from the drift to the end. Each is shown beside the same windows in the control run.
- **Recovery time**, in positives after the drift:
  - It is measured with the G-mean over the latest 50 positives and the benign rows among them.
  - The run counts as recovered when this G-mean is back at 95% of the run's own G-mean before the drift, having fallen below it.
  - Otherwise the result is "no drop" or "not recovered".

**Runtime, every variant:**
- Total time, initial training (warm-up) time and retraining time.
- **Retraining time:** for the baselines, the refits; for the methods, the time of batches with a member replacement.
- Throughput: scored rows per second of total time.
- Time per batch: mean and 95th percentile, including any retraining done in that batch.
- All runs use the same machine, one thread each (OMP_NUM_THREADS=1), with 2 runs at once, each in a fresh process. Peak memory is logged per run. (A first attempt with 5 at once ran out of memory: other programs leave about 5 GB free. Its timings were invalid and it was discarded.)

## Variant E's schedule

E needs a fixed replacement schedule, which was matched to C on synthetic streams at 1% and 0.2%. Unchanged, the closest one is used:
- 0.2% for credit card (0.17%) and the thinned runs;
- 1% for the natural CIC-IDS2017 run, where attacks are 24% of rows and no matched schedule exists.

This is flagged for review, not tuned.

## Retraining interval of the forest baseline (rule fixed before the pilot)

Planned: every 50 batches. On the pilot replay, the retrained SMOTE + forest also runs every 200 batches. The full runs use 200 only if, on both the natural and the thinned CIC-IDS2017 runs:
- its post-drift G-mean is within 0.005 of the 50-batch version's, and
- every per-block attack recall differs by at most 0.02.

Otherwise they use 50 and accept about 11 hours. The training window is never shrunk to save time.

**Result (pilot, replay seed 0):** 200 fails on both runs, so the full runs use 50.
- Natural: post-drift G-mean 0.145 against 0.247 (gap 0.102); largest per-block recall gap 0.938 (SSH-Patator).
- Thinned: post-drift G-mean 0.179 against 0.473 (gap 0.295); largest per-block recall gap 1.000 (Web Attack - Brute Force).

The pilot's runtime estimate for 50 batches is about 21 hours with 2 workers, not 11 (see `results/step4_pilot.md`), because only 2 workers fit in this machine's free memory.

## Full run (fixed after the pilot, before any final result was seen)

**KK50 dropped.** The retrained SMOTE + KD-tree classifier (KK50) is left out of the full run, **for runtime only**. The decision was made after the pilot (tuning seed 0), before any run on seeds 100-114 existed. The frozen KD-tree classifier (KK) stays. KF200 ran only for the retraining rule, which it failed, so it is also left out. KK50's pilot results remain in `results/step4_pilot.md`.

**Settings:**
- Replay seeds 100-114, used once (`python -m bd24.eval.realdata full --confirm`).
- The frozen settings: Step 3's method settings, and this plan's warm-ups, baselines, retraining every 50 batches and drift rule.
- 2 workers, never 3; one fresh process per run; `OMP_NUM_THREADS=1`.
- Results go to `BD24_DATA/step4_full`. `about.json` there records the commit and its tag, and the run refuses to continue at any other commit, so settings cannot change mid-run.

**Run order:**
1. Credit card (control and injected drift), all variants.
2. CIC natural: N, A, C, H, S, then KF and KF50, then A10, B, D, E and KK.
3. CIC thinned, with its injected-drift copy: the same order.

Within each dataset, each variant runs on all 15 replays before the next one starts. Each dataset's replays are built just before its runs.

**Resuming and failures:**
- Every run (dataset, stream, replay seed, variant) is written to its own file as soon as it finishes: written to a `.part` file first, then renamed.
- On restart, finished runs are skipped and `.part` leftovers are deleted and run again.
- `progress.log` timestamps every finished run, with the time elapsed and an estimate of the time left. The estimate comes from the pilot's run times, scaled by how fast the finished runs actually went.
- A run that fails is recorded with its error and skipped; the rest continue. Failed runs are listed in the results.

**Runtime estimate (from the pilot, without KK50 and KF200):**
- 59 runs per replay (885 in total), 2.25 CPU hours per replay, 33.7 CPU hours in total.
- On 2 workers: about 17 hours of runs (credit card 1.6 h, CIC natural 6.2 h, CIC thinned 9.1 h), plus about an hour to build the 75 replays.
- Dropping KK50 saves about 8.8 CPU hours.

**Report** (`python -m bd24.eval.realdata report full` writes `results/step4_full.md` and `results/step4_full_*.png`):
- Every table and plot below is computed by code committed before the run.
- **Per stream and variant:** median [min, max] over the replays of every metric defined above, including first-appearance scores and the runtime.
- **Paired differences** within each replay, as median [min, max] with counts above, equal to (within 1e-9) and below zero:
  - comparisons: C-A, C-A10, C-H, C-B, C-D, C-E, C-S, A-N, C-KF50 and C-KK;
  - metrics: prequential G-mean on every stream, post-drift G-mean on CIC natural and thinned, and G-mean lost to the drift on the two injected streams.
- **Injected drift:**
  - G-mean before and after, the control's G-mean after and the G-mean lost to the drift (control minus injected, same replay);
  - recovery: status counts and positives to recover;
  - the drift cosine of each replay.
- **Per-block recall:** median over the replays.
- **Plots:**
  - prequential G-mean, one dot per replay;
  - post-drift G-mean (CIC);
  - paired differences;
  - G-mean lost to the drift;
  - throughput (log scale);
  - a heatmap of median per-block recall.
- No p-values. About 145-167 frauds on each side of the credit-card drift cannot reveal small effects.
- A short written summary goes in `docs/RESULTS_STEP4.md`.
