# Step 4 analysis plan (draft: decisions so far)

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
  - **Random forest:** Spark ML's defaults (20 trees, depth 5, square root of the features per split, bootstrap), since the paper names none.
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
- About 167 frauds on each side of the credit-card drift cannot reveal small effects; this is stated with the results.
- **CIC-IDS2017 metrics:** per-block attack recall, false-positive rate in benign stretches, and prequential G-mean.

## Still to fix before the pilot

Replay variation, the injected CIC-IDS2017 run, the metrics windows, the KD-tree retraining schedule, and what to do about the two near-perfect single features (waiting for the user).
