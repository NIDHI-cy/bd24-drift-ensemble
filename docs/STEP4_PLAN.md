# Step 4 plan: real datasets (proposal, not started)

Goal: check whether the Step 3 findings hold on credit-card fraud and CIC-IDS2017, and add the batch KD-tree baseline. Still local Python; Kafka and Spark stay in Step 5.

Items marked **(check)** are assumptions to verify on the downloaded files before any model is run.

## 1. How few minority records there are

| | Credit card | CIC-IDS2017 |
|---|---|---|
| Rows | 284,807 over two days | About 2.8 million flows over five days **(check)** |
| Minority | 492 frauds (0.172%) | Attacks are common, so they are subsampled to 1% |
| Warm-up | First 20% of rows: about 98 frauds if evenly spread **(check)** | Must reach Tuesday: Monday has no attacks |
| One drift, halfway through the rest | About 197 frauds before and 197 after | Set by the subsampling; aim for at least 500 on each side |
| Two drifts | About 131 per segment | - |

What follows from this:
- **One drift per credit-card stream.** Two would leave too few frauds to measure recovery.
- The Step 3 window of 200 minority records would use every fraud after the drift. Use 100, and also report the whole rest of the stream.
- With 100 frauds and a recall near 0.8, the standard error of recall is about 0.04 on one replay. Paired differences are less noisy, but effects as small as C-H in Step 3 cannot be seen on this dataset. The report must say "cannot tell", not "equal".
- Fraud counts per 10,000 rows are plotted first. If warm-up has fewer than 50 frauds, it is made longer.

## 2. Data preparation without future data

- Every fitted quantity (means, scales, medians for missing values, dropped constant columns, chosen drift features) comes from the warm-up rows only and is then frozen. A test changes the rows after warm-up and checks that the prepared warm-up and all fitted values stay the same.
- **Credit card:** use V1-V28 and log(1 + Amount). `Time` gives the order and is not a feature. V1-V28 are PCA components made by the data's publishers, probably from all rows. We cannot undo that, so it is stated as a limitation.
- **CIC-IDS2017:** drop Flow ID, IP addresses, ports and Timestamp from the features, because they can identify the attacking machines or the time of the attack. Infinite and missing values get the warm-up median. Skewed counts get a log transform.
- The original CIC-IDS2017 labels and flows have documented errors: wrong attack windows, malicious flow remainders labelled benign, and a faulty DoS Hulk attack. Use the corrected version by Engelen et al. if it can be downloaded **(check)**; otherwise use the original and say so. Report results with and without DoS Hulk.
- Duplicate rows are counted and reported, not silently removed.

## 3. Time-ordered replay and drift

This replaces the shuffling in `ARCHITECTURE.md`, section 5. Rows are replayed in timestamp order, with ties kept in file order.

**The difficulty:** ordered real data already drifts by itself, so an injected drift is not the only change.

**Credit card: injected drift**
- At a logged row, swap pairs of standardised features from there on (abrupt), or with rising probability over 50 frauds (gradual). Same code and log as the synthetic streams.
- Pairs are chosen on warm-up data, by a rule fixed beforehand, to match the medium and severe levels (cosine between old and new class direction near 0 and -0.9).
- On real data a swap changes both classes, so these are labelled both-class drifts.
- **Every injected stream has a control: the same rows without injection.** For each variant, report the G-mean lost to the injection, measured against its own control, beside the raw G-mean. This separates injected from natural drift.

**CIC-IDS2017: natural drift first**
- Attacks come in blocks: password guessing on Tuesday, denial of service on Wednesday, web attacks and infiltration on Thursday, botnet, port scan and DDoS on Friday. A new attack type is a real change of the minority class.
- The start of each block in the published schedule is a known change point. It is written to the drift log and used only for evaluation.
- Attacks are thinned to 1% within each block, in order, so the ratio stays level. Blocks with fewer than 100 attacks after thinning (likely Heartbleed, SQL injection, infiltration) are merged or reported separately **(check)**.
- One injected imbalance shift (1% to 0.2%) tests the ratio detector.

## 4. What varies between runs when the data is fixed

Changing only the model seed would give 15 near-identical runs and falsely narrow intervals. So each of 15 replays varies the stream as well, identically for all variants:
1. the start: skip a random 0-10% of the rows;
2. the rows: keep a random 90%, in order;
3. the drift position: random within the middle 20% of the rows after warm-up;
4. the swapped feature pairs, among those that meet the severity rule;
5. the model seed.

The replays share most of their rows, so they are **not independent samples**. Intervals describe stability across replays of this dataset, not other banks or networks. Report the paired difference, its range over replays and the replays won, without p-values.

Replays 0-4 are for checking the code. Replays 100-114 are used once. Method settings stay as in Step 3; nothing is tuned on these datasets.

## 5. Measurement

- Fresh probe records do not exist for real data. **Primary metric: G-mean from the per-class recalls of the prequential predictions over the 100 minority records after the drift**, plus the whole stream after warm-up.
- Also minority recall, precision and PR-AUC. Real false alarms cost money, and G-mean hides low precision at 0.17%.
- Before the real data, run this metric on the Step 3 streams, seeds 0-7, and check that it ranks the variants as the probe does.

## 6. Batch KD-tree baseline (Sleeman et al., 2024)

Built from the paper, in `bd24/baselines/kdtree.py`:

| Part | From the paper |
|---|---|
| Oversampling (Algorithms 2-4) | Build one tree per class; leaves are clusters. Split at the median of the feature with the smallest standard deviation in the node; ignore features with fewer than 3 distinct values. Leaf size 64. Each new record is the mean of 5 random records from one random leaf, until the class matches the largest one |
| Classifier (Algorithm 1) | Split at the median, taking the features in turn. Each side also takes a buffer of 25% around the median. No backtracking: search one leaf by brute force, then a majority vote of the k nearest. Leaf sizes tested: 10, 100, 500, 1000, 2500 |

- The paper never combines the two parts: it tests its oversampling with a random forest. We need one batch baseline, so **K** = KD-tree oversampling + KD-tree classifier, trained once on the warm-up and then frozen.
- **K-RF** (KD-tree oversampling + random forest) follows the paper's own oversampling test. Cheap to add, and it guards against blaming the oversampling for a weak classifier.
- k = 5, as in all the paper's experiments. The classifier's leaf size is chosen from the paper's five values by cross-validation inside the warm-up.
- Tests: hand-made trees, both sides contain the buffer, every new record is a mean of records from one leaf, only warm-up rows are used, and accuracy near scikit-learn's exact nearest neighbours on easy data.
- A frozen model must lose after a drift, so K alone is an easy target. Also report it before the drift, and add **K-retrain**, rebuilt every 50,000 rows on the latest warm-up-sized window. That is the fair test of batch against streaming.
- K also runs on the Step 3 synthetic streams for comparison, as an addition made after the Step 3 results.

## 7. Variants

N, A, C, H, S, K, K-RF and K-retrain. B, D, E, F and G only if the Step 3 results give a reason. The question is the same: does C beat A, H and S, and do all of them beat the batch baseline after a drift?

## 8. Order of work

1. Download the data (you: Kaggle needs a login) and report the facts marked **(check)**. **Stop for review.**
2. Preparation, with tests for future data.
3. KD-tree baseline, with tests, on synthetic streams.
4. Replay, drift injection and controls; compare the new metric with the probe.
5. Rehearse on replays 0-4, write and commit the analysis plan. **Stop for approval.**
6. Run replays 100-114 once.

## Decisions for you

1. Corrected CIC-IDS2017, or the original?
2. Natural attack blocks as the main CIC-IDS2017 drift (proposed), or injected drift there too?
3. Is K-retrain in scope?

## Sources

- Base paper: https://par.nsf.gov/servlets/purl/10645365
- CIC-IDS2017 errors and attack windows: https://intrusion-detection.distrinet-research.be/WTMC2021/extended_doc.html
- CIC-IDS2017 original: https://www.unb.ca/cic/datasets/ids-2017.html (did not respond when this was written)
