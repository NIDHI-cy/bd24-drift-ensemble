# Step 4 results: real data (replay seeds 100-114)

## The run

- One full run at commit `87d94ee` (tag `step-4-full-plan`), with the code and plan of `docs/STEP4_ANALYSIS_PLAN.md` fixed before it started.
- 885 runs: 15 replays × 59 variant-stream pairs. 0 failed. It took 8 h 20 min on 2 workers.
- Full tables: [`results/step4_full.md`](../results/step4_full.md). One row per run: `results/step4_full_runs.csv`. Plots: `results/step4_full_*.png`.
- Settings were the frozen Step 3 settings; nothing was tuned on real data. KK50 was dropped for runtime before the run.
- **Added after the run, without rerunning anything:** precision and false-alert counts (computed from the same saved predictions), and a check of the KD-tree classifier against exact 5-NN.

**How to read the numbers:**
- Values are median [min, max] over the 15 replays.
- Paired differences are taken within each replay and given with counts of replays above and below zero.
- No p-values. The replays share most of their rows, so they are not independent samples.
- The credit-card streams hold 269-301 scored frauds, about 145 on each side of the drift, which cannot reveal small effects.

## Baselines

- **Main batch baseline: KF50.** The base paper's KD-tree SMOTE with a random forest, retrained every 50 batches on the latest warm-up-sized window of labelled rows. The forest is scikit-learn set to Spark ML's defaults, not Spark ML itself.
- **Frozen references only:** KF (the same model trained once on the warm-up) and KK (KD-tree SMOTE with the paper's KD-tree classifier, trained once; our combination). Neither is a serious competitor.
  - **KF scores 0.000 on CIC-IDS2017.** Its warm-up ends with the last FTP-Patator batch, so the only attacks it has seen are FTP-Patator. It predicts almost every later flow as benign: no positive predictions in 12 of 15 natural replays and in all thinned replays.
  - **KK's CIC results are artifacts** of tied split values and its one-leaf search, not nearest-neighbour classification (see "KD-tree classifier check" below). KK is kept unchanged and was not rerun.

## Metrics and which direction is better

| Metric | Better | Definition |
|---|---|---|
| Prequential G-mean | higher | √(attack recall × (1 − FPR)) over all scored rows (after the warm-up); every row is predicted before it is used for training |
| Positive (attack or fraud) recall | higher | share of positive rows predicted positive |
| FPR | lower | share of negative rows predicted positive |
| Precision | higher | share of positive predictions that are right; undefined without any positive prediction |
| False positives | lower | count of negative rows predicted positive |
| False positives per true positive | lower | false alerts per correctly caught positive |
| Post-drift G-mean | higher | see below (CIC-IDS2017 only) |
| FPR in benign stretches | lower | FPR over scored batches with no attack |
| First-appearance scores | as above | the same recall, FPR and G-mean on rows whose features and label have not occurred earlier in the replay |
| Per-block attack recall | higher | recall over all scored flows of one attack type |
| Drift alarms, ratio alarms, replacements | neither | counts of drift alarms (the per-class error detectors; only these clear rows or replace members), class-ratio alarms (logged only) and member replacements: descriptive, not a score. The split was added after the audit (`docs/AUDIT.md`, R1), from the saved alarm rows and the replays' labels, without rerunning; earlier versions reported the two kinds together as "alarms" |
| G-mean before and after the drift | higher | G-mean over the 100 positives before the drift row, and over the 100 after it |
| Lost to drift | lower | control's G-mean after the drift row minus the injected stream's (same replay, same rows); negative means the injected stream did better |
| Positives to recover | lower | positives after the drift until the G-mean over the latest 50 positives (and the benign rows among them) is back at 95% of the run's own pre-drift level, having fallen below it; "no drop" if it never fell below |
| Runtime (total, retraining, per batch) | lower | wall-clock seconds; per batch includes any retraining done in that batch |
| Throughput | higher | scored rows per second of total time |

**Post-drift G-mean, exactly:**
- **CIC natural and CIC thinned:**
  - Each attack type with scored flows is a block. 14 types are scored; FTP-Patator lies in the warm-up.
  - For each block, take its first 100 scored flows (all of them if it has fewer), and the row span from the first to the last of those flows.
  - The block's G-mean is √(recall over those flows × specificity of the benign rows in that span).
  - Post-drift G-mean is the plain mean of the block G-means, each type counting equally.
  - It measures how quickly each new attack type is caught.
  - In the thinned stream each type has about 1% of the rows in its span (types under 100 flows kept whole), so the 100-flow window covers a longer stretch of benign traffic.
- **CIC thinned with injected drift:** the same definition on the injected stream. The injected drift itself is assessed by "lost to drift" and recovery.
- **Credit card:** not defined. Fraud is one class with no new types. The drift-related scores there are G-mean before and after, lost to drift and recovery.

## Main findings

**1. Oversampling is what matters.** A minus N (oversampling against none) is positive in 15 of 15 replays on every stream:

| | Prequential G-mean | Post-drift G-mean |
|---|---|---|
| Credit card | +0.061 [+0.045, +0.075] | |
| CIC thinned | +0.106 [+0.083, +0.121] | +0.311 |
| CIC natural (24% attacks) | +0.001 | +0.305 |

On CIC natural the prequential G-mean barely changes, because attacks are not rare there. The post-drift G-mean still gains +0.305, because new attack types are learned faster. Oversampling buys recall with false alerts (finding 3).

**2. C beats the main batch baseline KF50 on G-mean and recall, in 15 of 15 replays on every stream.**

| C against KF50 | Credit card (control) | CIC natural | CIC thinned |
|---|---|---|---|
| Prequential G-mean, C minus KF50 | +0.020 [+0.012, +0.035] | +0.026 [+0.013, +0.081] | +0.196 [+0.145, +0.285] |
| Post-drift G-mean, C minus KF50 | | +0.299 [+0.141, +0.386] | +0.435 [+0.339, +0.554] |
| Attack/fraud recall, C against KF50 | 0.824 against 0.774 | 0.988 against 0.936 | 0.939 against 0.597 |

The gap is small on credit card, where one concept holds throughout, and large where new attack types arrive. Two things besides the method differ between C and KF50, so this comparison does not isolate oversampling or the model:
- **Update frequency.** C learns from every 1,000-row batch; KF50 refits only every 50 batches (50,000 rows).
- **Tuning.** KF50 was not tuned: its forest uses Spark ML's defaults (20 trees, depth 5). The ensemble's settings were tuned on seeds 0-7.

The gap shows what online updating gains over this retraining schedule, not a measured property of KD-tree oversampling or of the base paper's method at its best settings.

**3. But KF50 raises far fewer false alerts and has higher precision on credit card and CIC natural. Not on CIC thinned.**

| | Precision, C against KF50 | False positives per replay | False positives per true positive | FPR |
|---|---|---|---|---|
| Credit card (control) | 0.086 against 0.739 (C lower in 15/15) | 2,513 against 72 | 10.7 against 0.35 | 0.0129 against 0.0004 (C higher in 15/15) |
| CIC natural | 0.987 against 0.997 (C lower in 15/15) | 5,878 against 1,393 | 0.013 against 0.003 | 0.0057 against 0.0014 (C higher in 15/15) |
| CIC thinned | 0.385 against 0.286 (C **higher** in 14/15) | 4,887 against 4,660 | 1.6 against 2.5 | 0.0048 against 0.0045 (C higher in 10/15) |

- **On credit card**, C raises about 11 false alerts for every fraud it catches. KF50 raises about one false alert per three frauds caught, but misses more frauds.
- **On CIC natural**, C has about 4× KF50's false positives. Both are rare relative to the 450,000 attacks.
- **On CIC thinned**, KF50 misses so many attacks that C's precision is higher, at a similar FPR.
- **Oversampling to 1:1 causes the low precision on credit card.**
  - Every oversampling variant duplicates fraud rows in each training batch until the two classes are equal (`oversample_ratio = 1.0`).
  - On data with 0.17% fraud, this moves the decision boundary far towards fraud: precision is 0.08-0.12 with oversampling and 0.93 without it (N), with no drift handling involved.
  - A10, which keeps fewer old rows, is the highest of the oversampling variants.
  - **Future work, not tested here:** a lower oversampling ratio (for example 1:5 or 1:10 instead of 1:1), and tuning the decision threshold. Either would have to be fixed on tuning data before any test.

**4. Reacting to drift does not help on this real data, unlike on synthetic data.** Step 3 found C better than A at 0.2% minority. Here:
- **Credit card:** C minus A is -0.001 [-0.017, +0.007], with C higher in 5 of 15 replays. Practically equal.
- **CIC thinned:** +0.001 [-0.023, +0.007], C higher in 9 of 15. Post-drift G-mean is +0.002, C higher in 8 of 15. Practically equal.
- **CIC natural:** C is **worse** than A in all 15 replays. Prequential G-mean is -0.002 [-0.004, -0.001]; post-drift G-mean is -0.062 [-0.119, -0.003].

**Limitation behind the CIC natural result** (reported as found, not retuned):
- **The cause:** the detectors were designed and fixed for rare minorities (Step 3: 0.2-1%). CIC natural has 24% attacks, which arrive in bursts as each attack type starts and stops. C's per-class error detectors raise a median of 111 drift alarms per replay (105-124) for 14 attack types, and C replaces members a median of 105 times (97-113): almost every drift alarm leads to a replacement. The class-ratio detector adds a median of 723 alarms (715-735), which are only logged and replace nothing. (An earlier version reported both kinds together as "about 840 alarms"; see `docs/AUDIT.md`, R1.)
- **A likely mechanism, not tested:** each replacement may throw away members that had learned earlier attack types. Consistent with this, median recall on DoS Slowhttptest is 0.59 for C against 0.79 for A; no run separated this mechanism from other effects of replacement.
- **Supporting comparisons:**
  - C minus H (same detectors, no replacement) is -0.055 in post-drift G-mean, C lower in 13 of 15.
  - E (a fixed schedule with about 24 replacements) does better than C: C minus E is -0.074, C lower in 15 of 15. E uses the 1% schedule here, as flagged in the plan.
- **The method as designed** does not suit streams where the positive class is frequent and bursty. Detector settings that do would have to be fixed on separate data before any test, not chosen from these results.

**5. Recall-weighted voting adds nothing, as in Step 3.**
- C minus B (recall voting against equal votes) is within ±0.003 on every stream except CIC natural post-drift G-mean, where it is -0.006 (C lower in 11 of 15).
- In 5 of 15 replays on each credit-card stream, C and B make identical predictions.

**6. Injected drift beside its uninjected control:**
- **Credit card: uninformative.**
  - Under the rule fixed before results, the drift is mild (cosine 0.988 [0.967, 0.992]).
  - Most runs show no drop at all (10-13 of 15 for each method), and methods lose 0.000-0.005 G-mean.
  - With about 145 frauds per side, nothing can be compared. It is reported but not interpreted, and it was not rerun.
- **CIC thinned:** the drift is stronger (cosine 0.811 [0.806, 0.854]).
  - Methods lose 0.016-0.028; N loses 0.060.
  - All variants recover in all 15 replays.
  - C loses slightly more than A (+0.006, 11 of 15).
- **Recovery times** range from about 50 to 1,178 positives within one variant. They are set by which attack type follows the drift, not by the method. In replay 104, A, A10, B, C, D, E and H all recover at the same flow, inside the Portscan block.

**7. Duplicates do not inflate the scores.** Scores on first-appearance rows only are within about 0.01 of the full scores. For example, C on CIC thinned scores 0.965 on first-appearance rows against 0.964 overall.

**8. Attack types that stay hard for every method:**
- Infiltration (median recall 0.29-0.38 natural, 0.56-0.65 thinned);
- DoS Slowhttptest on the natural run (0.48-0.79);
- Web SQL injection (0.69-0.77 with oversampling, 13 flows in all).

## KD-tree classifier check

**The check** (`results/step4_kk_check.md`):
- KK was refitted on the warm-up of CIC natural, replay 100, exactly as in the run; it matches the saved run on 100% of the sample.
- On 20,000 random scored rows (6,007 attacks), it was compared with scikit-learn's exact 5-NN fitted on the same oversampled training data (568,802 rows).
- **They agree on 82.45% of rows: 68.8% of attacks and 88.3% of benign flows.**

| | Attack recall | FPR |
|---|---|---|
| KK | 0.312 | 0.117 |
| Exact 5-NN | 0.000 | 0.000 |

**What it means:**
- Exact 5-NN, like the frozen forest, calls every flow benign, because the only attacks in the training data are FTP-Patator and their synthetic copies.
- **KK's CIC results are artifacts of two features of its approximate search**, not nearest-neighbour classification:
  1. **Tied split values:**
     - A query whose value equals a node's median always goes right; this happens on about 3 of the 19 splits on a query's path.
     - The oversampler puts the synthetic attacks after the original rows, and the tree splits stably by row position, so the right side of a tie holds mostly synthetic attacks.
     - The benign flows KK flags land in leaves that are 99% attack rows; benign flows it does not flag land in leaves that are 7% attack.
  2. **One-leaf search:** a query is compared only with the at most 100 rows of the leaf it reaches, chosen using 19 of the 79 features. It is never compared with nearer rows in other leaves.
- These artifacts explain KK's false-positive rate of 0.11-0.12 and its apparently perfect recall on some attack types (Botnet, DDoS, Heartbleed).
- **Decision:** KK is kept unchanged and was not rerun, as a frozen reference only. Its numbers stay in the tables but are not interpreted.

**Diagnostic (not a result; one replay, one sample, not rerun on the final seeds):**
- The same tree was rebuilt on the same training rows in random order, which removes the tie effect but keeps the one-leaf search.
- On the same 20,000 rows it agrees with exact 5-NN on 94%, with FPR 0.061 and attack recall 0.058.
- So about half of KK's disagreement comes from tied split values and the rest from the one-leaf search.

## Runtime

Median per replay, on one machine (12 logical cores, one thread per run, 2 runs at once):

| | C | A | KF50 (retrained) | KF (frozen) | KK (frozen) |
|---|---|---|---|---|---|
| CIC natural (1.48 M scored rows) | 72 s, 20,500 rows/s | 41 s | 1,402 s [348, 2,922] | 22 s | 51 s |
| CIC thinned | 40 s, 26,000 rows/s | 29 s | 495 s | 20 s | 44 s |
| Credit card | 8.3 s | 5.2 s | 32 s | 8.3 s | 9.6 s |

- **The cost of drift handling:** C costs about 1.4-1.8× A on CIC (alarms and member retraining).
- **Batch latency:** C's 95th-percentile time per batch is 78 ms on CIC natural and 41 ms on CIC thinned.
- **The retrained forest is the most expensive**, at about 12-20× C on CIC (4× on credit card), because every 50 batches it refits on a window the size of the warm-up (on CIC a median of about 315,000 rows, 221,000-411,000 across replays).
- **These runtimes are rough.** The machine was under memory pressure throughout: other programs left about 5 GB free, and the system repeatedly ran low on memory during the run.
  - KF50 on CIC natural varies 8× across replays.
  - Every variant ran 2-3× faster than in the pilot.
  - Treat the times as orders of magnitude and as ratios within one stream, not as precise throughput or latency. Step 5 measures throughput and micro-batch latency properly.

## What this means for the report

- **The claim that holds:** an online ensemble with simple random oversampling beats the base paper's approach, as retrained here (every 50,000 rows, untuned default forest), on G-mean and recall wherever new attack types arrive, at a small fraction of the retraining cost. How much of the gap comes from updating more often, and how much from tuning, was not separated.
- **The cost:** more false alerts and lower precision than the batch baseline on credit card and CIC natural. On credit card this comes from oversampling to 1:1; follow-up F1 tested lower ratios and a threshold (`docs/RESULTS_FOLLOWUP.md`, F1).
- **What did not carry over from synthetic data:** the gain from drift-triggered replacement. On real data it is neutral (credit card, CIC thinned) or harmful (CIC natural, where attacks are frequent and bursty and the drift detectors raise about 111 alarms per replay).
- **Recall-weighted voting** adds nothing on either kind of data.
