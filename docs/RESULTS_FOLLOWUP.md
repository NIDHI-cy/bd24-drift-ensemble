# Follow-up results (F1-F3)

**Follow-up experiments**, run after Steps 3-5 were accepted and kept separate from them: the Step 3-5 results and files are unchanged. Plan, with every setting fixed before any run: `docs/FOLLOWUP_PLAN.md`.

## F1. Precision on credit card

Full tables: `results/followup_f1.md`; per-run records: `results/followup_f1_tuning_runs.csv`, `results/followup_f1_final_runs.csv`.

**Check:** the default setting (1:1) reproduced Step 4's predictions, alarms and replacements on every row (seed 0, both credit streams, C and A).

**Tuning (seeds 0-7, both credit streams, C, means over 16 replays).** Lowering the oversampling ratio trades a little recall for much higher precision:

| Setting | G-mean | Recall | Precision | False alerts per fraud caught |
|---|---|---|---|---|
| 1:1 (current) | 0.897 | 0.814 | 0.092 | 9.9 |
| 1:4 | 0.892 | 0.801 | 0.181 | 4.6 |
| 1:10 | 0.891 | 0.796 | 0.294 | 2.4 |
| 1:20 | 0.885 | 0.784 | 0.430 | 1.3 |
| 1:1 + warm-up F1 threshold | 0.840 | 0.706 | 0.780 | 0.3 |

The rule fixed in advance (G-mean within 0.02 of the best, then the highest precision) chose **1:20**. The threshold setting was not eligible: its G-mean was 0.057 below the best. Its thresholds sat just below 1 (median 0.99994), because the members' fraud probabilities are extreme, so it flags only records the members are near-certain about. It then behaves much like no oversampling (N in Step 4).

**Final, once, on seeds 100-114** (median [min, max] over 15 replays; N, KF50 and the 1:1 runs are Step 4's saved runs of the same replays):

| credit_control | G-mean | Recall | Precision | False alerts per fraud caught |
|---|---|---|---|---|
| C, 1:20 (follow-up) | 0.888 [0.883, 0.897] | 0.791 [0.781, 0.806] | 0.437 [0.330, 0.467] | 1.3 [1.1, 2.0] |
| C, 1:1 (Step 4) | 0.902 [0.885, 0.914] | 0.824 [0.796, 0.846] | 0.086 [0.073, 0.104] | 10.7 [8.7, 12.8] |
| KF50 (Step 4) | 0.880 [0.867, 0.890] | 0.774 [0.753, 0.792] | 0.739 [0.607, 0.793] | 0.4 [0.3, 0.6] |
| N (Step 4) | 0.840 [0.833, 0.858] | 0.706 [0.694, 0.736] | 0.926 [0.890, 0.941] | 0.1 [0.1, 0.1] |

credit_drift gives the same picture (C at 1:20: G-mean 0.885, recall 0.784, precision 0.436, 1.3 false alerts per fraud caught).

- **Against its own 1:1 setting,** C at 1:20 cuts false alerts per fraud caught from about 11 to about 1.3 (precision 0.086 to 0.437), for 0.011 G-mean and 0.030 recall (lower in 15 of 15 replays on both streams).
- **Against KF50,** C at 1:20 still has higher G-mean (+0.011 and +0.013) and recall (+0.020 and +0.024) in 15 of 15 replays, but lower precision (−0.30 and −0.31, lower in 15 of 15). The precision gap to the batch baseline narrows from about 0.65 to about 0.30 but does not close.
- **A at 1:20** gives practically the same results as C (precision 0.436 and 0.432), as at 1:1: drift handling does not matter on these streams.
- This is one setting chosen on tuning seeds and reported once. The main Step 4 results (1:1) are unchanged.
- **The tuning and final replays are not independent samples.** The seeds never overlap, but every replay is a random 90% of the same 284,807 credit-card rows, so tuning and final replays share most of their rows. The final results may therefore be somewhat optimistic for new data.
- **1:20 was the most extreme ratio tested**, so a still lower ratio might do better. It was not tested, to avoid choosing a setting after seeing these results.
- **F1 covers credit card only.** The CIC conclusions remain those of Step 4, at 1:1.

![Follow-up F1: precision against recall on credit card](../results/followup_f1_pr.png)

*Figure (`results/followup_f1_pr.png`): precision against fraud recall for C at each setting, KF50 and N, on credit_control (left) and credit_drift (right). Points are medians, bars the minimum to maximum. Filled circles: seeds 100-114, 15 replays (C at 1:20 from this follow-up; C at 1:1, KF50 and N from Step 4's saved runs). Hollow diamonds: C at 1:4, 1:10 and 1:1 + threshold, which were run only on the tuning seeds 0-7 (8 replays) and have no runs on seeds 100-114, so they are not directly comparable with the filled points. The thin line joins the four oversampling ratios. Only existing runs are used.*

## F2. Delayed labels

Plan: `docs/FOLLOWUP_PLAN.md` (F2, with C at 1:20 added before any run). Full tables: `results/followup_f2.md`; per-run scores: `results/followup_f2_runs.csv`.

**Setup.** A row's label reaches the method only k rows after the row was predicted: detectors, recall weights, replacement, training and C's own G-mean all wait. KF50 retrains only on rows whose labels have arrived. Every prediction is still scored against its true label at once. k = 0, 10,000 and 50,000 rows; seeds 100-114, 15 replays per cell; median [min, max]. 50,000 rows is 24-27% of credit_control's scored rows (184,741-205,194 per replay) and about 5% of cic_thinned's (1,028,727-1,029,723). The last k labels of a stream are never used.

**Checks.** 287 runs, none failed: 281 in `f2-run` and 6 in the earlier `f2-check`. After the audit fix R7 (below), the 90 runs of C at k > 0 were rerun, also without failures. All 77 k = 0 runs (A and C at 1:1 on both streams, C at 1:20 on credit card, KF50 on seed 100) are identical to their references on every row (Step 4, or F1 for C at 1:20). KF50 at k = 0 on seeds 101-114 is Step 4's run. Run time was 17,009 s (4.7 hours) with 2 workers. Times are not compared, so no runs are flagged.

**Credit card (credit_control).**
- **G-mean and recall barely move for any method.** Paired medians against k = 0 stay within ±0.013, and the direction varies across replays. The one consistent drop is C at k = 50,000: G-mean −0.011, lower in 13 of 15 replays.
- **Precision falls for the online methods as k grows.** At k = 50,000, A falls by 0.039, C by 0.044 and C at 1:20 by 0.096, each lower in 15 of 15 replays. For C at 1:20, false alerts per fraud caught rise from a median of 1.3 to 1.8. The four worst replays reach 3.7-5.3, against at most 2.0 at k = 0.
- **KF50's precision is mixed:** +0.070 at k = 10,000 (11 replays higher, 4 lower) and −0.039 at k = 50,000 (6 higher, 9 lower).

**CIC-IDS2017 thinned (cic_thinned).**
- **The delay hurts every method badly.**
  - At k = 10,000, G-mean falls by 0.108 (A), 0.117 (C) and 0.229 (KF50).
  - At k = 50,000, it falls by 0.51 (A), 0.45 (C) and 0.36 (KF50).
  - All of these drops are lower in 15 of 15 replays.
- **At k = 50,000, attack recall drops from about 0.94 to 0.22-0.26** for A and C.
- **A likely reason, not tested:** in this stream, attack types arrive in bursts after first appearing. With a delay, a burst's labels arrive only after most of the burst has been scored.

**Test of the burst explanation (saved F2 predictions only, no reruns).** Files: `results/followup_f2_bursts.md`, `.csv` and `.png`; stage `f2-bursts`.
- **Blocks.** Step 4's attack blocks: each attack type with scored flows, 14 per replay. A block's length is the rows from its first to its last scored flow: 1,815 to 72,027 over all replays (medians per attack type 5,008 to 70,497).
- **Predictions.** (a) Recall lost to a delay is larger for blocks shorter than k. (b) Within a block, flows in the first k rows lose more recall than later flows, which are predicted after the block's first labels have arrived. They were written before the analysis ran, but only in the code's docstring, committed together with the results (`3a66cf8`), so git cannot confirm the order.
- **Loss measure.** Recall at k = 0 minus recall at k, paired by replay and block; medians over (replay, block) pairs.
- **How much evidence this is.** The n values count (replay, block) pairs, not independent units: there are only 14 attack types, the 15 replays share most of their rows, and a block's length is fixed by its attack type, so "short blocks" means the same 3 attack types in every replay. The test is descriptive and weaker than its n suggests.

| Method | k | Blocks shorter than k | Blocks at least k long | Flows in a block's first k rows | Later flows |
|---|---|---|---|---|---|
| A | 10,000 | 0.36 (n = 45) | 0.24 (n = 165) | 0.57 (n = 210) | 0.09 (n = 165) |
| A | 50,000 | 0.93 (n = 168) | 0.55 (n = 42) | 0.88 (n = 210) | 0.54 (n = 42) |
| C | 10,000 | 0.20 (n = 45) | 0.24 (n = 165) | 0.59 (n = 210) | 0.04 (n = 165) |
| C | 50,000 | 0.94 (n = 168) | 0.56 (n = 42) | 0.89 (n = 210) | 0.56 (n = 42) |
| KF50 | 10,000 | 0.00 (n = 45) | 0.18 (n = 165) | 0.00 (n = 210) | 0.27 (n = 165) |
| KF50 | 50,000 | 0.30 (n = 168) | 0.12 (n = 42) | 0.19 (n = 210) | 0.23 (n = 42) |

- **For A and C, the data support the explanation for most of the loss, but not all of it.**
  - Prediction (b) holds clearly. At k = 10,000, early flows lose 0.57-0.59 of recall and later flows only 0.04-0.09. At k = 50,000 the figures are 0.88-0.89 against 0.54-0.56.
  - Prediction (a) holds at k = 50,000 (0.93-0.94 against 0.55-0.56) and for A at k = 10,000. For C at k = 10,000 it fails: 0.20 against 0.24. Only 3 blocks per replay are shorter than 10,000 rows.
  - The burst mechanism does not explain the 0.54-0.56 still lost by later flows at k = 50,000. A likely part of it, not separated here: the model has also missed the most recent 50,000 rows of history. Also, the DDoS block lies in the stream's last 50,000 rows, so it gets no labels at all at that delay; its recall falls from 0.98 to 0 for A and C.
- **For KF50 this is not a test.** It retrains only every 50,000 rows, so even at k = 0 it caught just 0.18 of the flows in a block's first 10,000 rows (A and C: 0.87). There was little early recall left to lose. Its losses are spread through the block and do not concentrate in short blocks or early flows.

![Follow-up F2: attack recall per attack block on cic_thinned](../results/followup_f2_bursts.png)

*Figure (`results/followup_f2_bursts.png`): attack recall in each of the 14 attack blocks of cic_thinned, against block length in rows (log scale), for A, C and KF50 at k = 0, 10,000 and 50,000. Points are medians, bars the minimum to maximum over 15 replays. Points at one block are shifted slightly sideways so they do not hide each other. Dotted lines mark the two delays. Saved F2 predictions only; KF50 at k = 0 uses Step 4's runs.*

**Correction: audit fix R7 (2026-12-27).** The first F2 runs had a bug that affected only C at k > 0. When C replaced members, the batches already predicted but still waiting for their labels carried the votes of the retired members. When those labels arrived, the new members' recall weights and ranking were updated with the retired members' votes. The fix updates, for each delayed batch, only the members that voted on it (`docs/AUDIT.md`, R7; a test fails on the old code). k = 0 is unaffected: its 77 runs are identical to their references, before and after. Only the 90 runs of C at k = 10,000 and 50,000 were rerun (1:1 on both streams, 1:20 on credit card, seeds 100-114); A, KF50 and every k = 0 run are unchanged. All F2 numbers above and below are from the rerun. Change, rerun minus before (median [min, max] over 15 replays; `results/followup_f2_r7_change.md`):

| Stream | C at | k | Rows with a different prediction | G-mean | Recall | Precision |
|---|---|---|---|---|---|---|
| credit_control | 1:1 | 10,000 | 2 [0, 532] | 0.000 [-0.001, +0.002] | 0.000 [0.000, +0.003] | 0.000 [-0.002, 0.000] |
| credit_control | 1:1 | 50,000 | 21 [0, 2,843] | 0.000 [-0.006, 0.000] | 0.000 [-0.007, 0.000] | 0.000 [-0.007, 0.000] |
| credit_control | 1:20 | 10,000 | 0 [0, 4] | 0.000 | 0.000 | 0.000 [0.000, 0.000] |
| credit_control | 1:20 | 50,000 | 0 [0, 3] | 0.000 | 0.000 | 0.000 [0.000, 0.000] |
| cic_thinned | 1:1 | 10,000 | 859 [554, 1,698] | +0.002 [-0.042, +0.005] | +0.004 [-0.071, +0.008] | -0.008 [-0.032, -0.002] |
| cic_thinned | 1:1 | 50,000 | 1,288 [221, 2,560] | +0.002 [-0.214, +0.108] | +0.001 [-0.158, +0.119] | -0.003 [-0.096, +0.028] |

- **Credit card: practically no change.** At most a few thousand rows of about 190,000 change, and no metric moves by more than 0.007 in any replay.
- **CIC thinned: small in the median, large in single replays at k = 50,000.** The median change is +0.002 in G-mean at both delays. At k = 50,000 one replay falls by 0.21 and another rises by 0.11. Replacement counts stay close to the old ones (at k = 50,000 a median of 16, against 17 before).
- **Effects on the tables.** At k = 10,000, C's median G-mean on cic_thinned falls from 0.865 to 0.834. That is mostly one replay (seed 112: 0.876 to 0.834) moving across a gap in the middle of the distribution; its paired change against k = 0 moves only from −0.108 to −0.117. At k = 50,000, C's drop against k = 0 is −0.454 instead of −0.472, and its lead over KF50 is +0.112 instead of +0.089.
- **Individual replays at k = 50,000 on cic_thinned are not reliable.** A small implementation detail, which members' weights a delayed batch updates, moved single replays by −0.21 to +0.11 G-mean, while the median moved by +0.002. Each replay's result there is highly sensitive to small differences, so only the medians and the paired counts (replays higher / lower) should be relied on, not single replays or the extremes of the ranges.
- **No conclusion changes.** The delay still hurts every method badly on CIC thinned and mainly precision on credit card. The C vs KF50 ranking is unchanged at every k, and A and C still behave alike.

**Does the C vs KF50 ranking change as k grows?**
- **On credit card, no.** C (1:1 and 1:20) and A have higher G-mean and recall than KF50, and lower precision, at every k.
  - At 1:1, C is ahead on G-mean in 15 of 15 replays at every k.
  - At 1:20, it is ahead in 13 of 15 at k = 10,000 and 14 of 15 at k = 50,000.
  - The precision gap to KF50 stays about 0.3 at 1:20 and about 0.65-0.73 at 1:1.
- **On CIC thinned, the median ranking holds but becomes less consistent.**
  - C's G-mean lead over KF50 is +0.196 at k = 0 and +0.338 at k = 10,000; KF50 degrades faster. C is ahead in 15 of 15 replays at both.
  - At k = 50,000, the lead shrinks to +0.112, with C ahead in 12 replays and behind in 3.
  - A behaves the same as C.
- **A against C:** as at k = 0, drift handling makes no practical difference at any delay.

**Limits.**
- On cic_thinned at k = 50,000, single replays are highly sensitive to small implementation details (the R7 fix moved them by −0.21 to +0.11 G-mean), so only medians and paired counts should be relied on.
- One delay applies to every row. Real label delays vary, and fraud labels can take weeks.
- Only three values of k were tested.
- F2 covers credit_control and cic_thinned only.
- The CIC conclusions use 1:1 oversampling, as in Step 4.

### credit_control

| Method | k (rows) | G-mean | Recall | Precision | False alerts per positive caught |
|---|---|---|---|---|---|
| A | 0 | 0.903 [0.888, 0.914] | 0.826 [0.799, 0.846] | 0.078 [0.068, 0.092] | 11.9 [9.9, 13.8] |
| A | 10,000 | 0.904 [0.898, 0.912] | 0.837 [0.821, 0.853] | 0.058 [0.031, 0.082] | 16.1 [11.2, 30.8] |
| A | 50,000 | 0.901 [0.878, 0.917] | 0.842 [0.789, 0.860] | 0.039 [0.025, 0.073] | 24.7 [12.7, 39.6] |
| C | 0 | 0.902 [0.885, 0.914] | 0.824 [0.796, 0.846] | 0.086 [0.073, 0.104] | 10.7 [8.7, 12.8] |
| C | 10,000 | 0.904 [0.890, 0.913] | 0.835 [0.803, 0.853] | 0.062 [0.034, 0.106] | 15.2 [8.4, 28.1] |
| C | 50,000 | 0.891 [0.870, 0.906] | 0.824 [0.771, 0.850] | 0.045 [0.024, 0.076] | 21.2 [12.2, 40.7] |
| C at 1:20 | 0 | 0.888 [0.883, 0.897] | 0.791 [0.781, 0.806] | 0.437 [0.330, 0.467] | 1.3 [1.1, 2.0] |
| C at 1:20 | 10,000 | 0.889 [0.883, 0.900] | 0.792 [0.781, 0.812] | 0.407 [0.147, 0.444] | 1.5 [1.3, 5.8] |
| C at 1:20 | 50,000 | 0.888 [0.873, 0.900] | 0.791 [0.763, 0.812] | 0.359 [0.158, 0.391] | 1.8 [1.6, 5.3] |
| KF50 | 0 | 0.880 [0.867, 0.890] | 0.774 [0.753, 0.792] | 0.739 [0.607, 0.793] | 0.4 [0.3, 0.6] |
| KF50 | 10,000 | 0.877 [0.873, 0.892] | 0.770 [0.762, 0.795] | 0.796 [0.727, 0.818] | 0.3 [0.2, 0.4] |
| KF50 | 50,000 | 0.874 [0.864, 0.884] | 0.765 [0.748, 0.781] | 0.700 [0.526, 0.825] | 0.4 [0.2, 0.9] |

Paired differences against k = 0 (median [min, max]; replays higher / lower):

| Method | k | G-mean | Recall | Precision |
|---|---|---|---|---|
| A | 10,000 | 0.002 [-0.012, 0.015] (9 / 6) | 0.013 [-0.010, 0.035] (11 / 4) | -0.019 [-0.039, -0.007] (0 / 15) |
| A | 50,000 | -0.004 [-0.013, 0.013] (4 / 11) | 0.007 [-0.018, 0.045] (11 / 3) | -0.039 [-0.051, -0.016] (0 / 15) |
| C | 10,000 | 0.006 [-0.012, 0.017] (10 / 5) | 0.010 [-0.014, 0.047] (10 / 5) | -0.025 [-0.050, 0.010] (4 / 11) |
| C | 50,000 | -0.011 [-0.022, 0.004] (2 / 13) | -0.004 [-0.027, 0.027] (6 / 8) | -0.044 [-0.065, -0.015] (0 / 15) |
| C at 1:20 | 10,000 | -0.000 [-0.006, 0.008] (7 / 8) | 0.000 [-0.010, 0.017] (7 / 5) | -0.036 [-0.220, 0.009] (3 / 12) |
| C at 1:20 | 50,000 | -0.001 [-0.011, 0.004] (5 / 10) | 0.000 [-0.019, 0.010] (5 / 7) | -0.096 [-0.232, -0.054] (0 / 15) |
| KF50 | 10,000 | 0.000 [-0.008, 0.006] (8 / 7) | 0.000 [-0.014, 0.011] (6 / 4) | 0.070 [-0.042, 0.189] (11 / 4) |
| KF50 | 50,000 | -0.004 [-0.015, 0.008] (3 / 12) | -0.007 [-0.027, 0.015] (3 / 12) | -0.039 [-0.090, 0.036] (6 / 9) |

Paired differences against KF50 at the same k (median [min, max]; replays higher / lower):

| Method − KF50 | k | G-mean | Recall | Precision |
|---|---|---|---|---|
| A | 0 | 0.023 [0.014, 0.036] (15 / 0) | 0.052 [0.035, 0.074] (15 / 0) | -0.662 [-0.720, -0.527] (0 / 15) |
| A | 10,000 | 0.025 [0.016, 0.038] (15 / 0) | 0.069 [0.042, 0.082] (15 / 0) | -0.735 [-0.782, -0.658] (0 / 15) |
| A | 50,000 | 0.025 [0.009, 0.034] (15 / 0) | 0.073 [0.032, 0.097] (15 / 0) | -0.648 [-0.795, -0.487] (0 / 15) |
| C | 0 | 0.020 [0.012, 0.035] (15 / 0) | 0.047 [0.030, 0.071] (15 / 0) | -0.666 [-0.716, -0.513] (0 / 15) |
| C | 10,000 | 0.028 [0.008, 0.037] (15 / 0) | 0.069 [0.025, 0.085] (15 / 0) | -0.730 [-0.779, -0.648] (0 / 15) |
| C | 50,000 | 0.016 [0.000, 0.027] (15 / 0) | 0.052 [0.014, 0.082] (15 / 0) | -0.646 [-0.801, -0.487] (0 / 15) |
| C at 1:20 | 0 | 0.011 [0.003, 0.020] (15 / 0) | 0.020 [0.007, 0.037] (15 / 0) | -0.297 [-0.441, -0.187] (0 / 15) |
| C at 1:20 | 10,000 | 0.011 [-0.001, 0.023] (13 / 2) | 0.022 [0.000, 0.043] (13 / 0) | -0.379 [-0.666, -0.319] (0 / 15) |
| C at 1:20 | 50,000 | 0.015 [-0.005, 0.024] (14 / 1) | 0.028 [-0.007, 0.043] (14 / 1) | -0.333 [-0.650, -0.161] (0 / 15) |

### cic_thinned

| Method | k (rows) | G-mean | Recall | Precision | False alerts per positive caught |
|---|---|---|---|---|---|
| A | 0 | 0.965 [0.943, 0.979] | 0.936 [0.894, 0.963] | 0.345 [0.333, 0.382] | 1.9 [1.6, 2.0] |
| A | 10,000 | 0.863 [0.817, 0.884] | 0.749 [0.672, 0.787] | 0.261 [0.234, 0.283] | 2.8 [2.5, 3.3] |
| A | 50,000 | 0.464 [0.306, 0.581] | 0.217 [0.094, 0.340] | 0.092 [0.044, 0.133] | 9.8 [6.5, 21.8] |
| C | 0 | 0.964 [0.939, 0.975] | 0.939 [0.885, 0.955] | 0.385 [0.186, 0.426] | 1.6 [1.3, 4.4] |
| C | 10,000 | 0.834 [0.742, 0.903] | 0.700 [0.554, 0.821] | 0.264 [0.240, 0.303] | 2.8 [2.3, 3.2] |
| C | 50,000 | 0.509 [0.255, 0.599] | 0.261 [0.065, 0.361] | 0.117 [0.038, 0.164] | 7.6 [5.1, 25.1] |
| KF50 | 0 | 0.771 [0.678, 0.796] | 0.597 [0.460, 0.637] | 0.286 [0.228, 0.353] | 2.5 [1.8, 3.4] |
| KF50 | 10,000 | 0.514 [0.379, 0.560] | 0.265 [0.144, 0.315] | 0.152 [0.102, 0.176] | 5.6 [4.7, 8.8] |
| KF50 | 50,000 | 0.411 [0.300, 0.420] | 0.170 [0.090, 0.178] | 0.105 [0.049, 0.125] | 8.5 [7.0, 19.2] |

Paired differences against k = 0 (median [min, max]; replays higher / lower):

| Method | k | G-mean | Recall | Precision |
|---|---|---|---|---|
| A | 10,000 | -0.108 [-0.140, -0.077] (0 / 15) | -0.199 [-0.251, -0.141] (0 / 15) | -0.088 [-0.105, -0.077] (0 / 15) |
| A | 50,000 | -0.512 [-0.644, -0.383] (0 / 15) | -0.717 [-0.830, -0.595] (0 / 15) | -0.260 [-0.316, -0.210] (0 / 15) |
| C | 10,000 | -0.117 [-0.203, -0.065] (0 / 15) | -0.205 [-0.343, -0.122] (0 / 15) | -0.113 [-0.157, 0.091] (1 / 14) |
| C | 50,000 | -0.454 [-0.692, -0.356] (0 / 15) | -0.681 [-0.847, -0.546] (0 / 15) | -0.265 [-0.347, -0.047] (0 / 15) |
| KF50 | 10,000 | -0.229 [-0.312, -0.176] (0 / 15) | -0.304 [-0.400, -0.226] (0 / 15) | -0.135 [-0.201, -0.097] (0 / 15) |
| KF50 | 50,000 | -0.363 [-0.471, -0.261] (0 / 15) | -0.431 [-0.507, -0.286] (0 / 15) | -0.191 [-0.242, -0.148] (0 / 15) |

Paired differences against KF50 at the same k (median [min, max]; replays higher / lower):

| Method − KF50 | k | G-mean | Recall | Precision |
|---|---|---|---|---|
| A | 0 | 0.201 [0.153, 0.283] (15 / 0) | 0.355 [0.268, 0.467] (15 / 0) | 0.058 [-0.010, 0.136] (14 / 1) |
| A | 10,000 | 0.331 [0.264, 0.458] (15 / 0) | 0.478 [0.368, 0.562] (15 / 0) | 0.110 [0.083, 0.158] (15 / 0) |
| A | 50,000 | 0.058 [-0.115, 0.259] (11 / 4) | 0.052 [-0.084, 0.236] (11 / 4) | 0.008 [-0.049, 0.075] (8 / 7) |
| C | 0 | 0.196 [0.145, 0.285] (15 / 0) | 0.344 [0.253, 0.479] (15 / 0) | 0.087 [-0.167, 0.161] (14 / 1) |
| C | 10,000 | 0.338 [0.201, 0.416] (15 / 0) | 0.453 [0.259, 0.576] (15 / 0) | 0.125 [0.089, 0.148] (15 / 0) |
| C | 50,000 | 0.112 [-0.165, 0.201] (12 / 3) | 0.108 [-0.112, 0.187] (12 / 3) | 0.015 [-0.058, 0.057] (11 / 4) |

## F3. Distributed scoring

Plan: `docs/FOLLOWUP_PLAN.md` (F3, reduced before any run). Full tables: `results/followup_f3.md`, `results/followup_f3_parity.csv`, `results/followup_f3_throughput.csv`; log: `BD24_DATA/followup/f3/log.txt`.

**Setup.**
- For each scored micro-batch, the driver broadcasts the current members.
- The executors decode the rows and compute every member's vote with `mapInPandas`. The rows are split into one partition per core, because the Kafka topic has one partition.
- The driver passes those votes to the unchanged pipeline step. Training, detectors and weights stay on the driver.
- A block that is not exactly one micro-batch is voted on by the driver and counted as a fallback.

**Parity.**
- C on seed 0, all five streams, at `local[1]`: identical to Step 4 on every row, with the same alarms and replacements.
- All 9 throughput runs on replay 100 are also identical to Step 4.
- Every run had exactly one driver fallback block: the stream's last, partial block. All other scored blocks used executor votes (191 to 1,477 per run).

**Throughput.** Each run is compared with Step 5's driver-mode run on the same replay, stream, core count and settings: 1,000-row micro-batches, state saving on.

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

*Flags.* "low memory" means less than 1.0 GB of free host memory at the start or end of the run, a rule fixed before the runs. The low readings, 0.88-0.93 GB, fall between runs, and the flagged runs' ratios are in line with the unflagged ones. The Step 5 driver-mode run for cic_natural at `local[1]` was itself flagged in Step 5 for memory pressure. Its 2,811 rows/s is below the 3,978 rows/s of the same stream at `local[2]`, so its ratio of 0.77 probably overstates distributed mode. No run had a pause of more than 60 s between micro-batches.

**Findings.**
- **Distributed scoring is slower than driver mode in all 9 runs:** 0.39-0.77 of driver throughput, or 0.39-0.60 without the flagged baseline. In rows/s, distributed mode reaches 1,713-2,258, against 2,811-5,236 in driver mode.
- **More cores did not help, and may make distributed mode slower (suggestive only).**
  - credit_control: 1,943, 1,814 and 1,713 rows/s at `local[1]`, `[2]` and `[4]`.
  - cic_thinned: 2,258, 1,858 and 1,782 rows/s.
  - cic_natural: 2,162, 1,892 and 1,731 rows/s, or 790, 888 and 967 s of run time.
  - The drop from `local[1]` to `local[4]` is 12-21%. There is one run per setting, and Step 5's driver-mode throughput varied by 11-38% across three replays of the same setting, so the drop is within run-to-run noise and the trend is not established.
  - A possible reason, not tested: splitting a 1,000-row micro-batch into more partitions adds a shuffle and more tasks, with almost no scoring work to share.
- **The cost is the extra Spark job, not the broadcast.**
  - Broadcasting the members takes about 5 ms.
  - Reading plus voting takes a median of 229-367 ms per micro-batch, against 53-97 ms for reading, decoding and voting on the driver.
  - Median trigger time rises from 174-330 ms to 418-560 ms.
  - Scoring on the driver took about 4 ms per micro-batch in Step 5. Moving it to the executors replaces those 4 ms with a second Spark job per micro-batch. That job includes a Python worker round trip, Arrow serialisation and, with 2 or more cores, a repartition; how its time splits between them was not measured. Only read-plus-votes time and broadcast time were.
- **Conclusion.** At 1,000-row micro-batches, scoring is too small a share of the work to gain from distribution, and Spark's per-job overhead dominates. Larger micro-batches would spread that overhead over more rows, but they were not tested, so it is not known whether distribution would then pay off.

**Limits.**
- Replay 100 only, so there is one run per setting and no ranges.
- One laptop, with Spark in a 4 GB Docker container.
- `local[n]` runs executors as threads and Python workers on the same machine. A real cluster adds network cost but also real extra machines, and this was not tested.
- Only scoring is distributed; training stays on the driver.
