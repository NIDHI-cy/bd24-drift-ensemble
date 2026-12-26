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
- **1:20 was the most extreme ratio tested**, so a still lower ratio might do better. It was not tested, to avoid choosing a setting after seeing these results.
- **F1 covers credit card only.** The CIC conclusions remain those of Step 4, at 1:1.

![Follow-up F1: precision against recall on credit card](../results/followup_f1_pr.png)

*Figure (`results/followup_f1_pr.png`): precision against fraud recall for C at each setting, KF50 and N, on credit_control (left) and credit_drift (right). Points are medians, bars the minimum to maximum. Filled circles: seeds 100-114, 15 replays (C at 1:20 from this follow-up; C at 1:1, KF50 and N from Step 4's saved runs). Hollow diamonds: C at 1:4, 1:10 and 1:1 + threshold, which were run only on the tuning seeds 0-7 (8 replays) and have no runs on seeds 100-114, so they are not directly comparable with the filled points. The thin line joins the four oversampling ratios. Only existing runs are used.*
