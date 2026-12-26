# Follow-up F1: precision on credit card

**Follow-up experiment**, separate from the Step 3-5 results, which are unchanged. Plan: `docs/FOLLOWUP_PLAN.md`.

## Tuning (seeds 0-7, credit_control and credit_drift; mean over the 16 replays)

Selection rule, fixed before any run: C, mean over seeds 0-7 and both credit streams: G-mean >= best - 0.02, then highest precision; ties within 0.005 go to the setting closest to R1 (order R1, R4, R10, R20, T).

| Variant | Setting | G-mean | Recall | Precision | False alerts per fraud caught | FPR | |
|---|---|---|---|---|---|---|---|
| C | 1:1 (current) | 0.897 | 0.814 | 0.092 | 9.9 | 0.0118 | eligible |
| C | 1:4 | 0.892 | 0.801 | 0.181 | 4.6 | 0.0054 | eligible |
| C | 1:10 | 0.891 | 0.796 | 0.294 | 2.4 | 0.0028 | eligible |
| C | 1:20 | 0.885 | 0.784 | 0.430 | 1.3 | 0.0015 | **chosen** |
| C | 1:1 + warm-up F1 threshold | 0.840 | 0.706 | 0.780 | 0.3 | 0.0003 |  |
| A | 1:1 (current) | 0.896 | 0.815 | 0.077 | 12.2 | 0.0145 |  |
| A | 1:4 | 0.893 | 0.802 | 0.174 | 4.8 | 0.0057 |  |
| A | 1:10 | 0.891 | 0.796 | 0.287 | 2.5 | 0.0029 |  |
| A | 1:20 | 0.886 | 0.785 | 0.425 | 1.4 | 0.0016 |  |
| A | 1:1 + warm-up F1 threshold | 0.841 | 0.707 | 0.781 | 0.3 | 0.0003 |  |

Thresholds chosen on the warm-up (setting T): median 0.99994 [0.99964, 1.00000] (the members' fraud probabilities are extreme: on seed 0, credit_control, the median warm-up score of a fraud is 1.0, so the F1-best cut lies just below 1).

## Final: 1:20 on seeds 100-114, once

Median [min, max] over the 15 replays. N, KF50 and the 1:1 runs of C and A are Step 4's saved runs of the same replays.

### credit_control

| Method | G-mean | Recall | Precision | False alerts per fraud caught | FPR |
|---|---|---|---|---|---|
| C (R20) | 0.888 [0.883, 0.897] | 0.791 [0.781, 0.806] | 0.437 [0.330, 0.467] | 1.3 [1.1, 2.0] | 0.0015 [0.0013, 0.0023] |
| A (R20) | 0.891 [0.883, 0.897] | 0.795 [0.781, 0.806] | 0.436 [0.385, 0.467] | 1.3 [1.1, 1.6] | 0.0016 [0.0013, 0.0018] |
| C (Step 4, 1:1) | 0.902 [0.885, 0.914] | 0.824 [0.796, 0.846] | 0.086 [0.073, 0.104] | 10.7 [8.7, 12.8] | 0.0129 [0.0107, 0.0151] |
| A (Step 4, 1:1) | 0.903 [0.888, 0.914] | 0.826 [0.799, 0.846] | 0.078 [0.068, 0.092] | 11.9 [9.9, 13.8] | 0.0146 [0.0126, 0.0162] |
| KF50 (Step 4) | 0.880 [0.867, 0.890] | 0.774 [0.753, 0.792] | 0.739 [0.607, 0.793] | 0.4 [0.3, 0.6] | 0.0004 [0.0003, 0.0007] |
| N (Step 4) | 0.840 [0.833, 0.858] | 0.706 [0.694, 0.736] | 0.926 [0.890, 0.941] | 0.1 [0.1, 0.1] | 0.0001 [0.0001, 0.0001] |

Paired differences per replay (median [min, max]; replays where the first is higher / lower):

| Comparison | G-mean | Recall | Precision |
|---|---|---|---|
| C (R20) − KF50 (Step 4) | 0.011 [0.003, 0.020] (15 / 0) | 0.020 [0.007, 0.037] (15 / 0) | -0.297 [-0.441, -0.187] (0 / 15) |
| C (R20) − C (Step 4, 1:1) | -0.011 [-0.023, -0.002] (0 / 15) | -0.030 [-0.051, -0.014] (0 / 15) | 0.345 [0.243, 0.390] (15 / 0) |
| C (R20) − N (Step 4) | 0.048 [0.039, 0.052] (15 / 0) | 0.085 [0.069, 0.092] (15 / 0) | -0.489 [-0.595, -0.452] (0 / 15) |

### credit_drift

| Method | G-mean | Recall | Precision | False alerts per fraud caught | FPR |
|---|---|---|---|---|---|
| C (R20) | 0.885 [0.882, 0.895] | 0.784 [0.779, 0.802] | 0.436 [0.329, 0.475] | 1.3 [1.1, 2.0] | 0.0015 [0.0013, 0.0023] |
| A (R20) | 0.886 [0.877, 0.895] | 0.786 [0.771, 0.802] | 0.432 [0.380, 0.475] | 1.3 [1.1, 1.6] | 0.0015 [0.0013, 0.0018] |
| C (Step 4, 1:1) | 0.902 [0.884, 0.912] | 0.824 [0.792, 0.843] | 0.086 [0.065, 0.106] | 10.6 [8.4, 14.4] | 0.0126 [0.0103, 0.0169] |
| A (Step 4, 1:1) | 0.901 [0.884, 0.915] | 0.824 [0.792, 0.848] | 0.078 [0.066, 0.093] | 11.9 [9.8, 14.1] | 0.0143 [0.0124, 0.0167] |
| KF50 (Step 4) | 0.873 [0.863, 0.884] | 0.763 [0.746, 0.781] | 0.742 [0.571, 0.810] | 0.3 [0.2, 0.8] | 0.0004 [0.0003, 0.0009] |
| N (Step 4) | 0.840 [0.836, 0.862] | 0.706 [0.698, 0.743] | 0.921 [0.875, 0.941] | 0.1 [0.1, 0.1] | 0.0001 [0.0001, 0.0001] |

Paired differences per replay (median [min, max]; replays where the first is higher / lower):

| Comparison | G-mean | Recall | Precision |
|---|---|---|---|
| C (R20) − KF50 (Step 4) | 0.013 [0.009, 0.020] (15 / 0) | 0.024 [0.017, 0.036] (15 / 0) | -0.309 [-0.466, -0.139] (0 / 15) |
| C (R20) − C (Step 4, 1:1) | -0.011 [-0.024, -0.001] (0 / 15) | -0.031 [-0.051, -0.011] (0 / 15) | 0.349 [0.239, 0.405] (15 / 0) |
| C (R20) − N (Step 4) | 0.046 [0.033, 0.052] (15 / 0) | 0.080 [0.059, 0.092] (15 / 0) | -0.484 [-0.573, -0.439] (0 / 15) |

