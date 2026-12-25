# KD-tree classifier against exact 5-NN (description only)

CIC natural, replay seed 100. KK refitted on the warm-up as in the run; the same oversampled training data (568,802 rows, 284,401 attacks) for both. 20,000 scored rows drawn at random (6,007 attacks).

- Refitted KK matches the saved run on 100.00% of the sample.
- Agreement with exact 5-NN: 82.45% (attacks 68.79%, benign 88.32%).

| | Attack recall | FPR | G-mean |
|---|---|---|---|
| KD-tree classifier (KK) | 0.312 | 0.117 | 0.525 |
| Exact 5-NN | 0.000 | 0.000 | 0.000 |
