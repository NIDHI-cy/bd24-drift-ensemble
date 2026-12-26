# Step 5 parity: Spark against Step 4, row for row

Pass: predictions identical to the saved Step 4 run on every row, and alarms and replacements at the same rows.

Main runs (local[1], 1,000-row micro-batches): 60; identical: 60; rows differing in total: 0; alarm rows identical: 60; replacement rows identical: 60.
Every other run with 1,000-row blocks (local[2] and local[4], no state saving, live, restarted) was checked the same way: 55 of 55 identical.

| Seed | Stream | Variant | Rows | Rows differing | Alarms (same rows) | Replacements (same rows) |
|---|---|---|---|---|---|---|
| 0 | cic_natural | A | 1,842,246 | 0 | 0 (yes) | 0 (yes) |
| 0 | cic_natural | C | 1,842,246 | 0 | 843 (yes) | 108 (yes) |
| 0 | cic_natural | H | 1,842,246 | 0 | 815 (yes) | 0 (yes) |
| 0 | cic_thinned | A | 1,391,036 | 0 | 0 (yes) | 0 (yes) |
| 0 | cic_thinned | C | 1,391,036 | 0 | 83 (yes) | 12 (yes) |
| 0 | cic_thinned | H | 1,391,036 | 0 | 84 (yes) | 0 (yes) |
| 0 | cic_thinned_drift | A | 1,391,036 | 0 | 0 (yes) | 0 (yes) |
| 0 | cic_thinned_drift | C | 1,391,036 | 0 | 83 (yes) | 12 (yes) |
| 0 | cic_thinned_drift | H | 1,391,036 | 0 | 84 (yes) | 0 (yes) |
| 0 | credit_control | A | 250,011 | 0 | 0 (yes) | 0 (yes) |
| 0 | credit_control | C | 250,011 | 0 | 4 (yes) | 2 (yes) |
| 0 | credit_control | H | 250,011 | 0 | 4 (yes) | 0 (yes) |
| 0 | credit_drift | A | 250,011 | 0 | 0 (yes) | 0 (yes) |
| 0 | credit_drift | C | 250,011 | 0 | 5 (yes) | 3 (yes) |
| 0 | credit_drift | H | 250,011 | 0 | 5 (yes) | 0 (yes) |
| 100 | cic_natural | A | 1,765,095 | 0 | 0 (yes) | 0 (yes) |
| 100 | cic_natural | C | 1,765,095 | 0 | 844 (yes) | 111 (yes) |
| 100 | cic_natural | H | 1,765,095 | 0 | 817 (yes) | 0 (yes) |
| 100 | cic_thinned | A | 1,314,077 | 0 | 0 (yes) | 0 (yes) |
| 100 | cic_thinned | C | 1,314,077 | 0 | 87 (yes) | 11 (yes) |
| 100 | cic_thinned | H | 1,314,077 | 0 | 87 (yes) | 0 (yes) |
| 100 | cic_thinned_drift | A | 1,314,077 | 0 | 0 (yes) | 0 (yes) |
| 100 | cic_thinned_drift | C | 1,314,077 | 0 | 88 (yes) | 12 (yes) |
| 100 | cic_thinned_drift | H | 1,314,077 | 0 | 85 (yes) | 0 (yes) |
| 100 | credit_control | A | 239,213 | 0 | 0 (yes) | 0 (yes) |
| 100 | credit_control | C | 239,213 | 0 | 4 (yes) | 2 (yes) |
| 100 | credit_control | H | 239,213 | 0 | 4 (yes) | 0 (yes) |
| 100 | credit_drift | A | 239,213 | 0 | 0 (yes) | 0 (yes) |
| 100 | credit_drift | C | 239,213 | 0 | 4 (yes) | 2 (yes) |
| 100 | credit_drift | H | 239,213 | 0 | 4 (yes) | 0 (yes) |
| 101 | cic_natural | A | 1,834,945 | 0 | 0 (yes) | 0 (yes) |
| 101 | cic_natural | C | 1,834,945 | 0 | 841 (yes) | 109 (yes) |
| 101 | cic_natural | H | 1,834,945 | 0 | 812 (yes) | 0 (yes) |
| 101 | cic_thinned | A | 1,384,304 | 0 | 0 (yes) | 0 (yes) |
| 101 | cic_thinned | C | 1,384,304 | 0 | 81 (yes) | 8 (yes) |
| 101 | cic_thinned | H | 1,384,304 | 0 | 82 (yes) | 0 (yes) |
| 101 | cic_thinned_drift | A | 1,384,304 | 0 | 0 (yes) | 0 (yes) |
| 101 | cic_thinned_drift | C | 1,384,304 | 0 | 81 (yes) | 8 (yes) |
| 101 | cic_thinned_drift | H | 1,384,304 | 0 | 82 (yes) | 0 (yes) |
| 101 | credit_control | A | 248,984 | 0 | 0 (yes) | 0 (yes) |
| 101 | credit_control | C | 248,984 | 0 | 4 (yes) | 2 (yes) |
| 101 | credit_control | H | 248,984 | 0 | 4 (yes) | 0 (yes) |
| 101 | credit_drift | A | 248,984 | 0 | 0 (yes) | 0 (yes) |
| 101 | credit_drift | C | 248,984 | 0 | 4 (yes) | 2 (yes) |
| 101 | credit_drift | H | 248,984 | 0 | 4 (yes) | 0 (yes) |
| 102 | cic_natural | A | 1,701,627 | 0 | 0 (yes) | 0 (yes) |
| 102 | cic_natural | C | 1,701,627 | 0 | 838 (yes) | 100 (yes) |
| 102 | cic_natural | H | 1,701,627 | 0 | 817 (yes) | 0 (yes) |
| 102 | cic_thinned | A | 1,250,340 | 0 | 0 (yes) | 0 (yes) |
| 102 | cic_thinned | C | 1,250,340 | 0 | 88 (yes) | 11 (yes) |
| 102 | cic_thinned | H | 1,250,340 | 0 | 86 (yes) | 0 (yes) |
| 102 | cic_thinned_drift | A | 1,250,340 | 0 | 0 (yes) | 0 (yes) |
| 102 | cic_thinned_drift | C | 1,250,340 | 0 | 89 (yes) | 12 (yes) |
| 102 | cic_thinned_drift | H | 1,250,340 | 0 | 86 (yes) | 0 (yes) |
| 102 | credit_control | A | 230,741 | 0 | 0 (yes) | 0 (yes) |
| 102 | credit_control | C | 230,741 | 0 | 4 (yes) | 2 (yes) |
| 102 | credit_control | H | 230,741 | 0 | 4 (yes) | 0 (yes) |
| 102 | credit_drift | A | 230,741 | 0 | 0 (yes) | 0 (yes) |
| 102 | credit_drift | C | 230,741 | 0 | 4 (yes) | 2 (yes) |
| 102 | credit_drift | H | 230,741 | 0 | 4 (yes) | 0 (yes) |
