# Step 5 parity: Spark against Step 4, row for row

Pass: predictions identical to the saved Step 4 run on every row, and alarms and replacements at the same rows.

Main runs (local[1], 1,000-row micro-batches): 60; identical: 60; rows differing in total: 0; alarm rows identical: 60; replacement rows identical: 60.
Every other run with 1,000-row blocks (local[2] and local[4], no state saving, live, restarted) was checked the same way: 55 of 55 identical.

Alarms are split into drift alarms (per-class error detectors; only these clear rows or replace members) and class-ratio alarms (logged only), from the alarm rows of the identical Step 4 run and the replay's labels.

| Seed | Stream | Variant | Rows | Rows differing | Alarms: drift + ratio (same rows) | Replacements (same rows) |
|---|---|---|---|---|---|---|
| 0 | cic_natural | A | 1,842,246 | 0 | 0 + 0 (yes) | 0 (yes) |
| 0 | cic_natural | C | 1,842,246 | 0 | 119 + 724 (yes) | 108 (yes) |
| 0 | cic_natural | H | 1,842,246 | 0 | 91 + 724 (yes) | 0 (yes) |
| 0 | cic_thinned | A | 1,391,036 | 0 | 0 + 0 (yes) | 0 (yes) |
| 0 | cic_thinned | C | 1,391,036 | 0 | 9 + 74 (yes) | 12 (yes) |
| 0 | cic_thinned | H | 1,391,036 | 0 | 10 + 74 (yes) | 0 (yes) |
| 0 | cic_thinned_drift | A | 1,391,036 | 0 | 0 + 0 (yes) | 0 (yes) |
| 0 | cic_thinned_drift | C | 1,391,036 | 0 | 9 + 74 (yes) | 12 (yes) |
| 0 | cic_thinned_drift | H | 1,391,036 | 0 | 10 + 74 (yes) | 0 (yes) |
| 0 | credit_control | A | 250,011 | 0 | 0 + 0 (yes) | 0 (yes) |
| 0 | credit_control | C | 250,011 | 0 | 2 + 2 (yes) | 2 (yes) |
| 0 | credit_control | H | 250,011 | 0 | 2 + 2 (yes) | 0 (yes) |
| 0 | credit_drift | A | 250,011 | 0 | 0 + 0 (yes) | 0 (yes) |
| 0 | credit_drift | C | 250,011 | 0 | 3 + 2 (yes) | 3 (yes) |
| 0 | credit_drift | H | 250,011 | 0 | 3 + 2 (yes) | 0 (yes) |
| 100 | cic_natural | A | 1,765,095 | 0 | 0 + 0 (yes) | 0 (yes) |
| 100 | cic_natural | C | 1,765,095 | 0 | 119 + 725 (yes) | 111 (yes) |
| 100 | cic_natural | H | 1,765,095 | 0 | 92 + 725 (yes) | 0 (yes) |
| 100 | cic_thinned | A | 1,314,077 | 0 | 0 + 0 (yes) | 0 (yes) |
| 100 | cic_thinned | C | 1,314,077 | 0 | 10 + 77 (yes) | 11 (yes) |
| 100 | cic_thinned | H | 1,314,077 | 0 | 10 + 77 (yes) | 0 (yes) |
| 100 | cic_thinned_drift | A | 1,314,077 | 0 | 0 + 0 (yes) | 0 (yes) |
| 100 | cic_thinned_drift | C | 1,314,077 | 0 | 11 + 77 (yes) | 12 (yes) |
| 100 | cic_thinned_drift | H | 1,314,077 | 0 | 8 + 77 (yes) | 0 (yes) |
| 100 | credit_control | A | 239,213 | 0 | 0 + 0 (yes) | 0 (yes) |
| 100 | credit_control | C | 239,213 | 0 | 2 + 2 (yes) | 2 (yes) |
| 100 | credit_control | H | 239,213 | 0 | 2 + 2 (yes) | 0 (yes) |
| 100 | credit_drift | A | 239,213 | 0 | 0 + 0 (yes) | 0 (yes) |
| 100 | credit_drift | C | 239,213 | 0 | 2 + 2 (yes) | 2 (yes) |
| 100 | credit_drift | H | 239,213 | 0 | 2 + 2 (yes) | 0 (yes) |
| 101 | cic_natural | A | 1,834,945 | 0 | 0 + 0 (yes) | 0 (yes) |
| 101 | cic_natural | C | 1,834,945 | 0 | 119 + 722 (yes) | 109 (yes) |
| 101 | cic_natural | H | 1,834,945 | 0 | 90 + 722 (yes) | 0 (yes) |
| 101 | cic_thinned | A | 1,384,304 | 0 | 0 + 0 (yes) | 0 (yes) |
| 101 | cic_thinned | C | 1,384,304 | 0 | 6 + 75 (yes) | 8 (yes) |
| 101 | cic_thinned | H | 1,384,304 | 0 | 7 + 75 (yes) | 0 (yes) |
| 101 | cic_thinned_drift | A | 1,384,304 | 0 | 0 + 0 (yes) | 0 (yes) |
| 101 | cic_thinned_drift | C | 1,384,304 | 0 | 6 + 75 (yes) | 8 (yes) |
| 101 | cic_thinned_drift | H | 1,384,304 | 0 | 7 + 75 (yes) | 0 (yes) |
| 101 | credit_control | A | 248,984 | 0 | 0 + 0 (yes) | 0 (yes) |
| 101 | credit_control | C | 248,984 | 0 | 2 + 2 (yes) | 2 (yes) |
| 101 | credit_control | H | 248,984 | 0 | 2 + 2 (yes) | 0 (yes) |
| 101 | credit_drift | A | 248,984 | 0 | 0 + 0 (yes) | 0 (yes) |
| 101 | credit_drift | C | 248,984 | 0 | 2 + 2 (yes) | 2 (yes) |
| 101 | credit_drift | H | 248,984 | 0 | 2 + 2 (yes) | 0 (yes) |
| 102 | cic_natural | A | 1,701,627 | 0 | 0 + 0 (yes) | 0 (yes) |
| 102 | cic_natural | C | 1,701,627 | 0 | 107 + 731 (yes) | 100 (yes) |
| 102 | cic_natural | H | 1,701,627 | 0 | 86 + 731 (yes) | 0 (yes) |
| 102 | cic_thinned | A | 1,250,340 | 0 | 0 + 0 (yes) | 0 (yes) |
| 102 | cic_thinned | C | 1,250,340 | 0 | 9 + 79 (yes) | 11 (yes) |
| 102 | cic_thinned | H | 1,250,340 | 0 | 7 + 79 (yes) | 0 (yes) |
| 102 | cic_thinned_drift | A | 1,250,340 | 0 | 0 + 0 (yes) | 0 (yes) |
| 102 | cic_thinned_drift | C | 1,250,340 | 0 | 10 + 79 (yes) | 12 (yes) |
| 102 | cic_thinned_drift | H | 1,250,340 | 0 | 7 + 79 (yes) | 0 (yes) |
| 102 | credit_control | A | 230,741 | 0 | 0 + 0 (yes) | 0 (yes) |
| 102 | credit_control | C | 230,741 | 0 | 2 + 2 (yes) | 2 (yes) |
| 102 | credit_control | H | 230,741 | 0 | 2 + 2 (yes) | 0 (yes) |
| 102 | credit_drift | A | 230,741 | 0 | 0 + 0 (yes) | 0 (yes) |
| 102 | credit_drift | C | 230,741 | 0 | 2 + 2 (yes) | 2 (yes) |
| 102 | credit_drift | H | 230,741 | 0 | 2 + 2 (yes) | 0 (yes) |
