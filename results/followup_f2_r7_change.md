# Follow-up F2: change made by the audit fix R7

C at k > 0, rerun after the fix (new members' recall weights and ranking are no longer updated with votes cast by the members they replaced, on batches predicted before the replacement), against the runs made before it. Seeds 100-114; median [min, max] over 15 replays; after − before (replays higher / lower).

| Stream | C at | k | Rows with a different prediction | G-mean | Recall | Precision | Replacements before → after (median) |
|---|---|---|---|---|---|---|---|
| cic_thinned | 1:1 | 10,000 | 859 [554, 1698] | 0.0022 [-0.0417, 0.0047] (11 / 4) | 0.0040 [-0.0715, 0.0080] (11 / 4) | -0.0081 [-0.0316, -0.0016] (0 / 15) | 21 → 21 |
| cic_thinned | 1:1 | 50,000 | 1288 [221, 2560] | 0.0018 [-0.2135, 0.1081] (11 / 4) | 0.0009 [-0.1581, 0.1189] (10 / 2) | -0.0030 [-0.0957, 0.0279] (6 / 9) | 17 → 16 |
| credit_control | 1:1 | 10,000 | 2 [0, 532] | 0.0000 [-0.0006, 0.0018] (5 / 4) | 0.0000 [0.0000, 0.0035] (2 / 0) | 0.0000 [-0.0018, 0.0001] (4 / 5) | 1 → 1 |
| credit_control | 1:1 | 50,000 | 21 [0, 2843] | 0.0000 [-0.0057, 0.0001] (4 / 7) | 0.0000 [-0.0068, 0.0000] (0 / 2) | 0.0000 [-0.0074, 0.0004] (4 / 7) | 2 → 2 |
| credit_control | 1:20 | 10,000 | 0 [0, 4] | 0.0000 [0.0000, 0.0000] (2 / 0) | 0.0000 [0.0000, 0.0000] (0 / 0) | 0.0000 [0.0000, 0.0004] (2 / 0) | 1 → 1 |
| credit_control | 1:20 | 50,000 | 0 [0, 3] | 0.0000 [0.0000, 0.0000] (1 / 0) | 0.0000 [0.0000, 0.0000] (0 / 0) | 0.0000 [0.0000, 0.0003] (1 / 0) | 1 → 1 |
