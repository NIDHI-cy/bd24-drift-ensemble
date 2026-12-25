# Step 4 results: real data (replay seeds 100-114)

## The run

- One full run at commit `87d94ee` (tag `step-4-full-plan`), with the code and plan of `docs/STEP4_ANALYSIS_PLAN.md` fixed before it started.
- 885 runs: 15 replays × 59 variant-stream pairs. 0 failed. It took 8 h 20 min on 2 workers.
- Full tables: [`results/step4_full.md`](../results/step4_full.md). One row per run: `results/step4_full_runs.csv`. Plots: `results/step4_full_*.png`.
- Settings were the frozen Step 3 settings; nothing was tuned on real data. KK50 was dropped for runtime before the run.

**How to read the numbers:**
- Values are median [min, max] over the 15 replays.
- Paired differences are taken within each replay and given with counts of replays above and below zero.
- No p-values. The replays share most of their rows, so they are not independent samples.
- The credit-card streams hold 269-301 scored frauds, about 145 on each side of the drift, which cannot reveal small effects.

## Main findings

**1. Oversampling is what matters.** A minus N (oversampling against none) is positive in 15 of 15 replays on every stream:

| | Prequential G-mean | Post-drift G-mean |
|---|---|---|
| Credit card | +0.061 [+0.045, +0.075] | |
| CIC thinned | +0.106 [+0.083, +0.121] | +0.311 |
| CIC natural (24% attacks) | +0.001 | +0.305 |

On CIC natural the prequential G-mean barely changes, because attacks are not rare there. The post-drift G-mean still gains +0.305, because new attack types are learned faster.

**2. Our methods beat the batch KD-tree baselines everywhere.**
- **Against the retrained SMOTE + forest:** C minus KF50 is +0.020 (credit card), +0.026 (CIC natural) and +0.196 (CIC thinned) in prequential G-mean. In post-drift G-mean it is +0.30 (natural) and +0.44 (thinned), positive in 15 of 15 replays every time.
- **The frozen forest (KF)** predicts almost every CIC flow as benign (G-mean 0.000, at most 0.008). It is trained once on a warm-up holding only FTP-Patator attacks.
- **The frozen KD-tree classifier (KK)** flags 11-12% of benign CIC flows, and its recall varies wildly by attack type.
- **The pattern:** the gap is small on credit card, where one concept holds throughout, and large where new attack types arrive. That is the limitation of the base paper's batch design that we set out to address.

**3. Reacting to drift does not help on this real data, unlike on synthetic data.** Step 3 found C better than A at 0.2% minority. Here:
- **Credit card:** C minus A is -0.001 [-0.017, +0.007], with C higher in 5 of 15 replays. Practically equal.
- **CIC thinned:** +0.001 [-0.023, +0.007], C higher in 9 of 15. Post-drift G-mean is +0.002, C higher in 8 of 15. Practically equal.
- **CIC natural:** C is **worse** than A in all 15 replays. Prequential G-mean is -0.002 [-0.004, -0.001]; post-drift G-mean is -0.062 [-0.119, -0.003].
  - With 24% attacks, the detectors raise about 840 alarms per replay, and C replaces members about 105 times.
  - Replacing members throws away learned attack types. For example, median recall on DoS Slowhttptest is 0.59 for C against 0.79 for A.
  - C minus H (same detectors, no replacement) is -0.055 in post-drift G-mean (C lower in 13 of 15).
  - E (a fixed schedule with about 24 replacements) does better than C: C minus E is -0.074, C lower in 15 of 15. E uses the 1% schedule here, as flagged in the plan.

**4. Recall-weighted voting adds nothing, as in Step 3.**
- C minus B (recall voting against equal votes) is within ±0.003 on every stream except CIC natural post-drift G-mean, where it is -0.006 (C lower in 11 of 15).
- In 5 of 15 replays on each credit-card stream, C and B make identical predictions.

**5. Injected drift beside its uninjected control.** "Lost to drift" is the control's G-mean minus the injected stream's, over the 100 positives after the drift row.
- **Credit card:** the drift is mild (cosine 0.988 [0.967, 0.992]), under the rule fixed before results.
  - Methods lose 0.000-0.005 G-mean, and 10-13 of 15 replays show no drop.
  - The baselines lose up to 0.022 (KK).
  - Nothing can be compared at about 145 frauds per side.
- **CIC thinned:** the drift is stronger (cosine 0.811 [0.806, 0.854]).
  - Methods lose 0.016-0.028; N loses 0.060.
  - All variants recover in all 15 replays.
  - C loses slightly more than A (+0.006, 11 of 15).
- **Recovery times** range from about 50 to 1,178 positives within one variant. They are set by which attack type follows the drift, not by the method. In replay 104, A, A10, B, C, D, E and H all recover at the same flow, inside the Portscan block.

**6. Duplicates do not inflate the scores.** Scores on first-appearance rows only are within about 0.01 of the full scores. For example, C on CIC thinned scores 0.965 on first-appearance rows against 0.964 overall.

**7. Attack types that stay hard for every method:**
- Infiltration (median recall 0.29-0.38 natural, 0.56-0.65 thinned);
- DoS Slowhttptest on the natural run (0.48-0.79);
- Web SQL injection (0.69-0.77 with oversampling, 13 flows in all).

## Runtime

Median per replay, on one machine (12 logical cores, one thread per run, 2 runs at once):

| | C | A | KF (frozen forest) | KF50 (retrained) | KK (frozen KD-tree) |
|---|---|---|---|---|---|
| CIC natural (1.48 M scored rows) | 72 s, 20,500 rows/s | 41 s | 22 s | 1,402 s [348, 2,922] | 51 s |
| CIC thinned | 40 s, 26,000 rows/s | 29 s | 20 s | 495 s | 44 s |
| Credit card | 8.3 s | 5.2 s | 8.3 s | 32 s | 9.6 s |

- **The cost of drift handling:** C costs about 1.4-1.8× A on CIC (alarms and member retraining).
- **Batch latency:** C's 95th-percentile time per batch is 78 ms on CIC natural and 41 ms on CIC thinned.
- **The retrained forest is the most expensive**, at about 12-20× C on CIC (4× on credit card), because it refits on about 360,000 rows every 50 batches.
- **Caveat:** timings depended on machine load. Other programs left about 5 GB free, and the system ran low on memory during the run.
  - KF50 on CIC natural varies 8× across replays.
  - Every variant ran 2-3× faster than in the pilot.
  - Treat the times as orders of magnitude and as ratios within one stream, not as precise throughput.

## What this means for the report

- **The claim that holds:** an online ensemble with simple random oversampling clearly beats the batch KD-tree approach on streams whose classes change, at a small fraction of the retraining cost.
- **What did not carry over from synthetic data:** the gain from drift-triggered replacement. On real data it is neutral (credit card, CIC thinned) or harmful (CIC natural, where attacks are frequent and the detectors fire constantly).
- **Recall-weighted voting** adds nothing on either kind of data.
