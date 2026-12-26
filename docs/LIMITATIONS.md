# Limitations and future work

## Limitations

1. **Spark does not parallelise the learning.** The ensemble runs on the Spark driver, so `local[2]` and `local[4]` gave no speed-up over `local[1]`; Spark provides ingestion, micro-batching and fault tolerance, not distributed training. *Evidence:* `docs/RESULTS_STEP5.md` ("Speed"), `results/step5_measurements.md` (scaling table).
2. **Spark's fixed cost per micro-batch is the bottleneck, not the model.** A query that only reads and decodes reaches 5,000-6,500 rows/s, only 1.1-1.6 times the full method, and the whole pipeline takes 32-66 ms of a 180-290 ms micro-batch. *Evidence:* `results/step5_measurements.md` (read-only and stage tables).
3. **Everything ran on one laptop.** The producer, Kafka and Spark shared an i7-1355U under a 4 GB Docker limit, so a cluster would give different absolute numbers. *Evidence:* `results/step5_environment.json`, `docs/RESULTS_STEP5.md` ("Setup").
4. **Six Step 5 runs are flagged for memory pressure.** They overlap the three times the measurement stage was stopped for low memory, and were kept and marked † in the tables rather than dropped. *Evidence:* `results/step5_measurements.md` ("Flagged runs"), `docs/RESULTS_STEP5.md`.
5. **Precision on credit card is low because of 1:1 oversampling.** C's precision is 0.086, about 11 false alerts per fraud caught (10.7), against 0.739 for the batch KD-tree baseline KF50. *Evidence:* `docs/RESULTS_STEP4.md` (precision table), `results/step4_full.md`.
6. **The batch KD-tree baseline is a Python reimplementation, not the authors' Spark code.** KK's CIC results are artifacts of tied split values and its one-leaf search, not nearest-neighbour classification. *Evidence:* `docs/STEP4_ANALYSIS_PLAN.md` ("Implementation"), `docs/RESULTS_STEP4.md` ("KD-tree classifier check"), `results/step4_kk_check.md`.
7. **Drift-triggered replacement and recall-weighted voting did not help, on synthetic or real data.** On synthetic data only reacting to drift by clearing old rows helped, because the members are near-copies. On CIC natural the detectors fired about 840 times per replay and C was worse than A. *Evidence:* `docs/RESULTS_STEP3.md`, `docs/RESULTS_STEP4.md`.
8. **The credit-card injected drift was too mild to show anything.** Its cosine similarity before and after was 0.988 (about 0.99), so it says nothing about recovery after drift. *Evidence:* `docs/RESULTS_STEP4.md`.
9. **Labels are assumed to arrive immediately, with their rows.** In real fraud detection labels often arrive days or weeks later, which would delay detection, recall weights and recovery. *Evidence:* `docs/ARCHITECTURE.md` ("Assumption"), `docs/ANALYSIS_PLAN.md`, `docs/STEP5_PLAN.md`.

## Future work

1. **Lower oversampling ratios or tuned decision thresholds**, such as 1:5 or 1:10 instead of 1:1, to raise precision on credit card; listed in Step 4 and untested. *Evidence:* `docs/RESULTS_STEP4.md`.
2. **Distributing the ensemble across Spark executors**, for example scoring with `mapInPandas`, which was planned as optional and not built, so that more cores can help. *Evidence:* `docs/RESULTS_STEP5.md`, `docs/STEP5_PLAN.md`.
3. **Drift detectors that cope with bursty, high-rate attack traffic.** The current detectors were tuned for rare minorities (0.2-1%) and read every attack burst in CIC natural (24% attacks) as drift. *Evidence:* `docs/RESULTS_STEP4.md`.
4. **Delayed labels**: evaluating the method when labels arrive after a delay, as in real fraud detection, instead of with their rows. *Evidence:* `docs/ARCHITECTURE.md`.
