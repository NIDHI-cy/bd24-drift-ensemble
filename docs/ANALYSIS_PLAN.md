# Step 3 analysis plan

Written before any run on seeds 100 and up. After approval, nothing below changes: not the code, settings, streams, variants or metrics. If a bug is found later, it is fixed, everything is rerun on the same seeds, and the report says so and shows both results.

## Question

Does the full method C (ADWIN alarm, drop old rows, replace the worst 3 of 10 members, recall voting) keep a higher G-mean after a drift than simpler variants?

Expected from the pilot on seeds 0-7: C and H both beat A at 0.2% minority; C is no better than H; nothing in A's family differs at 1%. A result against these expectations is reported in the same way.

## Primary metric

**G-mean after the drift:** the mean raw G-mean over the 200 minority records' worth of rows after the true drift start (100,000 rows at 0.2%, 20,000 at 1%; fewer only where the stream ends earlier). It is measured on 4,000 fresh balanced records of the current concept before each batch. The true start comes from the drift log.

On the no-drift stream the same rows after the midpoint are used.

## Seeds and streams

- Seeds 100-114 (15), used once. Every variant sees the same streams for a seed.
- Minority ratios 1% (60,000 rows) and 0.2% (300,000 rows).
- 10 streams per ratio: abrupt and gradual drift, each at mild, medium and severe (minority-only) and both-class severity; an imbalance shift (1% to 0.2%, or the reverse); and no drift (300,000 rows at both ratios).
- One drift, at the midpoint. Batches of 1,000 rows, the first 5 for warm-up.

## Variants

A, A10, B, C, D, E, F, G, H and S, as defined in `docs/ARCHITECTURE.md`, with the settings in the committed code. The varied-member variant V4 failed its adoption rule and is left out. E uses `configs/fixed_interval.json`, made from C on seeds 0-7. F is a true-change-point reference, not an upper bound and not a competitor.

## Comparisons

**Main: C-A, C-H, C-S, C-A10 and H-A.** For each, the paired difference per seed in the primary metric, with its mean, a 95% t interval and the number of seeds won:
1. averaged over the 8 drift streams, separately for 1% and 0.2%. These 10 numbers are the headline result;
2. for every stream, including the imbalance shift and no drift.

Reading them:
- "Better" or "worse" needs an interval that excludes 0.
- "Practically equal" needs an interval entirely within -0.005 to +0.005. A difference can be both real and practically equal.
- Anything else is "inconclusive".
- Intervals are not corrected for multiple comparisons, so single streams are descriptive. Conclusions rest on the 10 headline numbers.

**Secondary:** C-B (voting), C-D (detector), C-E (timing), C-F (detector errors) and G-C. G is adopted only if its interval lies above 0 on the imbalance shift at both ratios and its mean is no more than 0.001 below C's on the no-drift streams.

## Also reported

Mean and standard deviation per variant and stream of: pre-drift, lowest and whole-stream G-mean; prequential G-mean and minority recall; G-mean lost and recovery time, both against A's pre-drift level on the same seed; detection delay in rows and minority records; missed drifts; false alarms; replacements; run time. An alarm counts as a detection from the drift start until the 100th minority record after the transition ends; every other error alarm is false. For E this only describes its schedule. Seeds that did not recover are counted, not averaged in.

Run times are compared only roughly, because runs share the machine.

## Output

`python -m bd24.eval.final run --confirm` writes `results/final_runs.csv`, `results/final_pairs.csv`, the G-mean plots with true drifts and alarms, and one `events.json` per run in `BD24_DATA/final/events`.

## Known limits

- Synthetic data only, with linear classes and one drift per stream.
- Labels are assumed to arrive immediately.
- Near-identical members limit what voting and replacement can do. One varied mix was tried and rejected.
