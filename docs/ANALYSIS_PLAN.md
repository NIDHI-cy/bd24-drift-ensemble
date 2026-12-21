# Step 3 analysis plan

Written before any run on seeds 100 and up. Approved with additions on 2026-12-21, all included here. The plan and code are committed and tagged `step-3-final-plan` before the run, and the commit hash is stored with the results. Seeds 100-114 are run once. No setting changes after seeing results. If a bug forces a rerun, it is fixed, all variants are rerun on the same seeds, and what changed and why is recorded.

## Question

Does the full method C (ADWIN alarm, drop old rows, replace the worst 3 of 10 members, recall voting) keep a higher G-mean after a drift than simpler variants?

Expected from the pilot on seeds 0-7: C and H both beat A at 0.2% minority; C is no better than H; nothing in A's family differs at 1%. A result against these expectations is reported in the same way.

## Primary metric

**G-mean after the drift:** the mean raw G-mean over the 200 minority records' worth of rows after the true drift start (100,000 rows at 0.2%, 20,000 at 1%; fewer only where the stream ends earlier). It is measured on 4,000 fresh balanced records of the current concept before each batch. The true start comes from the drift log.

## Seeds and streams

- Seeds 100-114 (15), used once. Every variant sees the same streams for a seed.
- Minority ratios 1% (60,000 rows) and 0.2% (300,000 rows).
- 10 streams per ratio: abrupt and gradual drift, each at mild, medium and severe (minority-only) and both-class severity; an imbalance shift (1% to 0.2%, or the reverse); and no drift (300,000 rows at both ratios).
- One drift, at the midpoint. Batches of 1,000 rows, the first 5 for warm-up.

## Variants

N, A, A10, B, C, D, E, F, G, H and S, as defined in `docs/ARCHITECTURE.md`, with the settings in the committed code. The varied-member variant V4 failed its adoption rule and is left out. N is A without resampling. E uses `configs/fixed_interval.json`, made from C on seeds 0-7. F is a true-change-point reference, not an upper bound and not a competitor.

## Comparisons

| Family | Pairs | Status |
|---|---|---|
| **Headline** | C-A, C-H, C-S, C-A10, H-A | Tested, 10 comparisons (5 pairs, 2 ratios) |
| **Secondary** | C-B (recall voting), C-E (drift-triggered or fixed schedule), C-D (ADWIN or Page-Hinkley) | Tested, 6 comparisons |
| Descriptive | A-N (value of resampling), C-F (detector errors), G-C | Intervals only, no test and no label |

**Test.** The primary metric is first averaged over the 8 drift streams within each seed. A paired t interval and p-value are then computed from the 15 seed values, separately for 1% and 0.2%. Holm's correction is applied across the 10 headline comparisons, and separately across the 6 secondary ones. Reported: the unadjusted 95% interval, the Holm-adjusted p-value and the number of seeds won.

**Labels.**
- "Practically equal": the 95% interval lies entirely within +/-0.005. If the adjusted p is also below 0.05: "consistent but negligible difference".
- "Better" or "worse": adjusted p below 0.05, and the interval does not lie entirely within +/-0.005.
- "Inconclusive": anything else.

**Per stream.** The table of all single streams is always shown beside the averages, because averaging mild and severe drift can hide opposite effects. It is descriptive: unadjusted intervals, no labels.

**Streams without drift** (no drift and imbalance shift): whole-stream G-mean, false alarms and replacement counts. They are not part of the averages.

**Variant G** is adopted only if, in whole-stream G-mean, the 95% interval of G-C lies entirely above 0 on the imbalance shift at both ratios, and the mean of G-C on the no-drift stream is at least -0.001 at both ratios.

## Also reported

Mean and standard deviation per variant and stream of: pre-drift, lowest and whole-stream G-mean; prequential G-mean and minority recall; G-mean lost and recovery time, both against A's pre-drift level on the same seed; detection delay in rows and minority records; missed drifts; false alarms; replacements; run time. An alarm counts as a detection from the drift start until the 100th minority record after the transition ends; every other error alarm is false. For E this only describes its schedule. Seeds that did not recover are counted, not averaged in.

Run times are compared only roughly, because runs share the machine.

## Output

`python -m bd24.eval.final run --confirm` writes `results/final_{runs,summary,averages,streams}.csv`, `results/final_tables.md`, `results/final_provenance.json`, the G-mean plots with true drifts and alarms, and one `events.json` per run in `BD24_DATA/final/events`.

## Known limits

- Synthetic data only, with linear classes and one drift per stream.
- Labels are assumed to arrive immediately.
- Near-identical members limit what voting and replacement can do. One fixed mix of varied members performed worse. Its members were weaker even before the drift, so this does not show that diversity does not help.
