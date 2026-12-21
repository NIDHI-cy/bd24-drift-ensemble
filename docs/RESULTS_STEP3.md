# Step 3 results: final run

Synthetic streams, seeds 100-114, run once under `ANALYSIS_PLAN.md`. Code: commit `08e6370`, tag `step-3-final-plan`. 11 variants x 15 seeds x 20 streams = 3,300 runs, all complete, no reruns and no changes after seeing results.

Primary metric: G-mean on fresh records after the drift, averaged over the 8 drift streams within each seed. Intervals are unadjusted 95%; p-values are Holm-adjusted. All tables, including every stream: [`results/final_tables.md`](../results/final_tables.md).

## Main result

**The full method C does not beat its simpler versions.** Reacting to drift helps when the minority class is very rare (0.2%), but the gain comes from clearing old records, not from replacing members or from recall-weighted voting. At 1% it makes no practical difference.

| Comparison | 1% minority | 0.2% minority |
|---|---|---|
| **Headline** | | |
| C-A: full method against no detector | +0.0001, practically equal | **+0.0120 [+0.0091, +0.0150], better** (p = 5e-06) |
| H-A: clearing old rows only, against no detector | 0, practically equal | **+0.0139 [+0.0109, +0.0169], better** (p = 8e-07) |
| C-H: value of replacing members | +0.0001, practically equal | -0.0019 [-0.0025, -0.0012], consistent but negligible; C lower on 15 of 15 seeds |
| C-S: ensemble against one model | -0.0018 [-0.0029, -0.0007], consistent but negligible; S higher | +0.0028 [+0.0014, +0.0043], consistent but negligible; C higher |
| C-A10: against simply keeping 10 old rows | +0.0001, practically equal | **+0.0089 [+0.0060, +0.0118], better** (p = 1e-04) |
| **Secondary** | | |
| C-B: recall against equal votes | -0.0001, consistent but negligible | -0.0013 [-0.0016, -0.0010], consistent but negligible; C lower on 15 of 15 |
| C-E: drift-triggered against fixed schedule | 0.0000, practically equal | **+0.0098 [+0.0067, +0.0129], better** (p = 5e-05) |
| C-D: ADWIN against Page-Hinkley | 0.0000, practically equal | +0.0010 [+0.0002, +0.0017], practically equal |

## What the averages hide (0.2%, per stream, descriptive)

- C-A ranges from -0.0015 (gradual mild) to **+0.0461 (abrupt severe)**. The gain comes from abrupt medium, abrupt severe, gradual severe and abrupt both-class drift. On the other four streams it is about zero.
- C-A10 is largest under mild drift (+0.017 to +0.018), where 10 old rows are simply too few, and within 0.004 of zero under severe drift.
- C-S changes sign: C is ahead under mild, medium and both-class drift, but **behind the single model under severe drift** (-0.0028 abrupt, -0.0046 gradual).

## Why

- **Replacement adds nothing.** Members are near-copies: they agree on 99.6% to 99.7% of records at 0.2%. Replacing 3 of 10 hardly changes the vote, and the new members start from few records.
- **Recall voting adds nothing** for the same reason: near-identical members have near-identical recalls. It is slightly harmful in gradual drift (-0.003).
- **Why only at 0.2%.** Old minority records are reused only when a batch of 1,000 has none of its own: about 13.5% of batches at 0.2%, almost none at 1%. So at 1% there is nothing to clear, and H and A are identical on every drift stream.

The first two are the likely explanation, not separately tested. The one fixed mix of varied members tried earlier performed worse, but its members were already weaker before the drift.

## Other findings

- **Resampling matters most by far.** Without it (N), G-mean after the drift is 0.49 lower at 1% and 0.59 lower at 0.2%, and N never recovers.
- **Detection.** C detected 101 of 120 drifts at 0.2% and 88 of 120 at 1%. Most misses are mild drifts (12 of 30 and 5 of 30 found).
- **Without drift.** C raises 0.33 (1%) and 0.80 (0.2%) false alarms per 300,000 rows. They cost at most 0.0014 in whole-stream G-mean against A, imbalance shift included.
- **Recovery.** At 0.2% under abrupt severe drift, the median is 65 minority records for C, 63 for H, 88 for S and 120 for A. "Recovered" means that G-mean, having fallen below 95% of A's pre-drift level on the same seed, is back above it for a set number of records. Runs that did not recover are left out of the medians: C 3, H 3, S 2 and A 4 of 120 at 0.2%, none at 1%.
- **C-F.** C averages 0.0023 above the true-change-point reference at 0.2%. F acts at a fixed point early in the drift, which is too early in gradual severe drift (C +0.026) but better in abrupt severe drift (C -0.012).
- **Variant G is not adopted.** It is ahead of C at 0.2% (+0.0056 after drift, +0.0044 on the imbalance shift), but the rule needed a clear gain on the shift at both ratios, and at 1% it is +0.0005 [-0.0017, +0.0026]. It is also 0.0014 lower than C after drift at 1%.

## Limits

- Synthetic data with linear classes, one base learner (SGD), one drift per stream, immediate labels.
- Largest benefits are in the hardest setting; a mean over 8 chosen streams depends on that choice.
- Run times in the CSV were measured with 10 runs in parallel, so they are not throughput results.

## Files

`results/final_runs.csv` (every run), `final_summary.csv`, `final_averages.csv`, `final_streams.csv`, `final_tables.md`, `final_provenance.json`, `final_gmean_0.01.png`, `final_gmean_0.002.png`.
