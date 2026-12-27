# Step 5 restart test: hard kills of the Spark container

C on cic_natural, replay seed 0 (1,843 micro-batches, 843 alarms: 119 drift and 724 class-ratio alarms; 108 replacements). Each run was killed once with `docker kill` (SIGKILL, no clean-up) at the point shown, then started again with the same Spark checkpoint and saved model state. Pass: predictions identical to the uninterrupted run on every row, alarms and replacements at the same rows, and the batch delivered again skipped exactly when its state had already been saved (after_save).

Kill points: **mid** = inside a micro-batch, after its block was learned in memory and before anything was written; **replacement** = right after the micro-batch with the 20th replacement was processed, before anything was written; **save** = halfway through writing the state file (the temporary file is left half-written); **after_save** = after the state was saved and before Spark committed the batch, so Spark delivers it again.

| Kill point | Killed in micro-batch | Restarts | Batches skipped on restart | Rows | Rows differing | Alarms: drift + ratio (same rows) | Replacements (same rows) | Result |
|---|---|---|---|---|---|---|---|---|
| mid | 600 | 1 | 0 | 1,842,246 | 0 | 119 + 724 (yes) | 108 (yes) | passed |
| replacement | 1,219 | 1 | 0 | 1,842,246 | 0 | 119 + 724 (yes) | 108 (yes) | passed |
| save | 1,000 | 1 | 0 | 1,842,246 | 0 | 119 + 724 (yes) | 108 (yes) | passed |
| after_save | 1,200 | 1 | 1 | 1,842,246 | 0 | 119 + 724 (yes) | 108 (yes) | passed |
