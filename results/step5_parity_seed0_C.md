# Step 5 parity: Spark against Step 4, variant C, replay seed 0

Kafka 3.9.2 -> Spark 3.5.10 Structured Streaming (`local[1]`, `maxOffsetsPerTrigger` 1,000) -> `foreachBatch` -> the unchanged `bd24.core` pipeline on the driver, in Docker (Linux, Python 3.10.12). Reference: the saved Step 4 predictions of the same replay (Windows, Python 3.10.0, the local runner). Same package versions.

| Stream | Rows | Micro-batches | 1,000-row blocks | Rows differing | Identical | Alarms | Replacements | Wall s |
|---|---|---|---|---|---|---|---|---|
| cic_natural | 1,842,246 | 1,843 | 1,843 | 0 | yes | 843 (same) | 108 (same) | 484 |
| cic_thinned | 1,391,036 | 1,392 | 1,392 | 0 | yes | 83 (same) | 12 (same) | 372 |
| cic_thinned_drift | 1,391,036 | 1,392 | 1,392 | 0 | yes | 83 (same) | 12 (same) | 357 |
| credit_control | 250,011 | 251 | 251 | 0 | yes | 4 (same) | 2 (same) | 77 |
| credit_drift | 250,011 | 251 | 251 | 0 | yes | 5 (same) | 3 (same) | 75 |

Every micro-batch held exactly one block. Wall time includes Spark start-up and saving the model state after every micro-batch; it is not a throughput measurement (step e).
