# Viva demo: Kafka + Spark Structured Streaming with method C

About 1 minute of running time (measured: 60 s and 51 s on the project laptop, i7-1355U, Docker Desktop with a 4 GB limit). Allow 5 minutes with talking.

## Before the viva (once)

1. Start Docker Desktop and check that the Spark image exists: `docker images bd24-spark` should list `3.5.10`. If it doesn't, run `docker compose --profile jobs build spark` (a few minutes, needs internet).
2. Check that the Step 4 pilot replay is in the data folder: `C:\Users\honey\bd24-data\step4_pilot\streams\credit_drift_0_X.npy` and `step4_pilot\runs\credit_drift_C_0.pkl`.
3. Do one practice run (the command below). Close Chrome and other heavy programs, and plug in the charger.

## Run

Open PowerShell in the project folder and type:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1
```

Add `-KeepKafka` to leave Kafka running afterwards. Otherwise the script stops all containers at the end.

## What appears, and what to say

**`[0 s] 1/4 Docker` and `2/4 Kafka`** (about 10 s)
> "Docker runs a one-broker Kafka and the Spark image. The script waits until Kafka reports healthy."

**`3/4 Spark job` and `[demo] catching up on rows 0-109,999`** (a few seconds)
> "The data is the credit-card fraud stream with an injected concept drift at row 130,214. It is replay 0, a tuning seed; none of our reported results use it. To reach the drift quickly, the driver first processes the first 110,000 rows without Kafka. That is the 50,000-row warm-up plus 60 scored blocks, exactly as in Step 4."

**`[demo] ready ... Streaming rows 110,000-159,999 through Kafka at 2,500 rows/s`**
> "Now a producer sends 50,000 real rows to Kafka at 2,500 rows per second, about half of what the job can handle. Spark Structured Streaming reads them in micro-batches of up to 1,000 rows."

**`[stream] batch ... | rows ... | rows/s | latency ...` lines**
> "Each line is one micro-batch. Each block of 1,000 rows is predicted first, then scored, and only then used to update the detectors, the recall weights and the members. That is prequential evaluation. Throughput settles at the producer's rate of about 2,500 rows/s. Latency runs from the moment the newest row of a block entered Kafka to the moment its predictions exist. It is above a second at the start while Spark settles, then about 200-600 ms."
- A dash under latency means that micro-batch completed no full 1,000-row block, which happens when Spark delivers fewer than 1,000 rows.

**`ALARM (drift) at row 115,847` and `ALARM (drift) at row 136,712`**
> "These are drift alarms. Method C watches each class's error rate with ADWIN; the pipeline also supports Page-Hinkley. The second alarm comes about 6,500 rows after the injected drift."

**`ALARM (ratio) ...`**
> "This is the class-ratio detector. It changes how much the minority is oversampled, but it never replaces members."

**`REPLACEMENT at row 121,000` and `154,000`**
> "After a drift alarm, the replacement policy retires the weakest members, ranked by recent per-class recall, and trains new ones on the rows since the estimated change point."

**`[demo] summary`**
> "50,000 rows streamed, with median latency of a few hundred milliseconds. The check at the bottom matters most: the predictions on all 50,000 rows, the alarms and the replacements are identical to the Step 4 run without Spark. Spark changes how the data arrives, not what the method computes. We showed the same for 115 of 115 full runs in Step 5."

**`4/4 stopping containers` and `finished in ... s, exit code 0`**
> "Everything shuts down cleanly. In Step 5 we also showed that the job resumes with identical predictions after a hard kill. The state is saved after every micro-batch, and replayed batches are skipped by their batch ID."

## Questions to expect

- **"Does Spark make it faster?"** No. The ensemble learns on the driver, and more cores did not help (Step 5). Follow-up F3 moved scoring to the executors. Predictions were identical, but it was slower, at 0.39-0.77 of driver throughput. Scoring is about 4 ms of a roughly 200 ms micro-batch. See `docs/LIMITATIONS.md` item 1.
- **"Why 2,500 rows/s?"** About 50% of the measured capacity. At 80%, credit card and CIC thinned fell behind in Step 5 (`docs/RESULTS_STEP5.md`).

## If something goes wrong

- **`Docker did not start within 3 minutes`:** start Docker Desktop by hand, wait for "Engine running", and run the script again.
- **`Kafka is not healthy`:** run `docker compose down`, then run the script again.
- **A run interrupted with Ctrl+C:** run `docker compose --profile jobs down`. The demo leaves nothing behind: its topic is recreated each run, and its work folder is deleted.
