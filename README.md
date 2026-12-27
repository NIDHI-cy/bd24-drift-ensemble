# BD-24: Drift-Triggered, Imbalance-Weighted Online Ensemble on Spark

An online ensemble for imbalanced data streams. Members are replaced when a drift detector (ADWIN or Page-Hinkley) fires, and votes are weighted by per-class recall. It is evaluated prequentially on credit-card fraud and CIC-IDS2017 intrusion data, and run in Kafka + Spark Structured Streaming. College big-data project (stream processing).

- **Results:** `docs/RESULTS_STEP3.md` (synthetic streams), `docs/RESULTS_STEP4.md` (real data), `docs/RESULTS_STEP5.md` (Kafka + Spark), `docs/RESULTS_FOLLOWUP.md` (follow-ups F1-F3), `docs/LIMITATIONS.md`.
- **Design:** `docs/ARCHITECTURE.md`. Plans were written before each run: `docs/*PLAN*.md`.
- **Audit and reproducibility:** `docs/APPENDIX_REPRODUCIBILITY.md` (summary, for the report), `docs/AUDIT.md` (full audit and fix log).
- **Viva demo:** `docs/DEMO.md`.

## 1. Install (Windows 11 or Linux, Python 3.10)

```powershell
git clone <this repository> bd24
cd bd24
python -m venv .venv
.venv\Scripts\activate                  # Linux: source .venv/bin/activate
python -m pip install --upgrade pip     # step 1, required: the pip a new venv ships with cannot install this project in editable mode
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

`requirements.txt` pins every package of the environment used for the reported local runs: numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, river 0.22.0, pandas 2.3.3, pyarrow 23.0.1, matplotlib 3.10.8 and pytest 9.1.1, and their dependencies. Bit-for-bit parity needs these versions. `pyproject.toml` alone does not pin them. The Spark image (`docker/spark/requirements.txt`) pins the same core versions.

Large files live outside the repository in `BD24_DATA` (default `~/bd24-data`). Set it to another folder if you like: `$env:BD24_DATA = "D:\bd24-data"`.

## 2. Get the data

The datasets are not in the repository. `docs/DATA.md` gives the sources, checksums and download commands:

- credit-card fraud: OpenML 1597, about 150 MB;
- CIC-IDS2017: corrected CNS2022 version, about 340 MB.

Put them in `BD24_DATA/raw` as shown there and compare the SHA-256 checksums. The first CIC-IDS2017 load builds a cache in about 2.5 minutes.

## 3. Run the tests

```powershell
$env:OMP_NUM_THREADS = "1"
python -m pytest -q
```

The tests use small synthetic data and need neither the datasets nor Docker. Expect 230 passed, 1 skipped. The skipped test needs PySpark and runs inside the Spark image (step 7).

## 4. Step 3: synthetic streams

```powershell
python -m bd24.eval.final rehearse          # tuning seeds 0-7
python -m bd24.eval.final report            # tables from the saved final runs
```

The final run (`python -m bd24.eval.final run --confirm`, seeds 100-114) was made once, at tag `step-3-final-plan`. It is not needed to check the tables: `report` rebuilds them from the saved runs in `BD24_DATA/final`.

## 5. Step 4: real data

```powershell
python -m bd24.eval.realdata pilot          # seed 0
python -m bd24.eval.realdata full --confirm # seeds 100-114, several hours, resumable
python -m bd24.eval.realdata report full    # results/step4_full.*
```

## 6. Follow-ups F1-F2 (local)

```powershell
python -m bd24.eval.followup f1-build; python -m bd24.eval.followup f1-tune; python -m bd24.eval.followup f1-final
python -m bd24.eval.followup f1-report; python -m bd24.eval.followup f1-figure
python -m bd24.eval.followup f2-check; python -m bd24.eval.followup f2-run       # f2-run: about 5 hours
python -m bd24.eval.followup f2-report; python -m bd24.eval.followup f2-bursts
python -m bd24.eval.followup f2-r7-change   # C at k > 0 after the audit fix R7, against the runs before it
```

## 7. Kafka + Spark pipeline (Step 5 and follow-up F3)

This needs Docker Desktop, with at least 4 GB of memory for Docker.

```powershell
docker compose up -d kafka
docker compose --profile jobs build spark
python -m bd24.eval.step5 parity            # row-for-row parity with Step 4
python -m bd24.eval.step5 measure           # throughput and latency
python -m bd24.eval.step5 report
python -m bd24.eval.followup_f3 parity      # F3: scoring on the executors
python -m bd24.eval.followup_f3 measure
python -m bd24.eval.followup_f3 report
docker compose --profile jobs down
```

To run one job by hand, fill the topic, then submit the job:

```powershell
docker compose run --rm spark python3 -m bd24.runners.producer credit_control 0
docker compose run --rm spark /opt/spark/bin/spark-submit --master "local[1]" --driver-memory 2g /app/bd24/runners/spark.py credit_control C 0 --fresh
```

To run the PySpark test inside the image:

```powershell
docker compose run --rm --no-deps spark sh -c 'export PYTHONPATH=/app:/opt/spark/python:$(ls /opt/spark/python/lib/py4j-*.zip); python3 -m pytest -q -p no:cacheprovider tests/test_f3_spark.py'
```

## 8. Regenerate every results table from the saved runs

The saved runs must be in `BD24_DATA`.

```powershell
python -c "from bd24.eval.final import report, FINAL_SEEDS, REHEARSAL_SEEDS; from bd24.eval.experiment import DATA; report(DATA/'final', FINAL_SEEDS, 'final'); report(DATA/'rehearsal', REHEARSAL_SEEDS, 'rehearsal')"
python -m bd24.eval.pilot report
python -m bd24.eval.realdata report pilot; python -m bd24.eval.realdata report full
python -m bd24.eval.step5 report
python -m bd24.eval.followup f1-report; python -m bd24.eval.followup f1-figure; python -m bd24.eval.followup f2-report; python -m bd24.eval.followup f2-bursts; python -m bd24.eval.followup f2-r7-change
python -m bd24.eval.followup_f3 report
git status results                # see docs/AUDIT.md for the expected result
python scripts/audit_numbers.py   # checks the numbers in the docs against results/
```

`results/part0_*`, `part1_*`, `headroom.csv`, `step4_data_checks*` and `step4_kk_check*` come from analysis runs (`bd24.eval.subsets`, `detection`, `headroom`, `datachecks`, `kkcheck`), not from report stages.

## Seeds

Seeds 0-7 are for tuning and 20-27 for validation. Results are reported on seeds 100-114 only.
