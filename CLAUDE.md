# BD-24: Drift-Triggered, Imbalance-Weighted Online Ensemble on Spark

Big data course project (syllabus Units 3 and 4, stream processing). The source of truth for the brief is `ps explanation.png`.

## Problem statement

Build an online ensemble whose members are replaced when drift is detected (ADWIN/Page-Hinkley) and whose votes are weighted by per-class recall, so rare classes are not drowned out after drift.

## Base paper

Sleeman, Roseberry, Ghosh, Cano & Krawczyk, "Improved KD-tree Based Imbalanced Big Data Classification and Oversampling for MapReduce Platforms", *Applied Intelligence* (Springer), 54: 12558–12575, 2024. https://par.nsf.gov/servlets/purl/10645365

**Limitation we address:** its KD-tree oversampling and classification is designed for static batch data on MapReduce/Spark. It does not handle streaming data with concept drift and changing imbalance ratios.

## Objectives

1. Drift detectors (ADWIN, Page-Hinkley)
2. Ensemble with class-weighted voting (weights from per-class recall)
3. Member replacement policy, triggered by detected drift
4. Evaluation

**Deliverables:** the ensemble, the study, and a report section.

## Scope rules

- Use simple **random oversampling** inside the ensemble. Do not use KD-tree oversampling, SMOTE or other synthetic methods there.
- KD-tree appears only as a batch baseline, not as part of our method.

## Data and stack

- **Datasets:** credit-card fraud and CIC-IDS2017, replayed as streams with injected drift points
- **Pipeline:** Kafka + Spark Structured Streaming

## Baselines

1. No resampling
2. Random oversampling
3. Batch KD-tree

## Metrics

- Prequential G-mean
- Minority-class recall
- Recovery time after drift
- Throughput
- Micro-batch latency

## Working guidelines

These follow from the brief but are not stated in it.

- Evaluate prequentially: predict on each micro-batch first, then update the metrics, detectors and model with it. Never oversample before predicting or scoring.
- Do not report accuracy as a headline metric; it is misleading on data this imbalanced.
- Run every method on the same stream order, drift points and seeds, and log the injected drift positions, since recovery time is measured from them.
- State the exact definition of "recovered" wherever recovery time is reported.
- Handle micro-batches with no minority samples explicitly, since per-class recall is undefined there.
- Never present invented or placeholder results as real in the study or report.

## Architecture

Design, component definitions and build order are in `docs/ARCHITECTURE.md`. Read it before writing code, and update it when a design decision changes. Keep `bd24/core` free of Spark and Kafka imports.

## Status

Build steps 1 to 3 are done (branch `step-3-drift-replacement`). The final synthetic run on seeds 100-114 was made once at tag `step-3-final-plan`; results are in `docs/RESULTS_STEP3.md`. Do not rerun it or change settings because of it.

Main finding: at 0.2% minority, reacting to drift helps (C beats A), but the gain comes from clearing old rows. Replacing members (C against H) and recall voting (C against B) add nothing, because members are near-copies. At 1% nothing differs in practice. One fixed mix of varied members (V1-V4) performed worse, possibly because its members were weaker; do not try a second.

Step 4 (real data, branch `step-4-real-data`) is done: the full run on seeds 100-114 was made once at tag `step-4-full-plan`; results are in `docs/RESULTS_STEP4.md`. Do not rerun it or change settings because of it. Main finding: oversampling and online updating beat the batch KD-tree baselines clearly; drift-triggered replacement is neutral on credit card and thinned CIC-IDS2017 and harmful on natural CIC-IDS2017 (24% attacks, about 111 drift alarms and 105 replacements per replay); recall voting adds nothing.

Step 5 (Kafka + Spark Structured Streaming, branch `step-4-real-data`) is done; results are in `docs/RESULTS_STEP5.md`. Main finding: the Spark runner matches Step 4 row for row (115 of 115 runs) and resumes after hard kills with identical predictions; the ensemble runs on the driver, throughput is about 3,200-5,100 rows/s at 1,000-row micro-batches, bounded mainly by Spark's per-micro-batch overhead, and more cores do not help. Limitations and future work, with their evidence files: `docs/LIMITATIONS.md`.

Follow-up experiments F1-F3 (precision on credit card, delayed labels, distributed scoring) are done: plan in `docs/FOLLOWUP_PLAN.md`, results in `docs/RESULTS_FOLLOWUP.md`. They are labelled "follow-up" everywhere and kept separate: the Step 3-5 results must not change.

The final report is `docs/BD24_Final_Report_Team24.docx` (and `.pdf`), built by `scripts/make_report.py` from the results files; its references are checked in `docs/REFERENCES_CHECK.md`. Released as tag `v1.0-final` at https://github.com/NIDHI-cy/bd24-drift-ensemble.

Seeds 0-7 are for tuning and 20-27 for validation. Report final results on seeds 100 and up only.

Large intermediate files go to `BD24_DATA` (default `~/bd24-data`), outside OneDrive.

## Commands

- Install (Python 3.10, pinned): `python -m pip install --upgrade pip`, `python -m pip install -r requirements.txt`, `python -m pip install --no-deps -e .`
- Test: `python -m pytest -q`; test files are independent, so they can be run in parallel
- Compare methods on a synthetic stream: `python -m bd24.runners.local` (`--methods C H --out DIR` also writes `events.json`)
- Final experiments: `python -m bd24.eval.final rehearse` (tuning seeds); `run --confirm` uses the final seeds, once
- Step 4 real data: `python -m bd24.eval.realdata pilot` (seed 0); `full --confirm` (seeds 100-114, once, resumable: rerun the same command after an interruption); `report full`
- Step 5 (PowerShell, Docker Desktop running): `docker compose up -d kafka`; `docker compose --profile jobs build spark`; then `python -m bd24.eval.step5 restart|parity|measure|report` (parity and measure skip finished runs); one job by hand: `docker compose run --rm spark /opt/spark/bin/spark-submit --master "local[1]" --driver-memory 2g /app/bd24/runners/spark.py <stream> <variant> <seed> --fresh`
- Report: `python -m pip install -r requirements-report.txt`, then `python scripts/make_report.py`; `python scripts/audit_numbers.py` checks its numbers
- Follow-up (separate from Steps 3-5): `python -m bd24.eval.followup f1-...|f2-check|f2-run|f2-report|f2-bursts`; F3 (Docker, Kafka up): `python -m bd24.eval.followup_f3 parity|measure|report`
