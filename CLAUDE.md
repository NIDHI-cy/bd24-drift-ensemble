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

Build steps 1 (synthetic stream, drift injection, metrics, recovery time) and 2 (ensemble, voting, oversampling, local runner) are done. Step 3 (drift detectors and member replacement) is in progress on branch `step-3-drift-replacement`; Parts 0 to 3 (detectors, member replacement, runner and event log) are done. Next are the final runs on seeds 100-114, under the approved `docs/ANALYSIS_PLAN.md` (tag `step-3-final-plan`); change nothing the plan covers. Known results: members are near-copies, so recall voting and even the ensemble itself add nothing yet. In the Part 2 pilot, replacing members added nothing beyond clearing old rows (C no better than H), and one fixed mix of varied members (V1-V4) performed worse, possibly because its members were weaker; do not try a second. See "Ensemble members" and "Pilot of the Step 3 variants" in `docs/ARCHITECTURE.md`.

Seeds 0-7 are for tuning and 20-27 for validation. Report final results on seeds 100 and up only.

Large intermediate files go to `BD24_DATA` (default `~/bd24-data`), outside OneDrive.

## Commands

- Install: `python -m pip install -e ".[dev]"` (Python 3.10)
- Test: `python -m pytest -q`; test files are independent, so they can be run in parallel
- Compare methods on a synthetic stream: `python -m bd24.runners.local` (`--methods C H --out DIR` also writes `events.json`)
- Final experiments: `python -m bd24.eval.final rehearse` (tuning seeds); `run --confirm` uses the final seeds, once
