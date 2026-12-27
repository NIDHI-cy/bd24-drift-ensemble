# Pre-report audit (2026-12-27)

Audit of the repository at commit `20ac603` (branch `step-4-real-data`). **Nothing was fixed**: every finding below is open until approved. No experiment setting or result file was changed.

One audit-only rerun was made, saving nothing: C on replay 100 of three streams, to split the alarm counts by kind (finding R1). Its predictions were identical to the saved runs.

## 1. Independent review

There were two fresh-context reviewers:
- an ML-evaluation reviewer, on the evaluation code and all results docs;
- a Python reviewer, on `bd24/`.

I checked every finding below against the code or data. One reviewer point was wrong and is dropped: it said CLAUDE.md calls F1-F3 "planned". CLAUDE.md:73 already says "done".

| # | Severity | Finding | File:line | Could change a reported result |
|---|---|---|---|---|
| R1 | **important** | The reported **alarm counts include class-ratio alarms**, which never clear rows or replace members. `_react` records ratio and error alarms both as `type="alarm"`. Step 3 filters on `kind == "error"`; Step 4, Step 5 and the follow-ups do not. Verified by rerunning replay 100: cic_natural has 844 alarms = 725 ratio + 119 drift (111 replacements); cic_thinned 87 = 77 + 10; credit_control 4 = 2 + 2. | bd24/eval/realdata.py:193, :318; bd24/core/pipeline.py:375; docs/RESULTS_STEP4.md:101; docs/LIMITATIONS.md:11 | **Yes:** the `alarms` and `blocks_with_alarm` columns, "about 840 alarms per replay" and the explanation built on it. Predictions, G-mean and replacement counts do not change. |
| R2 | important | The **C vs KF50 comparison differs in update frequency** (every 1,000 rows against every 50,000) as well as in method. KF50 was not tuned (forest = Spark ML defaults: 20 trees, depth 5), while the ensemble's settings were tuned on seeds 0-7. In F1 only C's ratio was tuned. "The limitation of the base paper's batch design" therefore overreaches. | docs/RESULTS_STEP4.md:76, :178; bd24/baselines/kdtree.py:34 | A claim, not a number |
| R3 | important | **F1 tuning and reporting replays share most of their rows.** Every replay is a random 90% subset of the same 284,807 credit-card rows. The seeds never overlap, but "chosen on tuning seeds and reported once" reads like an independent holdout. | bd24/eval/realdata.py:90-95; docs/RESULTS_FOLLOWUP.md:37 | A claim (possibly optimistic) |
| R4 | important | **The F2 burst test is weaker than stated.** The n values count (replay, block) pairs, but there are only 14 attack types, the replays overlap, and block length is confounded with attack type. "Predictions, fixed before looking" sits only in a docstring committed together with the results (3a66cf8), so git cannot confirm the order. The block-length range is also wrong (N3). | docs/RESULTS_FOLLOWUP.md:66-84; bd24/eval/followup.py:460 | A claim, plus one number (N3) |
| R5 | important | **Causal explanations are stated as fact.** "The damage: each replacement throws away members that had learned earlier attack types" was not tested. F3's split of the slowdown into shuffle, Python round trip and Arrow serialisation was not measured: only read-plus-votes time and broadcast time were. | docs/RESULTS_STEP4.md:101-103; docs/RESULTS_FOLLOWUP.md (F3 findings); docs/LIMITATIONS.md:5 | Claims ("consistent with" needed) |
| R6 | important | **F3 has one run per cell.** "More cores make distributed mode slower" is a 12-24% drop, the same order as Step 5's run-to-run variation (up to about 35%). "Always slower, 0.39-0.77" is supported; the core trend is only suggestive. | docs/RESULTS_FOLLOWUP.md (F3) | Possibly the ratios |
| R7 | important | **With a label delay, new members' recall weights and ranking are updated with votes cast by the members they replaced.** Pending batches were predicted before the replacement. This affects only F2's C runs at k > 0; k = 0 is unaffected, which matches the 77 identical k = 0 runs. | bd24/core/pipeline.py:253-255, :273-274 | Possibly F2 C at k > 0 (likely small) |
| R8 | minor | `f2_record` and `f2_report` silently use the Step 4 k = 0 run when a run file is missing. All 287 runs exist, but a partial rerun would report k = 0 numbers as delayed. | bd24/eval/followup.py:396, :454-457 | No (all files present) |
| R9 | minor | Errored runs are saved under the final name, so a resumed stage counts them as done. The reports list errors and the follow-up scorers raise. | bd24/eval/realdata.py:179, :367; bd24/eval/followup.py:63, :91 | No |
| R10 | minor | `spread` drops NaN values without showing n. In the reported tables NaN occurs only as KF precision on CIC, where KF predicts no attacks; that row shows "(3 of 15)". | bd24/eval/followup.py:168; bd24/eval/realdata.py:547 | No (checked: no NaN in F1/F2 precision) |
| R11 | minor | Stale documentation: | | No |
| | | - LIMITATIONS future work 1, 2 and 4 are now done by F1-F3. | docs/LIMITATIONS.md:17-20 | |
| | | - LIMITATIONS item 9 has no pointer to F2. | docs/LIMITATIONS.md:13 | |
| | | - LIMITATIONS item 5 has no pointer to F1. | docs/LIMITATIONS.md:9 | |
| | | - "mapInPandas was not built" needs a pointer to F3. | docs/RESULTS_STEP5.md:7 | |
| R12 | minor | `window_gmean` falls back to recall alone when a block's first 100 flows hold no benign rows. It is the same for all methods. | bd24/eval/realdata.py:288 | Possibly post-drift G-mean levels, not comparisons |
| R13 | minor | Robustness only: | | No |
| | | - minority label 1 is hard-coded in the detector settings; | detectors.py:26 | |
| | | - the CIC cache is keyed by file sizes only; | datasets.py:70 | |
| | | - a Spark resume does not check the config (stages pass `--fresh`); | spark.py:87 | |
| | | - some files are opened without being closed; | | |
| | | - `rows_per_second` includes warm-up training time. | realdata.py:325 | |
| R14 | minor | Recovery on credit card is judged on rolling windows of 50 frauds, which is noisy. The docs already call the credit drift uninformative. | bd24/eval/realdata.py:247 | No |

What both reviewers checked and found sound:
- No future or oracle information reaches any method. True drift positions and change points are used only to build streams and to score.
- The prequential order is correct, and oversampling happens only after prediction.
- Preprocessing is fitted on the warm-up only.
- The F1 threshold uses warm-up data only.
- The F2 delay queue does not leak labels.
- All methods get the same replays, warm-up, preprocessing and seeds. Seeds 0-7 alone drove tuning.
- Metrics match their definitions, with explicit NaN handling and explicit handling of batches without minority rows.
- Seeding is deterministic, and Spark executor votes are realigned to their rows.

## 2. Number consistency (`scripts/audit_numbers.py`)

**Method.** The script extracts every number from the six documents and matches it against the values in the results files each document draws on (tables, CSV cells and JSON values):
- A match must agree at the number of decimals the doc shows, with the same sign.
- Skipped: code spans, identifiers (step, seed, replay, k, `local[n]`, dates, versions) and integers under 20, such as "15 of 15". These are not checked automatically.

Section 3 shows the committed tables themselves reproduce from the saved runs. Together the two checks link each doc number to the saved runs.

| Document | Matched | Unmatched | Skipped |
|---|---|---|---|
| RESULTS_STEP3.md | 96 | 1 | 27 |
| RESULTS_STEP4.md | 157 | 5 | 99 |
| RESULTS_STEP5.md | 114 | 10 | 31 |
| RESULTS_FOLLOWUP.md | 871 | 7 | 399 |
| LIMITATIONS.md | 17 | 0 | 27 |
| CLAUDE.md | 9 | 5 | 25 |

The 28 unmatched numbers (`docs/audit/numbers_unmatched.csv`) were checked by hand.

**Mismatches:**

| # | Where | Doc says | Saved data say | Changes the meaning? |
|---|---|---|---|---|
| N1 | RESULTS_FOLLOWUP.md:49 | cic_thinned has "1,029,822" scored rows | Replay 100: 1,029,077; range over replays 1,028,727-1,029,723. No replay has 1,029,822. | No ("about 5%" holds) |
| N2 | RESULTS_FOLLOWUP.md:49 | 50,000 rows is "about 26% of credit_control's 189,213 scored rows" | 189,213 is replay 100 only; the range is 184,741-205,194, so 24-27% | No; should say "replay 100" or give the range |
| N3 | RESULTS_FOLLOWUP.md:67 | Block length "about 4,500 to 70,000" | Per replay 1,815-72,027; block medians 5,008-70,497 | Minor |
| N4 | RESULTS_STEP4.md:170 | KF50 "refits on about 360,000 rows" | The window is the warm-up size: median about 313,000-316,000 (221,000-411,000) on CIC | No (the cost explanation holds) |
| N5 | RESULTS_FOLLOWUP.md:51 | "281 runs" | 287 runs: 281 in `f2-run` plus 6 in `f2-check` | Minor |
| N6 | RESULTS_STEP5.md:5 | "Measurements ran at commit 892e1ad" | 88 of 96 runs at 891a516, 8 at 892e1ad; the diff touches only step5.py sleep handling | No |
| N7 | RESULTS_STEP4.md:101; LIMITATIONS.md:11 | "about 840 alarms per replay" | 823-853 recorded alarms (matches), but about 119 of 844 are drift alarms (R1) | **Yes:** the count is right, but the word "drift" is not |

**Unmatched but correct:**
- **Derived:**
  - The live producer rates 2,455, 3,928, 2,618 and 4,189 are 50% and 80% of 4,910 and 5,236.
  - 20,500 and 26,000 rows/s are scored rows over seconds.
  - 450,000 attacks on CIC natural: the median of scored positives is 451,211.
- **Rounded:** 7,000, 8,400 and 15,400; 3,200 and 4,900.
- **From the run logs:** F2 17,009 s; F3 790, 888 and 967 s.
- **Settings:** 300,000 rows.
- **The base paper's citation numbers.**
- **Script artifacts:** in "3,127-4,540" the script read only "540".

## 3. Clean reproduction

- **Clone and environment.** I cloned `20ac603` into an empty temporary folder, made a fresh venv, and installed `docker/spark/requirements.txt` plus matplotlib 3.10.8. The versions are identical to those of the reported runs.
- **Finding:** `pip install -e .` fails with the venv's original pip ("editable mode currently requires a setuptools-based build"). It works after `python -m pip install --upgrade pip`, which is now in the README.
- **Finding:** there is no pinned requirements file for the host, only `pyproject.toml` without versions. The pins live in `docker/spark/requirements.txt`, which the README now uses.
- **Tests:** 225 passed, 1 skipped (the PySpark test, which runs in the Spark image, where it passes). The tests use synthetic data only.
- **Regeneration.** Every report-only stage was rerun in the clone from the saved runs: Step 3 final and rehearsal, the pilot, Step 4 pilot and full, the Step 5 report, F1 report and figure, F2 report and bursts, and the F3 report. All 10 commands exited 0.
- **Diff:** every regenerated table, CSV and figure is byte-identical to the committed file except `results/step4_pilot_runs.csv`. That file gains 4 columns (`precision`, `fp_per_tp`, `true_positives`, `false_positives`) that scoring added after the pilot table was committed. All 43 shared columns are identical in all 65 rows, so the committed pilot CSV is stale, not wrong.
- **Not regenerated:** these come from analysis runs, not report stages: `part0_*` (`subsets`), `part1_*` (`detection`), `headroom.csv`, `step4_data_checks*` and `step4_feature_auc.md` (`datachecks`, from the raw data), and `step4_kk_check*` (`kkcheck`).
- **README:** there was none. `README.md` is now drafted: install with pins, data, tests, Steps 3-5, F1-F3, the Spark pipeline, regeneration and the demo.

## 4. Viva demo

`scripts/demo.ps1` runs `scripts/demo_job.py` (`docs/DEMO.md` has the steps and talking points):
- The job catches up on rows 0-109,999 of credit_drift, replay 0 (a tuning seed), on the driver.
- It then streams rows 110,000-159,999 through Kafka and Spark at 2,500 rows/s with C, printing throughput, latency, alarms and replacements per micro-batch, and stops the containers.

It was tested end to end twice, the second time after silencing Spark's startup log:

| Run | Total time | Streamed | Latency per block | Alarms | Replacements | Against the Step 4 run | Exit |
|---|---|---|---|---|---|---|---|
| 1 | 60 s | 50,000 rows in 21.2 s (2,361 rows/s) | median 434 ms, p95 1,375 ms | 4 (2 drift, 2 ratio) | 2 | predictions, alarms and replacements identical | 0 |
| 2 | 51 s | 50,000 rows in 20.6 s (2,431 rows/s) | median 342 ms, p95 1,033 ms | 4 (2 drift, 2 ratio) | 2 | identical | 0 |

## 5. Fixes (approved 2026-12-27)

Fixed in the approved order, one commit per group. R10 and R12-R14 are left as they are unless noted.

1. **R1, alarm counts.** Every table and runs CSV that showed alarms now shows drift alarms and class-ratio alarms separately (Step 4 pilot and full, Step 5 parity and restart, F1 and F2 runs CSVs); `blocks_with_alarm` became `blocks_with_drift_alarm`. No rerun was needed. The ratio detector sees only the labels, so its alarm rows were recomputed from each replay's labels (`realdata.split_alarms`). Every recomputed ratio alarm was found among the saved alarm rows, and the rest are the drift alarms. On replay 100 this gives exactly the audit rerun's split (cic_natural 725 + 119, cic_thinned 77 + 10, credit_control 2 + 2). Every other column of every regenerated table is unchanged. C on cic_natural over the 15 replays: median 111 drift alarms (105-124), 723 ratio alarms (715-735) and 105 replacements (97-113). The CIC natural explanation (RESULTS_STEP4.md, LIMITATIONS.md items 7 and future work 3) now uses this split. The pilot CSV was regenerated with it, which also removes its stale columns.
2. **R7, F2 weight bug.** Fixed in `Pipeline._absorb`. Each delayed batch now keeps the ids of the members that voted on it. A member replaced since then keeps its own recall weights and ranking, and the replacement log skips that batch (`MemberRecalls.update` takes a member mask). The new test `test_delayed_labels_update_the_weights_only_of_members_that_voted` fails on the old code: retired positions 1, 6 and 7 were updated. k = 0 is untouched by construction, and a fresh in-memory run of C at k = 0 on replay 100 is again identical to the reference on every row (credit_control at 1:1 and 1:20, cic_thinned at 1:1). The affected runs, C at k > 0 (90 runs), are rerun into `followup/runs/f2_r7/`, with the earlier runs kept in `f2/` for `f2-r7-change`.
3. **R8, R9, resume traps.** `f2_record` (used by `f2-report` and `f2-bursts`) now falls back to Step 4's run only for KF50 at k = 0 on seeds other than 100, the runs that were never rerun. Any other missing F2 run stops the stage with "F2 run missing". A run now counts as finished only if its record exists and holds no error (`realdata.finished`), in Step 4 (`run_task`, `run_all`) and in F1 and F2 (`run_method`, `run_tasks`, `run_f2`, `run_f2_tasks`). An errored run is run again on resume. Tests: `test_a_missing_f2_run_is_an_error_not_the_k0_run`, `test_an_errored_run_is_run_again_on_resume`.
4. **R2-R6, wording.**
   - R2: RESULTS_STEP4.md now states that C and KF50 also differ in update frequency (every 1,000 rows against every 50,000) and that KF50 was not tuned (Spark ML default forest, 20 trees, depth 5), while the ensemble was tuned on seeds 0-7. "The limitation of the base paper's batch design" is removed, and the conclusion is limited to the base paper's approach "as retrained here".
   - R3: F1 notes that tuning and final replays share most of their rows.
   - R4: the F2 burst test states that its n counts (replay, block) pairs over 14 attack types with block length fixed by type, and that git cannot confirm the predictions came first.
   - R5: the CIC natural "damage" explanation and F3's cost breakdown are marked as untested.
   - R6: "more cores make it slower" is now suggestive only, with one run per setting. The drop from `local[1]` to `local[4]` is 12-21% (the audit table said 12-24%; the data say 12-21%), within Step 5's 11-38% spread across replays of one setting. "Slower than driver mode in all 9 runs" stays. LIMITATIONS item 1 is changed to match.
5. **N1-N7 and R11.**
   - N1 and N2: F2's setup gives the 15-replay ranges, credit_control 184,741-205,194 scored rows (50,000 = 24-27%) and cic_thinned 1,028,727-1,029,723. Correction to N2 above: 189,213 is not replay 100 either. Replay 100 has 191,213 scored rows; 189,213 comes from Step 5's 5,000- and 10,000-row-block runs.
   - N3: block lengths are now 1,815-72,027 (medians per type 5,008-70,497).
   - N4: KF50 refits on a warm-up-sized window, median about 315,000 rows on CIC (221,000-411,000).
   - N5: "287 runs: 281 in `f2-run` and 6 in `f2-check`".
   - N6: Step 5 names both commits, 891a516 (88 runs) and 892e1ad (8).
   - N7: fixed with R1.
   - R11: LIMITATIONS items 5 and 9 point to F1 and F2. Future work 1, 2 and 4 now say what F1-F3 did and what is still open. RESULTS_STEP5.md points to F3 for `mapInPandas`, and RESULTS_STEP4.md's conclusion points to F1.
6. **Reproducibility.** A new `requirements.txt` pins the host environment of the reported local runs exactly: the core packages, matplotlib, pytest and all their dependencies, taken from this machine's installed versions. A fresh venv installed from it has exactly these versions and `pip check` finds no conflicts. README.md and CLAUDE.md install from it, with the pip upgrade as the first, required step.
7. **R10** (under 10 minutes, so fixed): `followup.spread` now shows "(n of N)" whenever it leaves NaN values out, as Step 4's tables already did. No F1 or F2 table has NaN, so `results/followup_f1.md` regenerates byte-identically. While there, `f2-run`'s final error check uses `finished` instead of a file it left open. R12-R14 are left as they are.

**After the fixes:**
- **Tests:** 230 passed, 1 skipped. That is the 225 from before plus 5 new tests (two for the alarm split, one each for R7, R8 and R9). A fresh clone installed as the README says, from `requirements.txt`, gives the same result.
- **Number check:** `scripts/audit_numbers.py` matched 1,301 numbers and left 29 unmatched (`docs/audit/numbers_unmatched.csv`). None is a mismatch. The old ones are still the derived, rounded, log, setting and citation numbers listed in section 2. The new ones were recomputed from the saved replays for N1 and N4 (1,028,727-1,029,723 scored rows; warm-up windows of 221,000 and about 315,000 rows) or come from the data checks (284,807 credit-card rows). "840" is kept on purpose, quoted as the old figure. "029,723" is a script artifact.
- **R7 rerun (done):** the 90 runs of C at k > 0 were rerun without failures ("287 runs, 90 to do"; k = 0 identical on all 77 runs). The F2 tables, the burst test and `results/followup_f2_r7_change.md` were regenerated, and RESULTS_FOLLOWUP.md (F2) describes the bug and the change. Credit card is practically unchanged. On cic_thinned the median change is +0.002 G-mean, with single replays moving by up to −0.21 and +0.11 at k = 50,000. No conclusion changes. Afterwards: 230 passed, 1 skipped. The number check finds 31 unmatched numbers and no mismatch; the two new ones are "about 190,000" (rounded) and the pre-fix −0.472, quoted on purpose.
