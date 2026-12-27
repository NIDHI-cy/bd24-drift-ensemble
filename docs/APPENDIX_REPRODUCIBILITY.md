# Appendix: reproducibility

Step-by-step commands are in `README.md`. The full audit report is `docs/AUDIT.md`.

## Environment and data

- **Software.** Python 3.10, with every package pinned in `requirements.txt`: numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, river 0.22.0, pandas 2.3.3 and pyarrow 23.0.1, plus their dependencies. The Spark image (`docker/spark/requirements.txt`; Spark 3.5.10, Kafka 3.9.2) pins the same core versions. Row-for-row parity between runs needs these exact versions.
- **Data.** The data are not in the repository. `docs/DATA.md` gives the sources (credit-card fraud from OpenML 1597; CIC-IDS2017, corrected CNS2022 version), the SHA-256 checksums and the download commands.
- **Seeds.** Seeds 0-7 are for tuning and 20-27 for validation. Every reported result uses seeds 100-114, each run once from a plan fixed before the run (`docs/*PLAN*.md`).
- **Determinism.**
  - Each replay is built once and saved, so every method reads identical rows.
  - Runs are seeded and repeat exactly.
  - The Spark runner reproduces the local runs row for row (115 of 115 runs) and resumes after hard kills with identical predictions.
  - Every table is computed from the saved runs, by the same scoring code for every method.

## Pre-report audit

### What was checked

- **Independent reviews.** Two fresh-context reviewers looked at the evaluation code and all results documents for:
  - data leakage (future data, true drift positions, labels used early);
  - unfair baseline comparisons;
  - tuning on reporting seeds;
  - unsupported claims;
  - bugs that could change a reported number.

  Every finding was then checked against the code or data.
- **Number check.** `scripts/audit_numbers.py` matched every number in the results documents against the saved results files. About 1,300 matched; the rest were checked by hand.
- **Clean reproduction.** A fresh clone, installed from the pinned versions, ran the full test suite. Every results table was regenerated from the saved runs and diffed against the committed tables.

### What was sound

- No future or oracle information reaches any method. True drift positions are used only to build streams and to score them.
- The evaluation is prequential: predict, then score, then learn.
- Oversampling happens only after prediction, and preprocessing is fitted on the warm-up only.
- All methods get the same replays, and only seeds 0-7 drove tuning.
- All regenerated tables matched the committed ones, except one stale pilot CSV, now regenerated.

### What was found and fixed

All fixes are separate commits; details are in `docs/AUDIT.md`, section 5.

- **R1, alarm counts.** The alarm counts reported from Step 4 on included class-ratio alarms. Those alarms are only logged and never clear rows or replace members.
  - The ratio detector reads only labels, so its alarms were recomputed from each replay and split off the saved alarms, without rerunning anything. Every table now shows drift and ratio alarms separately.
  - On CIC natural, C has a median of 111 drift alarms per replay (105-124) and 723 ratio alarms (715-735), with 105 replacements (97-113). The earlier text reported about 840 "alarms".
  - Predictions, G-mean and replacement counts did not change. The explanation of the CIC natural result was rewritten with the real split.
- **R7, a bug in follow-up F2 (delayed labels).**
  - When C replaced members, the batches still waiting for their labels carried the votes of the members that had been replaced. Those votes were then used to update the new members' recall weights.
  - The fix updates each delayed batch's weights only for the members that voted on it; a test fails on the old code.
  - k = 0 was unaffected and stays identical to the reference.
  - The 90 affected runs, C at k > 0, were rerun:
    - credit card: practically unchanged;
    - CIC thinned: a median change of +0.002 G-mean, but single replays at k = 50,000 moved by -0.21 to +0.11.
  - No conclusion changed.
- **R8, R9, resume traps.** A missing F2 run used to be silently replaced by the k = 0 run, and errored runs counted as finished. Both are now errors that stop or redo the stage, with tests.
- **R2-R6, claims made to match the evidence.**
  - The C-versus-KF50 comparison now states that the two also differ in update frequency, and that KF50 was not tuned.
  - F1's tuning and final replays share most of their rows.
  - The F2 burst test rests on 14 attack types, not on its larger n.
  - Untested mechanisms are marked as such.
  - F3's "more cores are slower" is suggestive only: there is one run per setting, and the drop is within run-to-run noise.
- **N1-N7, R11, numbers and stale text.** Six numbers were corrected (counts, ranges and a commit id), none changing a conclusion. A seventh, the alarm count (N7), was right but meant something else (R1). Future-work items already done by the follow-ups were updated, with pointers.
- **Reproducibility.** A pinned host `requirements.txt` was added, and the README now says to upgrade pip first.

### State after the fixes

- **Tests:** 230 passed, 1 skipped, both in the repository and in a fresh clone installed as the README says. The skipped test needs PySpark and passes inside the Spark image.
- **Number check:** no mismatches.
- **Left as they are:** minor robustness points R12-R14, listed in `docs/AUDIT.md`.
