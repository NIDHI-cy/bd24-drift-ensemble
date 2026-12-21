"""Part 1: the detectors on their own, on the errors of variant A.

Variant A never reacts to an alarm, so its errors are recorded once per stream
and every detector setting is replayed on the same recording.

    python -m bd24.eval.detection collect    # record variant A (slow, once)
    python -m bd24.eval.detection tune       # all settings, tuning seeds, minority-only drift
    python -m bd24.eval.detection majority   # majority settings, tuning seeds, both-class drift
    python -m bd24.eval.detection evaluate   # chosen settings, validation seeds
"""

import argparse
import copy
import csv
import os
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from bd24.core.detectors import DETECTOR_PARAMS, ErrorDetectors, RatioDetector
from bd24.core.pipeline import METHODS, Config
from bd24.data.drift import DriftEvent, inject_drift
from bd24.data.synthetic import make_stream
from bd24.eval.headroom import (
    BATCH,
    CONCEPTS,
    HOLD,
    KINDS,
    ROWS,
    SEVERITIES,
    WARMUP,
    WINDOW,
    add_drift,
    affects,
    after_drift,
    minority_until,
    run_until_drift,
)
from bd24.eval.recovery import gmean_lost, recovery_time
from bd24.runners.local import run

TUNING_SEEDS = range(0, 8)  # also used by the headroom check
VALIDATION_SEEDS = range(20, 28)  # seeds 100 and up stay unused until Part 4
# Outside the project by default: OneDrive should not sync the recordings.
CACHE = Path(os.environ.get("BD24_DATA", Path.home() / "bd24-data")) / "part1"
STEADY_ROWS = 300_000  # no-drift streams are long, to measure rare false alarms
NEW_RATIO = {0.01: 0.002, 0.002: 0.01}  # imbalance shift: one falls, one rises
HORIZON = 100  # minority records after the drift is complete that count as detection
LOSS = 200  # lost G-mean is summed over this many minority records' worth of rows

CHOSEN = DETECTOR_PARAMS
MINORITY_GRID = {
    "adwin": [dict(clock=1, delta=d) for d in (0.002, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8)],
    "page_hinkley": [
        dict(threshold=t, delta=d) for t in (5, 8, 10, 12, 15) for d in (0.005, 0.05, 0.1)
    ],
}
MAJORITY_GRID = {
    "adwin": [dict(delta=d) for d in (0.002, 1e-4, 1e-6, 1e-9, 1e-12, 1e-16, 1e-24)],
    "page_hinkley": [dict(threshold=t) for t in (50, 100, 125, 150, 200)],
}


@dataclass
class Recording:
    """Variant A on one stream, from the first scored record."""

    ratio: float
    seed: int
    drift: str  # "none", "abrupt", "gradual" or "imbalance"
    severity: str
    rows: np.ndarray
    y: np.ndarray
    predictions: np.ndarray
    start: int | None = None  # true drift, from the drift log
    end: int | None = None
    recovery_status: str = ""
    recovery_rows: int | None = None
    recovery_minority: int | None = None
    gmean_before: float | None = None
    gmean_lost: float | None = None


def cache_file(ratio: float, seed: int, both: bool) -> Path:
    return CACHE / f"{ratio}_{seed}{'_both' if both else ''}.pkl"


def load(ratio: float, seed: int, both: bool) -> list[Recording]:
    """Both-class drifts if `both`, otherwise all other streams."""
    fields = pickle.loads(cache_file(ratio, seed, both).read_bytes())
    return [Recording(**f) for f in fields]


def collect(task: tuple[float, int, bool]) -> None:
    ratio, seed, both = task
    base = run_until_drift(ratio, Config(seed=seed, **METHODS["recall_voting"]), seed)
    recordings = []

    def record(drift, severity, y, predictions, **details):
        rows = np.arange(WARMUP, len(y))
        recordings.append(
            Recording(
                ratio, seed, drift, severity,
                rows.astype(np.int32), y[rows].astype(np.int8), predictions[rows].astype(np.int8),
                **details,
            )
        )  # fmt: skip

    for severity, kind in product(["both"] if both else SEVERITIES, KINDS):
        X, drift, X_new = add_drift(base, severity, kind, ratio, seed)
        predictions = base.predictions.copy()
        probes = (base.X_probe, X_new, base.y_probe)
        probe = after_drift(
            copy.deepcopy(base.model), True, X, base.y, drift, probes, predictions, base.probe.copy()
        )["probe"]
        span = round(WINDOW / ratio)
        recovery = recovery_time(
            probe, drift.start, baseline_window=span, threshold=0.95, hold=round(HOLD / ratio)
        )
        record(
            kind, severity, base.y, predictions, start=drift.start, end=drift.end,
            recovery_status=recovery.status,
            recovery_rows=recovery.records,
            recovery_minority=minority_until(base.y, drift.start, recovery),
            gmean_before=float(np.nanmean(probe[drift.start - span : drift.start])),
            gmean_lost=gmean_lost(probe, drift.start, round(LOSS / ratio), span),
        )  # fmt: skip

    if both:
        save(recordings, task)
        return

    event = DriftEvent("imbalance", len(base.y) // 2, minority_ratio=NEW_RATIO[ratio])
    X, y, (drift,) = inject_drift(base.X, base.y, [event], seed=seed)
    model, predictions = copy.deepcopy(base.model), np.full(len(y), -1)
    predictions[: drift.start] = base.predictions[: drift.start]
    for i in range(drift.start, len(y), BATCH):
        batch = slice(i, i + BATCH)
        predictions[batch] = model.process(X[batch], y[batch]).predictions
    record("imbalance", "-", y, predictions, start=drift.start, end=drift.end)

    X, y = make_stream(
        STEADY_ROWS, n_features=30, n_informative=10, minority_ratio=ratio, separation=1.5,
        seed=seed + 50_000,
    )  # fmt: skip
    steady = run(X, y, Config(seed=seed, **METHODS["recall_voting"]), BATCH, WARMUP // BATCH)
    record("none", "-", y, steady.predictions)

    save(recordings, task)


def save(recordings: list[Recording], task: tuple[float, int, bool]) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file(*task).write_bytes(pickle.dumps([vars(r) for r in recordings]))


def judge(rec: Recording, alarms) -> dict:
    """Delay of the first alarm in the detection window; alarms outside are false."""
    result = dict(detected=None, false_alarms=len(alarms), delay_rows=None, delay_minority=None)
    if rec.drift in ("none", "imbalance"):
        return result
    minority = rec.rows[rec.y == 1]
    after_end = minority[minority >= rec.end]
    limit = after_end[HORIZON - 1] if len(after_end) >= HORIZON else rec.rows[-1]
    hits = [a for a in alarms if rec.start <= a.row <= limit]
    result["false_alarms"] = len(alarms) - len(hits)
    result["detected"] = bool(hits)
    result["window_rows"] = int(limit) - rec.start + 1
    if hits:
        first = hits[0]
        result["label"] = first.label
        result["delay_rows"] = first.row - rec.start
        result["delay_minority"] = count_minority(rec, rec.start, first.row)
        # Positive: dated too late, so this many new records are thrown away.
        # Negative: dated too early, so this many old records are kept.
        sign = 1 if first.change_row >= rec.start else -1
        low, high = sorted((rec.start, first.change_row))
        result["change_error_minority"] = sign * count_minority(rec, low, high - 1)
        if rec.recovery_status == "recovered":
            result["late"] = result["delay_rows"] >= rec.recovery_rows
        elif rec.recovery_status == "no_drop":
            result["late"] = True  # nothing to recover from
    return result


def count_minority(rec: Recording, first: int, last: int) -> int:
    """Minority records in rows first to last, both included."""
    return int(((rec.y == 1) & (rec.rows >= first) & (rec.rows <= last)).sum())


def describe(rec: Recording) -> dict:
    names = ("ratio", "drift", "severity", "seed", "recovery_status", "recovery_rows",
             "recovery_minority", "gmean_before", "gmean_lost")  # fmt: skip
    row = {k: getattr(rec, k) for k in names}
    return row | {"affects": affects(rec.severity), "scored_rows": len(rec.rows)}


def tune_one(task: tuple[float, int]) -> list[dict]:
    """Each class on its own, so its settings can be chosen separately."""
    results = []
    for rec in load(*task, both=False):
        minority = rec.y == 1
        for detector in CHOSEN:
            for params in MINORITY_GRID[detector]:
                # the majority is unwatched, so its records can be left out
                detectors = ErrorDetectors(detector, (None, params))
                data = (rec.rows[minority], rec.y[minority], rec.predictions[minority])
                results.append(dict(watched=1, detector=detector, params=str(params))
                               | describe(rec) | judge(rec, detectors.update(*data)))  # fmt: skip
            for params in MAJORITY_GRID[detector]:
                detectors = ErrorDetectors(detector, (params, None))
                alarms = detectors.update(rec.rows, rec.y, rec.predictions)
                results.append(dict(watched=0, detector=detector, params=str(params))
                               | describe(rec) | judge(rec, alarms))  # fmt: skip
    return results


def tune_majority(task: tuple[float, int]) -> list[dict]:
    """The majority detector where the majority really drifts, plus no drift."""
    results = []
    steady = [rec for rec in load(*task, both=False) if rec.drift == "none"]
    for rec in load(*task, both=True) + steady:
        for detector in CHOSEN:
            for params in MAJORITY_GRID[detector]:
                detectors = ErrorDetectors(detector, (params, None))
                # minority records are needed too: they count down the cooldown
                alarms = detectors.update(rec.rows, rec.y, rec.predictions)
                results.append(dict(watched=0, detector=detector, params=str(params))
                               | describe(rec) | judge(rec, alarms))  # fmt: skip
    return results


def evaluate_one(task: tuple[float, int]) -> list[dict]:
    results = []
    for rec in load(*task, both=False) + load(*task, both=True):
        for detector, params in CHOSEN.items():
            alarms = ErrorDetectors(detector, params).update(rec.rows, rec.y, rec.predictions)
            by_class = {f"alarms_class_{c}": sum(a.label == c for a in alarms) for c in (0, 1)}
            results.append(dict(detector=detector) | describe(rec) | judge(rec, alarms) | by_class)
        alarms = RatioDetector().update(rec.rows, rec.y)
        result = dict(detector="ratio", false_alarms=len(alarms), alarms_class_1=len(alarms))
        if rec.drift == "imbalance":
            hits = [a for a in alarms if a.row >= rec.start]
            result.update(detected=bool(hits), false_alarms=len(alarms) - len(hits))
            if hits:
                result["delay_rows"] = hits[0].row - rec.start
                result["delay_minority"] = count_minority(rec, rec.start, hits[0].row)
        results.append(describe(rec) | result)
    return results


def mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else float("nan")


def false_alarm_rate(rows) -> float:
    """False alarms per 60,000 scored rows."""
    return 60_000 * sum(r["false_alarms"] for r in rows) / sum(r["scored_rows"] for r in rows)


def chance(rate: float, rows) -> float:
    """Share of runs where a false alarm alone would land in the detection window."""
    return 1 - float(np.exp(-rate * mean(rows, "window_rows") / 60_000))


def print_tuning(rows: list[dict]) -> None:
    print("False alarms per 60,000 rows on no-drift streams; detected (by chance) @ delay")
    print(f"{'class':<6}{'detector':<14}{'params':<36}{'FA 1%':>7}{'FA 0.2%':>9}"
          + "".join(f"{f'{k[:4]} {r:.1%}':>21}" for k, r in product(KINDS, ROWS)))  # fmt: skip
    groups = defaultdict(list)
    for r in rows:
        groups[r["watched"], r["detector"], r["params"]].append(r)
    for (watched, detector, params), group in groups.items():
        rates = [
            false_alarm_rate([r for r in group if r["drift"] == "none" and r["ratio"] == ratio])
            for ratio in ROWS
        ]
        cells = []
        for kind, ratio in product(KINDS, ROWS):
            part = [r for r in group if (r["drift"], r["ratio"]) == (kind, ratio)]
            luck = chance(rates[list(ROWS).index(ratio)], part)
            cells.append(
                f"{mean(part, 'detected'):.0%} ({luck:.0%}) @ {mean(part, 'delay_minority'):.0f}"
            )
        print(f"{watched:<6}{detector:<14}{params:<36}{rates[0]:>7.2f}{rates[1]:>9.2f}"
              + "".join(f"{c:>21}" for c in cells))  # fmt: skip


def print_evaluation(rows: list[dict]) -> None:
    print("False alarms per 60,000 rows (class 0 / class 1 alarms in brackets)")
    for detector, drift, ratio in product((*CHOSEN, "ratio"), ("none", "imbalance"), ROWS):
        part = [r for r in rows if (r["detector"], r["drift"], r["ratio"]) == (detector, drift, ratio)]
        if detector == "ratio" and drift == "imbalance":
            text = (f"detected {mean(part, 'detected'):.0%}, delay {mean(part, 'delay_rows'):.0f} rows, "
                    f"{mean(part, 'delay_minority'):.1f} minority")  # fmt: skip
            print(f"  {detector:<13}{drift:<10}{ratio:<7}{text}")
        by_class = [sum(r.get(f"alarms_class_{c}", 0) for r in part) for c in (0, 1)]
        print(f"  {detector:<13}{drift:<10}{ratio:<7}{false_alarm_rate(part):.2f}  {by_class}")

    print("\nDelay and recovery in minority records; change error > 0 means dated too late")
    print(f"{'ratio':<7}{'drift':<9}{'severity':<9}{'A before':>9}{'A lost':>8}{'A recov.':>9}   "
          f"{'detector':<14}{'detected':>9}{'chance':>8}{'delay':>12}{'late':>7}{'change err':>14}{'false':>7}")  # fmt: skip
    for ratio, kind, severity, detector in product(ROWS, KINDS, CONCEPTS, CHOSEN):
        key = (ratio, kind, severity, detector)
        part = [r for r in rows if (r["ratio"], r["drift"], r["severity"], r["detector"]) == key]
        found = [r for r in part if r["detected"]]
        steady = [
            r for r in rows if (r["ratio"], r["drift"], r["detector"]) == (ratio, "none", detector)
        ]
        luck = chance(false_alarm_rate(steady), part)
        late = sum(bool(r.get("late")) for r in found)
        delays = [r["delay_minority"] for r in found]
        errors = [r["change_error_minority"] for r in found]
        print(
            f"{ratio:<7}{kind:<9}{severity:<9}{mean(part, 'gmean_before'):>9.3f}"
            f"{mean(part, 'gmean_lost'):>8.0f}{mean(part, 'recovery_minority'):>9.0f}   {detector:<14}"
            f"{f'{len(found)}/{len(part)}':>9}{luck:>8.0%}{pm(delays):>12}{f'{late}/{len(found)}':>7}"
            f"{pm(errors):>14}{sum(r['false_alarms'] for r in part):>7}"
        )


def pm(values: list[float]) -> str:
    if not values:
        return "-"
    std = np.std(values, ddof=1) if len(values) > 1 else 0
    return f"{np.mean(values):.0f} +/- {std:.0f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detectors alone, on variant A's errors")
    parser.add_argument("stage", choices=("collect", "tune", "majority", "evaluate"))
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()

    seeds = {"collect": [*TUNING_SEEDS, *VALIDATION_SEEDS], "tune": TUNING_SEEDS,
             "majority": TUNING_SEEDS, "evaluate": VALIDATION_SEEDS}[args.stage]  # fmt: skip
    tasks = list(product(sorted(ROWS), seeds))  # longest streams first
    with ProcessPoolExecutor(args.workers) as pool:
        if args.stage == "collect":
            streams = [(*t, both) for both in (False, True) for t in tasks]
            list(pool.map(collect, [s for s in streams if not cache_file(*s).exists()]))
            return
        work = {"tune": tune_one, "majority": tune_majority, "evaluate": evaluate_one}[args.stage]
        rows = [row for result in pool.map(work, tasks) for row in result]

    out = Path(f"results/part1_{args.stage}.csv")
    out.parent.mkdir(exist_ok=True)
    fields = dict.fromkeys(key for row in rows for key in row)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print_evaluation(rows) if args.stage == "evaluate" else print_tuning(rows)


if __name__ == "__main__":
    main()
