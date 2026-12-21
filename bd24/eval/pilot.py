"""Part 2 pilot: does replacing members help? Tuning seeds 0-7 only.

    python -m bd24.eval.pilot strength   # variant C with several prior strengths
    python -m bd24.eval.pilot run        # A, A10, F, H and S (C is reused)
    python -m bd24.eval.pilot report     # tables from the saved results

All G-means here are measured on fresh probe records of the current concept,
before each batch (see bd24/eval/headroom.py).
"""

import argparse
import copy
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from bd24.core.pipeline import VARIANTS, Config
from bd24.data.drift import DriftEvent, inject_drift
from bd24.eval.detection import HORIZON, LOSS, NEW_RATIO, STEADY_ROWS, TUNING_SEEDS
from bd24.eval.headroom import (
    HOLD,
    ROWS,
    WINDOW,
    add_drift,
    affects,
    after_drift,
    minority_until,
    run_until_drift,
)
from bd24.eval.recovery import gmean_lost, recovery_time
from bd24.eval.reference import TrueChangeTrigger

STRENGTHS = (3, 5, 10, 20)
DRIFTS = {  # ratio -> (kind, severity)
    0.002: [("abrupt", "medium"), ("abrupt", "severe"), ("gradual", "severe")],
    0.01: [("abrupt", "severe")],
}
RUNS = Path("results/part2_pilot.csv")
REPLACEMENTS = Path("results/part2_replacements.csv")
PAIRS = (("C", "A"), ("H", "A"), ("C", "H"), ("C", "S"), ("C", "A10"), ("F", "A"), ("C", "F"))


def run_one(task: tuple[str, float, float, int]) -> tuple[list[dict], list[dict]]:
    """One variant on every stream of one ratio and seed."""
    variant, strength, ratio, seed = task
    config = Config(seed=seed, prior_strength=strength, **VARIANTS[variant])
    base = run_until_drift(ratio, config, seed)
    runs, replacements = [], []

    def finish(base, X, y, drift, X_new, kind, severity):
        start = drift.start
        model = copy.deepcopy(base.model)
        real = kind in ("abrupt", "gradual")
        if variant == "F" and real:
            model.trigger = TrueChangeTrigger([drift])
        predictions, probe = np.full(len(y), -1), np.full(len(y), np.nan)
        predictions[:start], probe[:start] = base.predictions[:start], base.probe[:start]
        probes = (base.X_probe, X_new, base.y_probe)
        probe = after_drift(model, True, X, y, drift, probes, predictions, probe)["probe"]

        names = dict(variant=variant, strength=strength, minority_ratio=ratio, drift=kind,
                     severity=severity, affects=affects(severity), seed=seed)  # fmt: skip
        span = round(WINDOW / ratio)
        window = min(round(LOSS / ratio), len(y) - start)
        recovery = recovery_time(
            probe, start, baseline_window=span, threshold=0.95, hold=round(HOLD / ratio)
        )
        alarms = [e for e in model.events if e["type"] == "alarm" and e["kind"] == "error"]
        after_end = drift.end + np.flatnonzero(y[drift.end :] == 1)
        limit = after_end[min(HORIZON, len(after_end)) - 1]  # as in Part 1

        def is_hit(alarm_row):
            return bool(real and start <= alarm_row <= limit)

        done = [e for e in model.events if e["type"] == "replacement"]
        runs.append(names | dict(
            gmean_before=float(np.nanmean(probe[start - span : start])),
            gmean_lost=gmean_lost(probe, start, window, span),
            gmean_window=float(probe[start : start + window].mean()),
            gmean_all=float(np.nanmean(probe)),
            recovery_status=recovery.status,
            recovery_rows=recovery.records,
            recovery_minority=minority_until(y, start, recovery),
            scored_rows=int((~np.isnan(probe)).sum()),
            error_alarms=len(alarms),
            false_alarms=sum(not is_hit(e["row"]) for e in alarms),
            replacements=len(done),
            training_skipped=sum(e["type"] == "training_skipped" for e in model.events),
        ))  # fmt: skip
        for e in done:
            hit = is_hit(e["alarm_row"])
            row = names | dict(
                after_drift=hit, first_hit=False, repeat=e["repeat"], tied=e["tied"],
                alarm_row=e["alarm_row"], change_row=e["change_row"], effective_row=e["row"],
                minority_available=e["minority_available"],
                agreement_before=e["agreement_before"], agreement_after=e.get("agreement_after"),
            )  # fmt: skip
            if hit:
                earlier = [r for r in replacements if r["after_drift"] and same_run(r, row)]
                row["first_hit"] = not earlier
                row["delay_minority"] = int((y[start : e["alarm_row"] + 1] == 1).sum())
                row["change_error_rows"] = e["change_row"] - start
                row["change_error_minority"] = signed_minority(y, start, e["change_row"])
            for checkpoint, scores in e.get("comparison", {}).items():
                for group, values in scores.items():
                    row[f"{group}_{checkpoint}"] = float(np.mean(values)) if values else None
            replacements.append(row)

    for kind, severity in DRIFTS[ratio]:
        X, drift, X_new = add_drift(base, severity, kind, ratio, seed)
        finish(base, X, base.y, drift, X_new, kind, severity)

    event = DriftEvent("imbalance", len(base.y) // 2, minority_ratio=NEW_RATIO[ratio])
    X, y, (drift,) = inject_drift(base.X, base.y, [event], seed=seed)
    finish(base, X, y, drift, base.X_probe, "imbalance", "-")

    if ROWS[ratio] != STEADY_ROWS:  # false alarms are rare: measure them on a long stream
        base = run_until_drift(ratio, config, seed, STEADY_ROWS)
    middle = DriftEvent("abrupt", len(base.y) // 2, features=(0, 1))  # position only
    finish(base, base.X, base.y, middle, base.X_probe, "none", "-")
    return runs, replacements


def same_run(a: dict, b: dict) -> bool:
    keys = ("variant", "strength", "minority_ratio", "drift", "severity", "seed")
    return all(a[k] == b[k] for k in keys)


def signed_minority(y: np.ndarray, start: int, row: int) -> int:
    """New minority records thrown away by dating the change at `row`.

    Negative if it is dated too early: the number of old ones kept.
    """
    low, high = sorted((start, row))
    return int(np.sign(row - start)) * int((y[low:high] == 1).sum())


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def parse(text: str):
    if text in ("True", "False", ""):
        return {"True": True, "False": False, "": None}[text]
    try:
        return float(text)
    except ValueError:
        return text


def merge(path: Path, rows: list[dict], variants: set) -> None:
    """Add new rows, replacing earlier results of the same variants."""
    rows = [r for r in read(path) if (r["variant"], r["strength"]) not in variants] + rows
    fields = dict.fromkeys(key for row in rows for key in row)
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary(values) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    std = np.std(values, ddof=1) if len(values) > 1 else 0
    digits = 4 if max(map(abs, values)) < 2 else 0
    return f"{np.mean(values):.{digits}f} +/- {std:.{digits}f}"


def report() -> None:
    runs = read(RUNS)
    streams = list(dict.fromkeys((r["minority_ratio"], r["drift"], r["severity"]) for r in runs))
    table = defaultdict(dict)
    for r in runs:
        stream = (r["minority_ratio"], r["drift"], r["severity"])
        table[stream, r["variant"], r["strength"]][r["seed"]] = r
    chosen = Config.prior_strength

    print("Prior strength k, variant C: lost G-mean")
    for stream in streams:
        if stream[1] in ("abrupt", "gradual"):
            cells = [summary([r["gmean_lost"] for r in table[stream, "C", k].values()]) for k in STRENGTHS]
            print(" ", *stream, *(f"k={k}: {c}" for k, c in zip(STRENGTHS, cells)), sep="  ")

    print("\nmean +/- std over seeds; 'window' is the mean G-mean over the lost-G-mean window")
    for stream in streams:
        print(*stream)
        for variant in VARIANTS:
            part = list(table[stream, variant, chosen].values())
            if not part:
                continue
            status = [r["recovery_status"] for r in part]
            print(f"  {variant:<4} before {summary([r['gmean_before'] for r in part])}"
                  f" | lost {summary([r['gmean_lost'] for r in part])}"
                  f" | window {summary([r['gmean_window'] for r in part])}"
                  f" | all {summary([r['gmean_all'] for r in part])}"
                  f" | recovery {summary([r['recovery_minority'] for r in part])} minority"
                  f" ({status.count('recovered')}/{status.count('no_drop')}/{status.count('not_recovered')})"
                  f" | alarms {np.mean([r['error_alarms'] for r in part]):.1f}"
                  f" false {np.mean([r['false_alarms'] for r in part]):.1f}"
                  f" repl. {np.mean([r['replacements'] for r in part]):.1f}")  # fmt: skip

    print("\nPaired differences per seed (seeds 0-7), then mean +/- std")
    for stream, (first, second) in product(streams, PAIRS):
        a, b = table[stream, first, chosen], table[stream, second, chosen]
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        print(*stream, f"{first}-{second}")
        real = stream[1] in ("abrupt", "gradual")
        keys = ["gmean_lost", "recovery_minority", "gmean_before", "gmean_window"]
        for key in keys if real else ["gmean_all"]:
            pairs = [(a[s][key], b[s][key]) for s in seeds]
            differences = [None if None in p else p[0] - p[1] for p in pairs]
            digits = 0 if key in ("gmean_lost", "recovery_minority") else 4
            cells = " ".join("-" if d is None else f"{d:+.{digits}f}" for d in differences)
            print(f"  {key:<18}{summary(differences):<20} [{cells}]")

    print("\nReplacements")
    rows = [r for r in read(REPLACEMENTS) if r["strength"] == chosen]
    for (ratio, drift, severity), variant in product(streams, ("F", "C", "S")):
        part = [r for r in rows if (r["minority_ratio"], r["drift"], r["severity"], r["variant"])
                == (ratio, drift, severity, variant)]  # fmt: skip
        for after in (True, False):
            group = [r for r in part if r["after_drift"] is after]
            if not group:
                continue
            repeats = sum(r["repeat"] > 0 for r in group)
            first = [r for r in group if r["first_hit"]] if after else group
            errors = [r.get("change_error_minority") for r in first]
            print(f"  {ratio} {drift} {severity} {variant} {'after drift' if after else 'false alarm'}:"
                  f" {len(group)} ({repeats} repeats), first in {len(first)}, tied {sum(r['tied'] for r in group)},"
                  f" delay {summary([r.get('delay_minority') for r in first])},"
                  f" change error {summary(errors)}"
                  f" (early {sum(e is not None and e < 0 for e in errors)},"
                  f" late {sum(e is not None and e > 0 for e in errors)}),"
                  f" agreement {summary([r['agreement_before'] for r in group])}"
                  f" -> {summary([r['agreement_after'] for r in group])}")  # fmt: skip
            for checkpoint in (10, 20, 50):
                cells = [f"{g} {summary([r.get(f'{g}_{checkpoint}') for r in first])}"
                         for g in ("new", "replaced", "survivors")]  # fmt: skip
                print(f"      after {checkpoint} minority: " + ", ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot of the Step 3 variants")
    parser.add_argument("stage", choices=("strength", "run", "report"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.stage == "report":
        report()
        return

    if args.stage == "strength":
        variants = [("C", k) for k in STRENGTHS]
    else:
        variants = [(v, Config.prior_strength) for v in VARIANTS if v != "C"]
    tasks = [(*v, ratio, seed) for ratio, v, seed in product(sorted(ROWS), variants, TUNING_SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_one, tasks))
    merge(RUNS, [r for runs, _ in results for r in runs], set(variants))
    merge(REPLACEMENTS, [r for _, rows in results for r in rows], set(variants))


if __name__ == "__main__":
    main()
