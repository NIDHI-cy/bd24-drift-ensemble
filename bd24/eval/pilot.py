"""Part 2 pilot: does replacing members help? Tuning seeds 0-7 only.

    python -m bd24.eval.pilot run C H S   # run some settings (default: all)
    python -m bd24.eval.pilot report      # score the saved runs, print tables

Results: results/part2_pilot.csv and results/part2_replacements.csv.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from bd24.eval.detection import TUNING_SEEDS
from bd24.eval.experiment import (
    DATA,
    SETTINGS,
    is_drift,
    load,
    paired,
    replacements,
    run_all,
    score_all,
    stream_of,
    write_csv,
)
from bd24.eval.headroom import ROWS

FOLDER = DATA / "part2"
CONTROLS = (("imbalance", "-"), ("none", "-"))
STREAMS = {  # by minority ratio
    0.002: (("abrupt", "medium"), ("abrupt", "severe"), ("gradual", "severe"), *CONTROLS),
    0.01: (("abrupt", "severe"), *CONTROLS),
}
VARIED = ("V1", "V2", "V3", "V4")  # only run at 0.2%, without the imbalance shift
PAIRS = (
    ("C", "A"), ("C", "H"), ("C", "S"), ("C", "A10"), ("H", "A"), ("H", "A10"), ("H", "S"),
    ("F", "A"), ("C", "F"), ("C", "C_nolimit"), ("H", "H_nolimit"),
    ("C_k3", "C_nolimit"), ("C_k10", "C_nolimit"), ("C_k20", "C_nolimit"),
    ("V2", "V1"), ("V3", "V2"), ("V4", "V3"), ("V4", "H"), ("V4", "S"),
)  # fmt: skip
METRICS = {  # name -> digits shown
    "gmean_after": 4, "gmean_before": 4, "gmean_lowest": 4, "gmean_overall": 4,
    "gmean_lost_vs_a": 0, "recovery_minority": 0, "agreement_after": 4,
}  # fmt: skip


def streams_for(name: str, ratio: float) -> tuple:
    if name not in VARIED:
        return STREAMS[ratio]
    return tuple(s for s in STREAMS[ratio] if s[0] != "imbalance") if ratio == 0.002 else ()


def spread(values, digits: int) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    std = np.std(values, ddof=1) if len(values) > 1 else 0
    return f"{np.mean(values):.{digits}f}+/-{std:.{digits}f}"


def report() -> None:
    records = load(FOLDER, SETTINGS, TUNING_SEEDS)
    runs, changes = score_all(records), replacements(records)
    write_csv(Path("results/part2_pilot.csv"), runs)
    write_csv(Path("results/part2_replacements.csv"), changes)
    print_levels(runs)
    print_pairs(runs, PAIRS)
    print_replacements(changes)


def print_levels(runs: list[dict]) -> None:
    print("Mean +/- std over seeds. after = primary metric; lost and recovery (minority")
    print("records; recovered/no drop/not recovered) use A's pre-drift G-mean")
    for stream in dict.fromkeys(map(stream_of, runs)):
        print(*stream)
        for variant in dict.fromkeys(r["variant"] for r in runs):
            part = [r for r in runs if stream_of(r) == stream and r["variant"] == variant]
            if not part:
                continue
            cells = [f"{m.removeprefix('gmean_')} {spread([r[m] for r in part], d)}" for m, d in METRICS.items()]
            status = [r["recovery_status"] for r in part]
            counts = "/".join(str(status.count(s)) for s in ("recovered", "no_drop", "not_recovered"))
            extra = [f"{k} {np.mean([r[k] for r in part]):.1f}" for k in ("false_alarms", "replacements")]
            print(f"  {variant:<6}", " | ".join([*cells, counts, *extra]))


def print_pairs(runs: list[dict], pairs) -> None:
    print("\nPaired differences per seed; higher/lower = seeds where the first variant is higher/lower")
    for stream, (first, second) in product(dict.fromkeys(map(stream_of, runs)), pairs):
        for metric, digits in METRICS.items():
            p = paired(runs, first, second, stream, metric)
            if p["n"] < 2:
                continue
            cells = " ".join(f"{d:+.{digits}f}" for d in p["differences"])
            print(f"{stream[0]} {stream[1]} {stream[2]} {first}-{second} {metric:<18}"
                  f"{p['mean']:+.{digits}f}+/-{p['std']:.{digits}f} {p['higher']}/{p['lower']} [{cells}]")  # fmt: skip


def print_replacements(rows: list[dict]) -> None:
    print("\nReplacements; delay and change error in minority records")
    keys = ("minority_ratio", "drift", "severity", "variant", "after_drift")
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        group = [r for r in rows if tuple(r[k] for k in keys) == key]
        first = [r for r in group if r["first_hit"]] if key[-1] else group
        errors = [r.get("change_error_minority") for r in first]
        early, late = (sum(e is not None and s * e > 0 for e in errors) for s in (-1, 1))
        print(*key[:-1], "after drift:" if key[-1] else "false alarm:", len(group),
              f"({sum(r['repeat'] > 0 for r in group)} repeats, {sum(r['tied'] for r in group)} tied),",
              f"delay {spread([r.get('delay_minority') for r in first], 0)},",
              f"change error {spread(errors, 1)} (early {early}, late {late}),",
              f"agreement {spread([r['agreement_before'] for r in group], 3)}",
              f"-> {spread([r['agreement_after'] for r in group], 3)}")  # fmt: skip
        for checkpoint in (10, 20, 50):
            cells = [f"{g} {spread([r.get(f'{g}_{checkpoint}') for r in first], 3)}"
                     for g in ("new", "replaced", "survivors")]  # fmt: skip
            print(f"    after {checkpoint} minority: " + ", ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot of the Step 3 variants")
    parser.add_argument("stage", choices=("run", "report"))
    parser.add_argument("settings", nargs="*", default=list(SETTINGS))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.stage == "run":
        run_all(
            [
                (FOLDER, name, ratio, seed, streams_for(name, ratio))
                for ratio, name, seed in product(sorted(ROWS), args.settings, TUNING_SEEDS)
                if streams_for(name, ratio)
            ],
            args.workers,
        )
    report()


if __name__ == "__main__":
    main()
