"""Part 0 check: random feature subsets on vs off, on 30-feature streams.

`python -m bd24.eval.subsets` prints mean and std over seeds and saves one row
per run to results/part0_subsets.csv.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from bd24.core.pipeline import METHODS, SINGLE_SGD, Config
from bd24.data.drift import DriftEvent, inject_drift
from bd24.data.synthetic import make_stream
from bd24.runners.local import run

ROWS = 60_000
STREAMS = ("no_drift", "abrupt")
FRACTIONS = {"on": 0.6, "off": 1.0}
ALL_METHODS = {**METHODS, "single_sgd": SINGLE_SGD}
# Alternate strong positive and negative features, so rotating them by one
# place really breaks the old concept instead of shifting it slightly.
DRIFT_FEATURES = (0, 9, 1, 8, 2, 7, 3, 6, 4, 5)


def build_stream(kind: str, seed: int):
    # Separation 1.5 over 10 informative features gives about the same class
    # distance as the default stream (2.0 over 4).
    X, y = make_stream(
        ROWS, n_features=30, n_informative=10, minority_ratio=0.01, separation=1.5, seed=seed
    )
    if kind == "abrupt":
        X, y, _ = inject_drift(X, y, [DriftEvent("abrupt", ROWS // 2, features=DRIFT_FEATURES)])
    return X, y


def run_one(task: tuple[str, str, int]) -> list[dict]:
    """Every method on one stream, with subsets on or off."""
    kind, subsets, seed = task
    X, y = build_stream(kind, seed)
    results = {
        method: run(X, y, Config(seed=seed, feature_fraction=FRACTIONS[subsets], **settings))
        for method, settings in ALL_METHODS.items()
    }
    uniform = results["random_oversampling"].predictions
    minority = (y == 1) & (uniform >= 0)  # scored minority records
    return [
        dict(
            stream=kind,
            subsets=subsets,
            method=method,
            seed=seed,
            gmean=np.nanmean(r.gmean),
            minority_recall=(r.predictions[minority] == 1).mean(),
            agreement=r.agreement.mean(),
            differs_from_uniform=int((r.predictions != uniform).sum()),
        )
        for method, r in results.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare feature subsets on vs off")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/part0_subsets.csv"))
    args = parser.parse_args()

    tasks = list(product(STREAMS, FRACTIONS, range(args.seeds)))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for rows in pool.map(run_one, tasks) for row in rows]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'stream':<10}{'method':<21}{'subsets':<9}{'G-mean':<16}{'min. recall':<16}{'agreement':<11}changed vs uniform")
    for kind, method, subsets in product(STREAMS, ALL_METHODS, FRACTIONS):
        group = [r for r in rows if (r["stream"], r["method"], r["subsets"]) == (kind, method, subsets)]
        cells = []
        for metric in ("gmean", "minority_recall"):
            values = [r[metric] for r in group]
            cells.append(f"{np.mean(values):.3f} +/- {np.std(values, ddof=1):.3f}")
        agreement = np.mean([r["agreement"] for r in group])
        changed = np.mean([r["differs_from_uniform"] for r in group])
        print(f"{kind:<10}{method:<21}{subsets:<9}{cells[0]:<16}{cells[1]:<16}{agreement:<11.4f}{changed:.0f}")


if __name__ == "__main__":
    main()
