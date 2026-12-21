"""How much is there to gain from replacing members after a drift?

Runs variant A (oversampling + recall voting, no replacement) and a copy that
stops learning at the drift point. If A already recovers within about 30
minority records, detecting the drift can hardly help on that stream.

`python -m bd24.eval.headroom` saves one row per run to results/headroom.csv.

G-mean is measured in two ways:

window  Over the last 50 minority records of the stream and the majority
        records between them. This is what a real system could see, but it is
        noisy and lags by up to 50 minority records.
probe   On 4,000 fresh balanced records of the current concept, before each
        batch. It has neither problem, so it answers the 30-record question.
        It is only possible on synthetic data and never reaches the model.
"""

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from bd24.core.pipeline import METHODS, Config, Pipeline
from bd24.data.drift import DriftEvent, apply_concept, inject_drift
from bd24.data.synthetic import make_stream
from bd24.eval.recovery import Recovery, recovery_time

BATCH = 1000
WARMUP = 5 * BATCH
WINDOW = 50  # minority records
HOLD = 20  # minority records that G-mean must stay recovered
ROWS = {0.01: 60_000, 0.002: 300_000}  # 600 minority records either way
# The buffer of old minority rows is only used by batches that have none. Those
# are common at 0.2% but almost never happen at 1%, so only 0.2% is run twice.
CAPACITIES = {0.01: (100,), 0.002: (100, 10)}
KINDS = ("abrupt", "gradual")
GRADUAL = 100  # length of a gradual transition, in minority records

# Minority-only drift: the majority is the same noise in every column, so swapping
# features k and 9-k only flips their sign in the minority mean. Levels are
# defined by the cosine between the old and new class direction, not by results.
SEVERITIES = {
    "mild": (2, 7),  # cosine 0.70
    "medium": (0, 9),  # cosine 0.02
    "severe": (0, 9, 1, 8, 2, 7, 3, 6, 4, 5),  # cosine -0.88
}


# Both-class drift: every record also moves by 1.0 along the old minority direction,
# a third of the distance between the classes. Fixed before seeing any results.
_DIRECTION = np.linspace(1, -1, 10)
BOTH_SHIFT = tuple(_DIRECTION / np.linalg.norm(_DIRECTION))
CONCEPTS = {name: dict(features=f) for name, f in SEVERITIES.items()}
CONCEPTS["both"] = dict(features=SEVERITIES["medium"], shift=BOTH_SHIFT)


def affects(severity: str) -> str:
    """Which classes a drift moves, as used in all logs and result files."""
    return {"both": "both_classes", "-": "none"}.get(severity, "minority_only")


def concept_cosine(features: tuple[int, ...]) -> float:
    old = np.linspace(1, -1, 10)[None, :]
    new = old.copy()
    apply_concept(new, DriftEvent("abrupt", 0, features=features))
    return float((old * new).sum() / (old**2).sum())


def windowed_gmean(y: np.ndarray, predictions: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """G-mean after each record, from the oldest of the last `window` minority
    records onwards; NaN until there are that many."""
    minority = np.flatnonzero(y == 1)
    seen = np.cumsum(y == 1)
    hits = np.stack([np.cumsum((y == c) & (predictions == c)) for c in (0, 1)])
    hits = np.pad(hits, ((0, 0), (1, 0)))  # hits[c, i] = hits before row i

    trace = np.full(len(y), np.nan)
    rows = np.flatnonzero(seen >= window)
    start = minority[seen[rows] - window]
    n_majority = rows + 1 - start - window
    with np.errstate(invalid="ignore"):  # 0/0 if no majority record in between
        recall_0 = (hits[0, rows + 1] - hits[0, start]) / n_majority
    recall_1 = (hits[1, rows + 1] - hits[1, start]) / window
    trace[rows] = np.sqrt(recall_0 * recall_1)
    return trace


def probe_gmean(pipeline: Pipeline, old: np.ndarray, new: np.ndarray, y: np.ndarray, share: float):
    """G-mean on a mix of concepts, with `share` of the records from the new one."""
    recalls = np.zeros(2)
    for X, weight in ((old, 1 - share), (new, share)):
        if weight > 0:
            hit = pipeline.predict(X) == y
            recalls += weight * np.array([hit[y == c].mean() for c in (0, 1)])
    return float(np.sqrt(recalls.prod()))


@dataclass
class Base:
    """A stream before any drift, and a pipeline run up to the drift point."""

    X: np.ndarray
    y: np.ndarray
    X_probe: np.ndarray
    y_probe: np.ndarray
    model: Pipeline
    predictions: np.ndarray
    probe: np.ndarray


def run_until_drift(ratio: float, config: Config, seed: int, rows: int | None = None) -> Base:
    n = rows or ROWS[ratio]
    shape = dict(n_features=30, n_informative=10, separation=1.5)
    X, y = make_stream(n, minority_ratio=ratio, seed=seed, **shape)
    X_probe, y_probe = make_stream(4000, minority_ratio=0.5, seed=seed + 10_000, **shape)

    model = Pipeline(config)
    predictions, probe = np.full(n, -1), np.full(n, np.nan)
    for i in range(0, n // 2, BATCH):
        batch = slice(i, i + BATCH)
        if i < WARMUP:
            model.warm_up(X[batch], y[batch])
            continue
        probe[batch] = probe_gmean(model, X_probe, X_probe, y_probe, 0)
        predictions[batch] = model.process(X[batch], y[batch]).predictions
    return Base(X, y, X_probe, y_probe, model, predictions, probe)


def add_drift(base: Base, severity: str, kind: str, ratio: float, seed: int):
    """Return the drifted X, the logged drift and the probe under the new concept."""
    n = len(base.y)
    end = n // 2 + round(GRADUAL / ratio) if kind == "gradual" else None
    event = DriftEvent(kind, n // 2, end, **CONCEPTS[severity])
    X, _, (drift,) = inject_drift(base.X, base.y, [event], seed=seed)
    X_new = base.X_probe.copy()
    apply_concept(X_new, DriftEvent("abrupt", 0, **CONCEPTS[severity]))
    return X, drift, X_new


def run_stream(task: tuple[float, int, int]) -> list[dict]:
    """Every drift on one base stream; the part before the drift is run once."""
    ratio, capacity, seed = task
    config = Config(seed=seed, recent_capacity=capacity, **METHODS["recall_voting"])
    base = run_until_drift(ratio, config, seed)
    y = base.y
    rows = []
    for severity, kind in product(SEVERITIES, KINDS):
        X, drift, X_new = add_drift(base, severity, kind, ratio, seed)
        for name in ("A", "frozen"):
            traces = after_drift(
                copy.deepcopy(base.model), name == "A", X, y, drift,
                (base.X_probe, X_new, base.y_probe), base.predictions.copy(), base.probe.copy(),
            )  # fmt: skip
            row = dict(affects=affects(severity), severity=severity, drift=kind, minority_ratio=ratio)
            row.update(recent_capacity=capacity, model=name, seed=seed)
            for measure, trace in traces.items():
                row.update(summarise(measure, trace, y, drift.start, ratio))
            rows.append(row)
    return rows


def after_drift(model, learns, X, y, drift, probes, predictions, probe) -> dict[str, np.ndarray]:
    """Continue from the drift point; return both G-mean traces for the stream.

    `predictions` and `probe` hold the part before the drift and are filled in.
    """
    X_old, X_new, y_probe = probes
    length = max(drift.end - drift.start, 1)
    for i in range(drift.start, len(y), BATCH):
        batch = slice(i, i + BATCH)
        # share of new-concept records in this batch
        share = float(np.clip((i + BATCH / 2 - drift.start) / length, 0, 1))
        probe[batch] = probe_gmean(model, X_old, X_new, y_probe, share)
        if learns:
            predictions[batch] = model.process(X[batch], y[batch]).predictions
        else:
            predictions[batch] = model.predict(X[batch])
    window = np.full(len(y), np.nan)
    window[WARMUP:] = windowed_gmean(y[WARMUP:], predictions[WARMUP:])
    return {"window": window, "probe": probe}


def summarise(measure: str, trace: np.ndarray, y: np.ndarray, start: int, ratio: float) -> dict:
    """G-mean before, at its lowest and at the end, plus recovery time."""
    span = round(WINDOW / ratio)
    recovery = recovery_time(
        trace, start, baseline_window=span, threshold=0.95, hold=round(HOLD / ratio)
    )
    return {
        f"{measure}_before": np.nanmean(trace[start - span : start]),
        f"{measure}_lowest": np.nanmin(trace[start:]),
        f"{measure}_after": np.nanmean(trace[-span:]),
        f"{measure}_status": recovery.status,
        f"{measure}_recovery_rows": recovery.records,
        f"{measure}_recovery_minority": minority_until(y, start, recovery),
    }


def minority_until(y: np.ndarray, start: int, recovery: Recovery) -> int | None:
    if recovery.records is None:
        return None
    return int((y[start : start + recovery.records] == 1).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description="Headroom for replacement on variant A")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("results/headroom.csv"))
    args = parser.parse_args()

    print("cosine:", {k: round(concept_cosine(f), 2) for k, f in SEVERITIES.items()})
    # longest streams first, so no worker is left with one at the end
    streams = [(ratio, capacity) for ratio in sorted(ROWS) for capacity in CAPACITIES[ratio]]
    tasks = [(*stream, seed) for stream in streams for seed in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for result in pool.map(run_stream, tasks, chunksize=1) for row in result]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    for measure in ("window", "probe"):
        print(f"\n{measure} G-mean (mean +/- std over seeds; recovery over seeds that recovered)")
        print(
            f"{'severity':<9}{'drift':<9}{'ratio':<7}{'buffer':<7}{'model':<8}{'before':<16}{'lowest':<16}"
            f"{'after':<16}{'recovery rows':<17}{'in minority':<14}recovered/no drop/not"
        )
        names = ("minority_ratio", "recent_capacity", "severity", "drift", "model")
        for key in dict.fromkeys(tuple(r[k] for k in names) for r in rows):
            ratio, capacity, severity, kind, model = key
            group = [r for r in rows if tuple(r[k] for k in names) == key]
            status = [r[f"{measure}_status"] for r in group]
            cells = [spread(group, f"{measure}_{k}", 3) for k in ("before", "lowest", "after")]
            done = [r for r in group if r[f"{measure}_status"] == "recovered"]
            counts = "/".join(str(status.count(s)) for s in ("recovered", "no_drop", "not_recovered"))
            print(
                f"{severity:<9}{kind:<9}{ratio:<7}{capacity:<7}{model:<8}"
                + "".join(f"{c:<16}" for c in cells)
                + f"{spread(done, f'{measure}_recovery_rows', 0):<17}"
                + f"{spread(done, f'{measure}_recovery_minority', 0):<14}{counts}"
            )


def spread(rows: list[dict], key: str, digits: int) -> str:
    values = [r[key] for r in rows]
    if not values:
        return "-"
    std = np.std(values, ddof=1) if len(values) > 1 else 0
    return f"{np.mean(values):.{digits}f} +/- {std:.{digits}f}"


if __name__ == "__main__":
    main()
