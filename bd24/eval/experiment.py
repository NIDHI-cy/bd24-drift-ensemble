"""Run variants on identical drift streams and score them.

Every run is saved with its G-mean trace in BD24_DATA, so metrics can be
changed later without running anything again. G-means are measured on fresh
probe records of the current concept, before each batch (see headroom.py).

Primary metric: `gmean_after`, the mean G-mean over the 200 minority records'
worth of rows after the drift. It is a raw level: measuring each variant against
its own pre-drift level would favour variants that start lower.
"""

import copy
import csv
import json
import os
import pickle
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from bd24.core.pipeline import MEMBER_MIX, VARIANTS, Config
from bd24.data.drift import DriftEvent, inject_drift
from bd24.core.metrics import PrequentialMetrics
from bd24.eval.detection import HORIZON, LOSS, NEW_RATIO, STEADY_ROWS
from bd24.eval.headroom import (
    BATCH,
    HOLD,
    ROWS,
    WARMUP,
    WINDOW,
    add_drift,
    affects,
    after_drift,
    run_until_drift,
)
from bd24.eval.recovery import gmean_levels, gmean_lost, recovery_time
from bd24.eval.reference import TrueChangeTrigger
from bd24.runners.local import save_events

DATA = Path(os.environ.get("BD24_DATA", Path.home() / "bd24-data"))
Stream = tuple[float, str, str]  # minority ratio, drift, severity

# Settings under test: the variants, and changes to them that were tried out.
NO_LIMIT = dict(max_lookback=None)
VARIED = dict(member_mix=MEMBER_MIX)
SETTINGS = (
    VARIANTS
    | {f"{v}_nolimit": VARIANTS[v] | NO_LIMIT for v in ("C", "H", "S")}
    # k was compared before the look-back limit existed, against C_nolimit
    | {f"C_k{k}": VARIANTS["C"] | NO_LIMIT | dict(prior_strength=k) for k in (3, 10, 20)}
    | {
        "V1": VARIED | dict(voting="uniform"),
        "V2": VARIED | dict(voting="recall"),
        "V3": VARIED | dict(voting="recall", on_alarm="clear", detector="adwin"),
        "V4": VARIED | dict(voting="recall", on_alarm="replace", detector="adwin"),
    }
)


# Interval and lag of variant E, matched to C on the tuning seeds (bd24.eval.final)
SCHEDULE_FILE = Path("configs/fixed_interval.json")


def settings_for(name: str, ratio: float) -> dict:
    if name != "E":
        return SETTINGS[name]
    schedule = json.loads(SCHEDULE_FILE.read_text())[str(ratio)]
    return SETTINGS[name] | dict(fixed_schedule=(schedule["interval"], schedule["lag"]))


def is_drift(kind: str) -> bool:
    return kind in ("abrupt", "gradual")


def run_task(task: tuple[Path, str, float, int, tuple[tuple[str, str], ...]]) -> None:
    """One variant and seed on several streams, sharing the part before the drift."""
    folder, name, ratio, seed, streams = task
    config = Config(seed=seed, **settings_for(name, ratio))
    records = []
    short = [s for s in streams if s[0] != "none" or ROWS[ratio] == STEADY_ROWS]
    base = run_until_drift(ratio, config, seed) if short else None
    for kind, severity in streams:
        X_new = None
        if is_drift(kind):
            X, drift, X_new = add_drift(base, severity, kind, ratio, seed)
            y = base.y
        elif kind == "imbalance":
            event = DriftEvent(kind, len(base.y) // 2, minority_ratio=NEW_RATIO[ratio])
            X, y, (drift,) = inject_drift(base.X, base.y, [event], seed=seed)
        else:  # no drift: false alarms are rare, so always use a long stream
            if (kind, severity) not in short:
                base = run_until_drift(ratio, config, seed, STEADY_ROWS)
            X, y = base.X, base.y
            drift = DriftEvent("abrupt", len(y) // 2, features=(0, 1))  # position only
        records.append(
            dict(variant=name, minority_ratio=ratio, drift=kind, severity=severity, seed=seed)
            | finish(base, name, X, y, drift, base.X_probe if X_new is None else X_new, kind)
        )
    folder.mkdir(parents=True, exist_ok=True)
    path = result_file(folder, name, ratio, seed)
    path.write_bytes(pickle.dumps(records))
    for r in records:
        about = {k: r[k] for k in ("variant", "minority_ratio", "drift", "severity", "seed")}
        about |= dict(true_start=r["start"] if is_drift(r["drift"]) else None, batch_size=BATCH)
        stream = f"{r['drift']}_{r['severity']}".removesuffix("_-")
        save_events(folder / "events" / path.stem / stream / "events.json", r["events"], **about)


def finish(base, name, X, y, drift, X_new, kind) -> dict:
    """Continue one stream from the drift point."""
    model = copy.deepcopy(base.model)
    if name == "F" and is_drift(kind):
        model.trigger = TrueChangeTrigger([drift])
    predictions, probe = np.full(len(y), -1), np.full(len(y), np.nan)
    predictions[: drift.start] = base.predictions[: drift.start]
    probe[: drift.start] = base.probe[: drift.start]
    probes = (base.X_probe, X_new, base.y_probe)
    probe = after_drift(model, True, X, y, drift, probes, predictions, probe)["probe"]
    minority = np.flatnonzero(y == 1)
    prequential = PrequentialMetrics().update(y[WARMUP:], predictions[WARMUP:])
    return dict(
        prequential=np.append(np.full(WARMUP, np.nan), prequential)[BATCH - 1 :: BATCH],
        rows=len(y), start=drift.start, end=drift.end, probe=probe[::BATCH],  # constant within a batch
        minority_rows=minority, minority_hits=predictions[minority] == 1, events=model.events, batches=model.batches,
    )  # fmt: skip


def result_file(folder: Path, name: str, ratio: float, seed: int) -> Path:
    return folder / f"{name}_{ratio}_{seed}.pkl"


def run_all(tasks: list, workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        # one task at a time, so no worker is left with a queue at the end
        list(pool.map(run_task, tasks, chunksize=1))


def load(folder: Path, names: Iterable[str], seeds: Iterable[int]) -> list[dict]:
    """Saved runs; a variant that was never run is left out, a missing seed is an error."""
    records = []
    for name in names:
        for ratio in ROWS:
            files = [result_file(folder, name, ratio, seed) for seed in seeds]
            if any(f.exists() for f in files):
                # the file name decides: runs made before a setting changed were renamed
                loaded = [r for f in files for r in pickle.loads(f.read_bytes())]
                records += [r | dict(variant=name) for r in loaded]
    return records


def stream_of(record: dict) -> Stream:
    return record["minority_ratio"], record["drift"], record["severity"]


def score_all(records: list[dict]) -> list[dict]:
    """One row of metrics per run. Variant A sets the shared baselines."""
    baselines = {}
    for r in records:
        if r["variant"] == "A":
            before = score(r, float("nan"))["gmean_before"]
            baselines[stream_of(r), r["seed"]] = before
    return [score(r, baselines[stream_of(r), r["seed"]]) for r in records]


def score(record: dict, baseline: float) -> dict:
    ratio, start, minority = record["minority_ratio"], record["start"], record["minority_rows"]
    probe = np.repeat(record["probe"], BATCH)[: record.get("rows")]
    span = round(WINDOW / ratio)
    # an imbalance shift from 0.2% to 1% drops majority rows, so less may be left
    window = min(round(LOSS / ratio), len(probe) - start)
    levels = gmean_levels(probe, start, window, span)
    recovery = recovery_time(
        probe, start, baseline_window=span, threshold=0.95, hold=round(HOLD / ratio),
        baseline=baseline,
    )  # fmt: skip
    recovered = recovery.records is not None
    until = start + (recovery.records or 0)
    events = record["events"]
    alarms = [e for e in events if e["type"] == "alarm" and e["kind"] == "error"]
    done = [e for e in events if e["type"] == "replacement"]
    names = {k: record[k] for k in ("variant", "minority_ratio", "drift", "severity", "seed")}
    hits = [e["row"] for e in alarms if is_hit(record, e["row"])]
    after = (minority >= start) & (minority < start + window)
    if "prequential" in record:
        names |= dict(
            prequential_gmean=float(np.nanmean(record["prequential"])),
            minority_recall=float(record["minority_hits"][minority >= WARMUP].mean()),
            minority_recall_after=float(record["minority_hits"][after].mean()),
            runtime_seconds=sum(b["seconds"] for b in record["batches"]),
        )
    return names | dict(
        affects=affects(record["severity"]),
        gmean_after=levels["after"],
        gmean_before=levels["before"],
        gmean_lowest=levels["lowest"],
        gmean_overall=levels["overall"],
        gmean_lost_vs_a=gmean_lost(probe, start, window, span, baseline=baseline),
        recovery_status=recovery.status,
        recovery_minority=int(((minority >= start) & (minority < until)).sum()) if recovered else None,
        agreement_before=agreement_in(record, start - span, start),
        agreement_after=agreement_in(record, start, start + window),
        detected=bool(hits) if is_drift(record["drift"]) else None,
        delay_rows=hits[0] - start if hits else None,
        delay_minority=int(((minority >= start) & (minority <= hits[0])).sum()) if hits else None,
        error_alarms=len(alarms),
        false_alarms=sum(not is_hit(record, e["row"]) for e in alarms),
        replacements=len(done),
        training_skipped=sum(e["type"] == "training_skipped" for e in events),
    )  # fmt: skip


def agreement_in(record: dict, first: int, last: int) -> float | None:
    """Mean pairwise member agreement over the batches in these rows."""
    values = [b["agreement"] for b in record.get("batches", ()) if first <= b["row"] < last]
    return float(np.mean(values)) if values and not np.isnan(values).all() else None


def is_hit(record: dict, alarm_row: int) -> bool:
    """Whether an alarm counts as detecting the drift, by the rule of Part 1."""
    if not is_drift(record["drift"]):
        return False
    after_end = record["minority_rows"][record["minority_rows"] >= record["end"]]
    limit = after_end[min(HORIZON, len(after_end)) - 1]
    return bool(record["start"] <= alarm_row <= limit)


def replacements(records: list[dict]) -> list[dict]:
    """One row per replacement; `first_hit` marks the first one after a drift."""
    rows = []
    for r in records:
        found = False
        for e in r["events"]:
            if e["type"] != "replacement":
                continue
            hit, start, minority = is_hit(r, e["alarm_row"]), r["start"], r["minority_rows"]
            row = {k: r[k] for k in ("variant", "minority_ratio", "drift", "severity", "seed")}
            row |= dict(
                after_drift=hit, first_hit=hit and not found, repeat=e["repeat"], tied=e["tied"],
                alarm_row=e["alarm_row"], change_row=e["change_row"], effective_row=e["row"],
                minority_available=e["minority_available"],
                agreement_before=e["agreement_before"], agreement_after=e.get("agreement_after"),
            )  # fmt: skip
            if hit:
                found = True
                seen = (minority >= start) & (minority <= e["alarm_row"])
                row["delay_minority"] = int(seen.sum())
                row["change_error_minority"] = signed_minority(minority, start, e["change_row"])
            for checkpoint, scores in e.get("comparison", {}).items():
                for group, values in scores.items():
                    row[f"{group}_{checkpoint}"] = float(np.mean(values)) if values else None
            rows.append(row)
    return rows


def signed_minority(minority_rows: np.ndarray, start: int, row: int) -> int:
    """New minority records thrown away by dating the change at `row`.

    Negative if it is dated too early: the number of old ones kept.
    """
    low, high = sorted((start, row))
    between = (minority_rows >= low) & (minority_rows < high)
    return int(np.sign(row - start)) * int(between.sum())


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the original order."""
    adjusted, highest = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(np.argsort(p_values, kind="stable")):
        highest = max(highest, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = highest
    return adjusted


def paired(rows: list[dict], first: str, second: str, stream: Stream, metric: str) -> dict:
    """Differences first - second on the same seeds, with a 95% t interval.

    Seeds where the metric is undefined for either variant are left out.
    """
    values = {v: {} for v in (first, second)}
    for r in rows:
        if stream_of(r) == stream and r["variant"] in values and r[metric] is not None:
            values[r["variant"]][r["seed"]] = r[metric]
    a, b = values[first], values[second]
    return interval([a[s] - b[s] for s in sorted(set(a) & set(b))])


def interval(differences: list[float]) -> dict:
    """Paired t test on per-seed differences: unadjusted 95% interval and p-value."""
    d = np.array(differences, dtype=float)
    if len(d) < 2:
        return dict(n=len(d), differences=d.tolist())
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    if d.std() == 0:  # the t statistic is undefined
        p = 1.0 if d.mean() == 0 else 0.0
    else:
        p = float(stats.ttest_1samp(d, 0).pvalue)
    return dict(
        n=len(d), mean=float(d.mean()), std=float(d.std(ddof=1)), low=float(d.mean() - half),
        high=float(d.mean() + half), p=p, higher=int((d > 0).sum()), lower=int((d < 0).sum()),
        differences=d.tolist(),
    )  # fmt: skip
