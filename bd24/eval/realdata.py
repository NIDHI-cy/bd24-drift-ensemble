"""Step 4 runs on the real datasets.

    python -m bd24.eval.realdata pilot              # replay seed 0, every stream and variant
    python -m bd24.eval.realdata report pilot
    python -m bd24.eval.realdata full --confirm     # replay seeds 100-114, once; resumable
    python -m bd24.eval.realdata report full

Each replay is built once: rows chosen, features prepared on its warm-up, drift
injected, then saved so every variant reads identical rows. Scores are computed
from the saved predictions (`score_run`), so methods and baselines are scored
by the same code. Positive class: attack or fraud.
"""

import argparse
import datetime
import json
import multiprocessing
import os
import pickle
import platform
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from bd24.baselines.batch import run_batch
from bd24.baselines.kdtree import KDTreeBaseline
from bd24.core.pipeline import Config
from bd24.data.datasets import credit_drift_row, first_appearance, load_cicids2017, load_creditcard, thin_attacks
from bd24.data.drift import DriftEvent, apply_concept
from bd24.data.prepare import Preparer
from bd24.eval.experiment import DATA, SETTINGS, settings_for
from bd24.runners.local import run

BATCH = 1_000
CIC_WARMUP_END = 458_000  # row of the full ordered stream: end of the batch with the last FTP-Patator flow
CREDIT_WARMUP = 0.20
SKIP_MAX, KEEP = 0.10, 0.90  # replays skip up to 10% at the start and keep 90% of the rest
DRIFT_FEATURES = 4  # injected drift rotates the 4 features that best separate the classes in the warm-up
WINDOW = 100  # positives after a change point (fewer if the block is smaller)
ROLLING = 50  # positives in the rolling window for recovery
RECOVERED = 0.95  # share of the pre-drift G-mean

METHODS = ("N", "A", "A10", "B", "C", "D", "E", "H", "S")
BASELINES = {  # name: (classifier, retrain every this many batches, None = frozen)
    "KF": ("forest", None), "KF50": ("forest", 50), "KF200": ("forest", 200),
    "KK": ("kdtree", None), "KK50": ("kdtree", 50),
}  # fmt: skip
STREAMS = ("credit_control", "credit_drift", "cic_natural", "cic_thinned", "cic_thinned_drift")
CONTROL = {"credit_drift": "credit_control", "cic_thinned_drift": "cic_thinned"}
# Variant E needs a fixed schedule; it was matched to C on synthetic streams at 1% and 0.2%.
SCHEDULE_RATIO = {"cic_natural": 0.01}  # all other streams: 0.002, the closest rate

FULL_SEEDS = tuple(range(100, 115))
# KF200 ran only for the retraining rule (it failed). KK50 was dropped for runtime
# after the pilot, before any final result existed (docs/STEP4_ANALYSIS_PLAN.md).
FULL_DROPPED = ("KF200", "KK50")
# Full-run order: datasets in turn; within one, these variants first, then the rest.
DATASETS = {"credit": ("credit_control", "credit_drift"), "cic_natural": ("cic_natural",),
            "cic_thinned": ("cic_thinned", "cic_thinned_drift")}  # fmt: skip
PRIORITY = (("N", "A", "C", "H", "S"), ("KF", "KF50"))


def variants_for(stream: str, full: bool = False) -> tuple[str, ...]:
    """Retrained baselines are left out of the small injected CIC-IDS2017 run;
    the 200-batch schedule runs only to check the retraining rule (pilot)."""
    base = (*METHODS, "KF", "KF50", "KK", "KK50")
    if stream == "cic_thinned_drift":
        out = (*METHODS, "KF", "KK")
    elif stream in ("cic_natural", "cic_thinned"):
        out = (*base, "KF200")
    else:
        out = base
    return tuple(v for v in out if v not in FULL_DROPPED) if full else out


def save_atomic(path: Path, write) -> None:
    """Write to a temporary file, then rename: a file under its final name is
    always complete, so an interrupted run leaves nothing that looks finished."""
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def replay_mask(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, 41])
    skip = int(rng.uniform(0, SKIP_MAX) * n)
    keep = rng.random(n) < KEEP
    keep[:skip] = False
    return keep


def top_features(X: np.ndarray, y: np.ndarray, k: int) -> tuple[int, ...]:
    gap = np.abs(X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0))
    return tuple(int(i) for i in np.argsort(-gap, kind="stable")[:k])


def build_stream(name: str, seed: int, folder: Path) -> dict:
    """Save the prepared features (.npy) and everything needed for scoring (.pkl)."""
    if name.startswith("credit"):
        data = load_creditcard()
        keep = replay_mask(len(data.y), seed)
        warm = int(round(CREDIT_WARMUP * keep.sum() / BATCH)) * BATCH
        prep = Preparer(("Amount",))
    else:
        data = load_cicids2017()
        keep = replay_mask(len(data.y), seed)
        if "thinned" in name:
            keep &= thin_attacks(data, seed)[0]
        warm = -(-int(keep[:CIC_WARMUP_END].sum()) // BATCH) * BATCH
        prep = Preparer("all")
    raw, y, kind = data.X[keep].reset_index(drop=True), data.y[keep], data.kind[keep].to_numpy()
    first = first_appearance(raw, y)
    prep.fit(raw[:warm])
    X, replaced = prep.transform(raw)
    drift_row = credit_drift_row(y, warm)
    features, cosine = top_features(X[:warm], y[:warm], DRIFT_FEATURES), None
    gap = X[:warm][y[:warm] == 1].mean(axis=0) - X[:warm][y[:warm] == 0].mean(axis=0)
    rotated = gap.copy()
    rotated[list(features)] = gap[list(np.roll(features, -1))]
    cosine = float(gap @ rotated / (gap @ gap))
    if name.endswith("_drift"):
        apply_concept(X, DriftEvent("abrupt", drift_row, features=features))
    names = sorted(set(kind) - {""})
    first_rows = {k: int(np.argmax(kind == k)) for k in names}
    meta = dict(
        stream=name, seed=seed, rows=len(y), warmup=warm, y=y.astype(np.int8), first=first,
        kind_names=names, kind=np.searchsorted([""] + names, kind).astype(np.int16),
        change_points=dict(sorted(first_rows.items(), key=lambda kv: kv[1])),
        drift_row=drift_row, injected=name.endswith("_drift"), drift_features=features, cosine=cosine,
        replaced=replaced, dropped=prep.dropped_, n_features=X.shape[1],
        kept_per_type={k: int((kind == k).sum()) for k in names},
    )  # fmt: skip
    (folder / "streams").mkdir(parents=True, exist_ok=True)
    save_atomic(folder / "streams" / f"{name}_{seed}_X.npy", lambda f: np.save(f, X))
    save_atomic(folder / "streams" / f"{name}_{seed}.pkl", lambda f: pickle.dump(meta, f))  # last: marks it built
    return meta


def load_meta(folder: Path, stream: str, seed: int) -> dict:
    with open(folder / "streams" / f"{stream}_{seed}.pkl", "rb") as f:
        return pickle.load(f)


def peak_memory_gb() -> float | None:
    """Peak memory of this process so far (each task runs in a fresh process)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]  # fmt: skip

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return counters.PeakWorkingSetSize / 1e9
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # kilobytes on Linux


def finished(path: Path) -> bool:
    """A run is done only if its record exists and holds no error. An errored run
    is run again when its stage is resumed, and its record is overwritten."""
    if not path.exists():
        return False
    with open(path, "rb") as f:
        return pickle.load(f).get("error") is None


def run_task(task: tuple[Path, str, str, int]) -> str:
    """One variant on one replay; the result is saved, errors are recorded."""
    folder, stream, variant, seed = task
    out = folder / "runs" / f"{stream}_{variant}_{seed}.pkl"
    if finished(out):
        return f"{out.name}: exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = load_meta(folder, stream, seed)
    X = np.load(folder / "streams" / f"{stream}_{seed}_X.npy", mmap_mode="r")
    y, warm = meta["y"].astype(np.int64), meta["warmup"]
    record = dict(stream=stream, variant=variant, seed=seed, error=None)
    try:
        start = time.perf_counter()
        if variant in METHODS:
            config = Config(seed=seed, **settings_for(variant, SCHEDULE_RATIO.get(stream, 0.002)))
            result = run(np.asarray(X), y, config, batch_size=BATCH, warmup_batches=warm // BATCH)
            total = time.perf_counter() - start
            batch_seconds = np.asarray(result.seconds, dtype=float)
            alarms = [e["row"] for e in result.events if e["type"] == "alarm"]
            replacements = [e["row"] for e in result.events if e["type"] == "replacement"]
            busy = np.unique([(r - warm) // BATCH for r in replacements]).astype(int)
            busy = busy[(busy >= 0) & (busy < len(batch_seconds))]
            record |= dict(predictions=result.predictions.astype(np.int8), alarms=alarms,
                           replacements=replacements, retrain_seconds=float(batch_seconds[busy].sum()),
                           initial_seconds=total - float(batch_seconds.sum()))  # fmt: skip
        else:
            classifier, every = BASELINES[variant]
            result = run_batch(X, y, lambda: KDTreeBaseline(classifier, seed=seed), warm, BATCH, retrain_every=every)
            total = time.perf_counter() - start
            batch_seconds = result.predict_seconds.copy()
            for (_, end), seconds in zip(result.trainings[1:], result.fit_seconds[1:]):
                batch_seconds[(end - warm) // BATCH] += seconds  # retraining delays that batch
            record |= dict(predictions=result.predictions.astype(np.int8), alarms=[], replacements=[],
                           retrain_seconds=float(sum(result.fit_seconds[1:])),
                           initial_seconds=float(result.fit_seconds[0]), trainings=result.trainings)  # fmt: skip
        record |= dict(total_seconds=total, batch_seconds=batch_seconds)
    except Exception:  # recorded and reported, never hidden
        record["error"] = traceback.format_exc()
    record |= dict(machine=platform.processor(), cores=os.cpu_count(), threads=os.environ.get("OMP_NUM_THREADS"),
                   workers=os.environ.get("BD24_WORKERS"), peak_memory_gb=peak_memory_gb())
    save_atomic(out, lambda f: pickle.dump(record, f))
    status = "ERROR" if record["error"] else f"{record['total_seconds']:.0f}s"
    return f"{out.name}: {status}"


# ---------------------------------------------------------------- scoring


def rates(p: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """Recall of positives, false-positive rate of negatives and G-mean on `mask`."""
    pos, neg = mask & (y == 1), mask & (y == 0)
    recall = float((p[pos] == 1).mean()) if pos.any() else np.nan
    fpr = float((p[neg] == 1).mean()) if neg.any() else np.nan
    return dict(recall=recall, fpr=fpr, gmean=float(np.sqrt(recall * (1 - fpr))))


def alerts(p: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """False alerts: precision of the positive predictions, counts, and false
    positives per true positive. Undefined (NaN) without any positive prediction
    or any true positive."""
    tp = int(((p == 1) & (y == 1) & mask).sum())
    fp = int(((p == 1) & (y == 0) & mask).sum())
    return dict(precision=tp / (tp + fp) if tp + fp else np.nan, true_positives=tp, false_positives=fp,
                fp_per_tp=fp / tp if tp else np.nan)  # fmt: skip


def span_gmean(p, y, lo: int, hi: int) -> float:
    mask = np.zeros(len(y), bool)
    mask[lo:hi] = True
    return rates(p, y, mask)["gmean"]


def drift_scores(p, y, drift: int, warm: int) -> dict:
    """G-mean over the 100 positives before and after the drift, after it to the
    end, and recovery: positives after the drift until the G-mean over the last 50
    positives (and the negatives among them) is back at 95% of the level before,
    having fallen below it."""
    positives = np.flatnonzero(y == 1)
    before, after = positives[(positives >= warm) & (positives < drift)], positives[positives >= drift]
    lo = before[-WINDOW] if len(before) >= WINDOW else warm
    hi = after[WINDOW - 1] + 1 if len(after) >= WINDOW else len(y)
    out = dict(gmean_before=span_gmean(p, y, lo, drift), gmean_after=span_gmean(p, y, drift, hi),
               gmean_rest=span_gmean(p, y, drift, len(y)), positives_before=len(before), positives_after=len(after))  # fmt: skip
    hits = np.concatenate([[0], np.cumsum(p[after] == 1)])
    neg_ok = np.concatenate([[0], np.cumsum((p == 0) & (y == 0))])
    neg = np.concatenate([[0], np.cumsum(y == 0)])
    level, status, recovery = RECOVERED * out["gmean_before"], "no drop", np.nan
    dropped = False
    for j in range(ROLLING, len(after) + 1):
        a, b = after[j - ROLLING], after[j - 1] + 1
        g = np.sqrt((hits[j] - hits[j - ROLLING]) / ROLLING * (neg_ok[b] - neg_ok[a]) / max(1, neg[b] - neg[a]))
        if g < level:
            dropped, status = True, "not recovered"
        elif dropped:
            status, recovery = "recovered", j
            break
    return out | dict(recovery_status=status, recovery_positives=recovery)


def block_scores(p, y, kind, names, warm: int) -> dict:
    """Per attack type with scored flows: recall over all its scored flows, and the
    G-mean over its first 100 flows (with the benign rows among them)."""
    out = {}
    for code, name in enumerate(names, start=1):
        rows = np.flatnonzero((kind == code) & (np.arange(len(y)) >= warm))
        if len(rows) == 0:
            continue
        window = rows[: min(WINDOW, len(rows))]
        lo, hi = window[0], window[-1] + 1
        benign = np.flatnonzero(y[lo:hi] == 0) + lo
        recall = float((p[window] == 1).mean())
        spec = float((p[benign] == 0).mean()) if len(benign) else np.nan
        out[name] = dict(recall=float((p[rows] == 1).mean()), flows=len(rows), first_row=int(rows[0]),
                         window_end=int(hi), window_gmean=float(np.sqrt(recall * spec)) if len(benign) else recall)  # fmt: skip
    return out


def benign_stretches(y, warm: int) -> np.ndarray:
    """Scored rows in batches without any attack."""
    mask = np.zeros(len(y), bool)
    for start in range(warm, len(y), BATCH):
        if not y[start : start + BATCH].any():
            mask[start : start + BATCH] = True
    return mask


def ratio_alarm_rows(y: np.ndarray, warm: int) -> list[int]:
    """Rows of the class-ratio alarms of any run with a detector on this replay.

    The ratio detector sees only the labels of the scored rows, one by one, so its
    alarms are the same for every variant and can be recomputed without a rerun.
    Cached in BD24_DATA/ratio_alarms, keyed by the labels and the warm-up."""
    from bd24.core.detectors import RatioDetector
    import hashlib

    y = np.ascontiguousarray(y, dtype=np.int64)
    path = DATA / "ratio_alarms" / f"{hashlib.sha1(y.tobytes()).hexdigest()[:20]}_{warm}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = [a.row for a in RatioDetector(1).update(np.arange(warm, len(y)), y[warm:])]
    path.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(path, lambda f: f.write(json.dumps(rows).encode()))
    return rows


def split_alarms(record: dict, y: np.ndarray, warm: int) -> tuple[list[int], list[int]]:
    """(drift alarm rows, class-ratio alarm rows) of a run.

    Runs record both kinds as "alarm" events. Only drift (error) alarms clear rows or
    replace members; ratio alarms are only logged. Every recomputed ratio alarm must
    be among the recorded alarms, except in the last rows whose labels never reached
    a delayed run (follow-up F2)."""
    method = record.get("method") or record["variant"]
    if not (method in SETTINGS and SETTINGS[method].get("detector")):
        return list(record["alarms"]), []  # no ratio detector: fixed-schedule alarms (E) or none
    left = {}
    for row in record["alarms"]:
        left[row] = left.get(row, 0) + 1
    ratio = []
    unlabelled_from = len(y) - record.get("delay", 0) - BATCH
    for row in ratio_alarm_rows(y, warm):
        if left.get(row):
            left[row] -= 1
            ratio.append(row)
        elif row < unlabelled_from:
            raise ValueError(f"ratio alarm at row {row} missing from {record['stream']} {record['variant']} {record['seed']}")
    drift = sorted(row for row, n in left.items() for _ in range(n))
    return drift, ratio


def score_run(meta: dict, record: dict) -> dict:
    y, p, warm = meta["y"].astype(int), record["predictions"].astype(int), meta["warmup"]
    scored = np.arange(len(y)) >= warm
    row = dict(stream=meta["stream"], variant=record["variant"], seed=meta["seed"])
    if record["error"]:
        return row | dict(error=record["error"].strip().splitlines()[-1])
    whole = rates(p, y, scored)
    row |= dict(prequential_gmean=whole["gmean"], positive_recall=whole["recall"], fpr=whole["fpr"])
    row |= alerts(p, y, scored)
    if meta["stream"].startswith("cic"):
        blocks = block_scores(p, y, meta["kind"], meta["kind_names"], warm)
        row["post_drift_gmean"] = float(np.mean([b["window_gmean"] for b in blocks.values()]))
        row["fpr_benign_stretches"] = rates(p, y, scored & benign_stretches(y, warm))["fpr"]
        first = rates(p, y, scored & meta["first"])
        row |= {f"first_{k}": v for k, v in first.items()}
        row |= {f"recall[{k}]": b["recall"] for k, b in blocks.items()}
    drift_alarms, ratio_alarms = split_alarms(record, y, warm)
    if meta["stream"].startswith("cic"):
        alarms = np.asarray(drift_alarms)
        found = [((alarms >= b["first_row"]) & (alarms < b["window_end"])).any() for b in blocks.values()]
        row["blocks_with_drift_alarm"] = f"{sum(found)}/{len(found)}"
    if meta["stream"] in CONTROL or meta["stream"] in CONTROL.values():
        row |= drift_scores(p, y, meta["drift_row"], warm)
    seconds = record["batch_seconds"]
    row |= dict(drift_alarms=len(drift_alarms), ratio_alarms=len(ratio_alarms), replacements=len(record["replacements"]),
                total_seconds=record["total_seconds"], initial_seconds=record["initial_seconds"],
                retrain_seconds=record["retrain_seconds"], rows_per_second=int(scored.sum()) / record["total_seconds"],
                ms_per_batch=1000 * float(seconds.mean()), ms_per_batch_p95=1000 * float(np.percentile(seconds, 95)),
                peak_memory_gb=record.get("peak_memory_gb"), workers=record.get("workers"))  # fmt: skip
    return row


# ---------------------------------------------------------------- stages


def tasks_for(folder: Path, seeds) -> list:
    cost = lambda t: (t[2] in ("KF50", "KF200", "KK50"), t[1].startswith("cic"))  # noqa: E731
    tasks = [(folder, s, v, seed) for seed in seeds for s in STREAMS for v in variants_for(s)]
    return sorted(tasks, key=cost, reverse=True)  # longest first


def full_tasks(folder: Path, seeds) -> list:
    """Credit card, then CIC natural, then CIC thinned (with its injected run).
    Within a dataset: N, A, C, H, S, then KF and KF50, then the rest; each
    variant over all replays before the next."""
    def rank(v):
        return next((i for i, group in enumerate(PRIORITY) if v in group), len(PRIORITY))
    out = []
    for streams in DATASETS.values():
        tasks = [(folder, s, v, seed) for s in streams for v in variants_for(s, full=True) for seed in seeds]
        out += sorted(tasks, key=lambda t: (rank(t[2]), METHODS.index(t[2]) if t[2] in METHODS else 99 + list(BASELINES).index(t[2]), t[3], streams.index(t[1])))  # fmt: skip
    return out


def build_all(folder: Path, seeds, workers: int, streams=STREAMS) -> None:
    jobs = [(s, seed) for seed in seeds for s in streams if not (folder / "streams" / f"{s}_{seed}.pkl").exists()]
    with ProcessPoolExecutor(max(1, min(workers, len(jobs)))) as pool:
        for meta in pool.map(build_stream, *zip(*jobs), [folder] * len(jobs)) if jobs else []:
            print(f"built {meta['stream']} seed {meta['seed']}: {meta['rows']:,} rows, warm-up {meta['warmup']:,}", flush=True)


def run_all(folder: Path, seeds, workers: int, tasks=None, expected=None) -> None:
    """A fresh process per task, so its peak memory is its own. Finished tasks
    (a complete result file) are skipped; partly done ones start again.
    `expected` (seconds per stream and variant, from the pilot) gives the
    estimated time remaining, scaled by how fast the finished tasks actually ran."""
    os.environ["BD24_WORKERS"] = str(workers)
    tasks = tasks_for(folder, seeds) if tasks is None else tasks
    todo = [t for t in tasks if not finished(folder / "runs" / f"{t[1]}_{t[2]}_{t[3]}.pkl")]
    for stale in (folder / "runs").glob("*.part") if (folder / "runs").exists() else []:
        stale.unlink()  # left by an interrupted task, which runs again
    expect = lambda t: (expected or {}).get((t[1], t[2]), 60.0)  # noqa: E731
    log = folder / "progress.log"
    begin, done_expected = time.time(), 0.0
    remaining = sum(map(expect, todo))
    progress(log, f"start: {len(tasks) - len(todo)} of {len(tasks)} finished before, {len(todo)} to run on {workers} workers")
    with multiprocessing.Pool(workers, maxtasksperchild=1) as pool:  # started in order, logged as they end
        for i, (task, message) in enumerate(pool.imap_unordered(run_one, todo), start=1):
            done_expected += expect(task)
            remaining -= expect(task)
            speed = (time.time() - begin) / done_expected  # actual seconds per expected second, both workers busy
            eta = datetime.timedelta(seconds=round(remaining * speed))
            progress(log, f"{i}/{len(todo)} {message} | elapsed {datetime.timedelta(seconds=round(time.time() - begin))}, about {eta} left")


def run_one(task):
    return task, run_task(task)


def progress(log: Path, message: str) -> None:
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def pilot_seconds(path="results/step4_pilot_runs.csv") -> dict:
    runs = pd.read_csv(path)
    return {(r.stream, r.variant): float(r.total_seconds) for r in runs.itertuples() if r.total_seconds == r.total_seconds}


def git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def record_provenance(folder: Path) -> dict:
    """The full run belongs to one commit: refuse to continue it on another."""
    from importlib.metadata import version

    path, commit = folder / "about.json", git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no", "bd24"):
        raise SystemExit("bd24 has uncommitted changes: commit before the full run")
    if path.exists():
        about = json.loads(path.read_text())
        if about["commit"] != commit:
            raise SystemExit(f"{folder} belongs to commit {about['commit']}, not {commit}: settings may not change mid-run")
        return about
    about = dict(commit=commit, tags=git("tag", "--points-at", "HEAD").split(), seeds=list(FULL_SEEDS),
                 python=platform.python_version(), platform=platform.platform(), machine=platform.processor(),
                 cores=os.cpu_count(), packages={p: version(p) for p in ("numpy", "scipy", "scikit-learn", "river", "pandas")})  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(about, indent=2))
    return about


def run_full(folder: Path, workers: int) -> None:
    about = record_provenance(folder)
    progress(folder / "progress.log", f"full run at commit {about['commit']} {about['tags']}, seeds {FULL_SEEDS[0]}-{FULL_SEEDS[-1]}")
    expected, tasks = pilot_seconds(), full_tasks(folder, FULL_SEEDS)
    for name, streams in DATASETS.items():
        build_all(folder, FULL_SEEDS, workers, streams)
        progress(folder / "progress.log", f"{name}: streams built")
        run_all(folder, FULL_SEEDS, workers, [t for t in tasks if t[1] in streams], expected)
    progress(folder / "progress.log", "full run finished")


def report(folder: Path, seeds, prefix: str, tasks=None) -> list[dict]:
    rows = []
    for _, stream, variant, seed in tasks_for(folder, seeds) if tasks is None else tasks:
        path = folder / "runs" / f"{stream}_{variant}_{seed}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                rows.append(score_run(load_meta(folder, stream, seed), pickle.load(f)))
    order = {s: i for i, s in enumerate(STREAMS)}
    names = (*METHODS, *BASELINES)
    rows.sort(key=lambda r: (r["seed"], order[r["stream"]], names.index(r["variant"])))
    pd.DataFrame(rows).to_csv(f"results/{prefix}_runs.csv", index=False)
    return rows


def retrain_rule(rows: list[dict]) -> dict:
    """The fixed rule: 200 batches only if, on both CIC-IDS2017 runs, post-drift
    G-mean is within 0.005 of 50's and every per-block recall within 0.02."""
    out = {}
    for stream in ("cic_natural", "cic_thinned"):
        a = next(r for r in rows if r["stream"] == stream and r["variant"] == "KF50")
        b = next(r for r in rows if r["stream"] == stream and r["variant"] == "KF200")
        blocks = [k for k in a if k.startswith("recall[")]
        gap = abs(a["post_drift_gmean"] - b["post_drift_gmean"])
        worst = max(abs(a[k] - b[k]) for k in blocks)
        out[stream] = dict(post_drift_gap=gap, max_block_recall_gap=worst,
                           worst_block=max(blocks, key=lambda k: abs(a[k] - b[k]))[7:-1], passes=gap <= 0.005 + 1e-12 and worst <= 0.02 + 1e-12)  # fmt: skip
    out["use_200"] = all(v["passes"] for v in out.values())
    return out


def tables(rows: list[dict], folder: Path, seeds) -> str:
    def fmt(v, digits=3):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "-"
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    def table(title, columns, subset, names=None):
        lines = ["", f"### {title}", "", "| Variant | " + " | ".join(names or columns) + " |", "|---" * (len(columns) + 1) + "|"]
        lines += ["| " + r["variant"] + " | " + " | ".join(fmt(r.get(c)) for c in columns) + " |" for r in subset]
        return lines

    out = ["# Step 4 pilot (replay seed 0)", ""]
    errors = [r for r in rows if r.get("error")]
    out.append(f"Errors: {len(errors)}." + "".join(f"\n- {r['stream']} {r['variant']}: {r['error']}" for r in errors))
    for seed in seeds:
        for stream in STREAMS:
            meta, subset = load_meta(folder, stream, seed), [r for r in rows if r["stream"] == stream and not r.get("error")]
            if not subset:
                continue
            y, warm = meta["y"], meta["warmup"]
            out += ["", f"## {stream}", "",
                    f"{meta['rows']:,} rows, warm-up {warm:,} ({int(y[:warm].sum()):,} positives), scored positives {int(y[warm:].sum()):,}."
                    + (f" Drift at row {meta['drift_row']:,}, features {meta['drift_features']}, cosine {meta['cosine']:.2f}." if meta.get("injected") else "")]  # fmt: skip
            main = ["prequential_gmean", "positive_recall", "fpr"]
            if stream.startswith("cic"):
                main += ["post_drift_gmean", "fpr_benign_stretches", "first_gmean", "first_recall", "first_fpr", "blocks_with_drift_alarm"]
            main += ["drift_alarms", "ratio_alarms", "replacements"]
            out += table("Scores", main, subset)
            if stream in CONTROL:
                control = {r["variant"]: r for r in rows if r["stream"] == CONTROL[stream]}
                for r in subset:
                    c = control.get(r["variant"], {})
                    r["control_after"], r["lost_after"] = c.get("gmean_after"), (c.get("gmean_after", np.nan) - r["gmean_after"])
                out += table("Injected drift beside the uninjected control",
                             ["gmean_before", "gmean_after", "control_after", "lost_after", "gmean_rest", "recovery_status", "recovery_positives"],
                             subset, ["G-mean before", "after", "control after", "lost to drift", "after to end", "recovery", "positives to recover"])  # fmt: skip
            if stream in ("cic_natural", "cic_thinned"):
                blocks = [k for k in subset[0] if k.startswith("recall[")]
                out += table("Attack recall per block", blocks, subset, [b[7:-1] for b in blocks])
            out += table("Runtime", ["total_seconds", "initial_seconds", "retrain_seconds", "rows_per_second", "ms_per_batch", "ms_per_batch_p95", "peak_memory_gb"],
                         subset, ["total s", "warm-up training s", "retraining s", "rows/s", "ms/batch", "ms/batch p95", "peak GB"])  # fmt: skip
    return "\n".join(out) + "\n"


def estimate(rows: list[dict], workers: int, replays: int = 15) -> dict:
    """Full-run time from the pilot: all runs of one replay, times the replays,
    spread over `workers` (never shorter than the longest single run)."""
    seconds = [r["total_seconds"] for r in rows if not r.get("error") and r["variant"] != "KF200"]
    cpu = sum(seconds) * replays
    return dict(cpu_hours=cpu / 3600, wall_hours=max(cpu / workers, max(seconds)) / 3600, workers=workers)


# ---------------------------------------------------------------- full-run report (fixed before the run)

# Paired differences within each replay (first minus second).
COMPARISONS = (("C", "A"), ("C", "A10"), ("C", "H"), ("C", "B"), ("C", "D"), ("C", "E"), ("C", "S"),
               ("A", "N"), ("C", "KF50"), ("C", "KK"))  # fmt: skip
SHOWN = (*METHODS, "KF", "KF50", "KK")
TIE = 1e-9  # differences smaller than this count as equal


def headline(stream: str) -> list[str]:
    out = ["prequential_gmean"]
    if stream in ("cic_natural", "cic_thinned"):
        out.append("post_drift_gmean")
    if stream in CONTROL:
        out.append("lost_after")
    return out


def add_control(rows: list[dict]) -> None:
    """lost_after: G-mean over the 100 positives after the drift row in the
    control replay minus the same in the injected replay."""
    control = {(r["stream"], r["variant"], r["seed"]): r for r in rows}
    for r in rows:
        if r["stream"] in CONTROL and not r.get("error"):
            c = control.get((CONTROL[r["stream"]], r["variant"], r["seed"]), {})
            r["control_after"] = c.get("gmean_after", np.nan)
            r["lost_after"] = r["control_after"] - r["gmean_after"]


def spread(values) -> str:
    v = np.asarray([x for x in values if x is not None and x == x], dtype=float)
    if len(v) == 0:
        return "-"
    return f"{np.median(v):.3f} [{v.min():.3f}, {v.max():.3f}]"


def spread_n(values, digits: int = 3) -> str:
    """Like `spread`, and says how many replays it covers when some are undefined."""
    v = np.asarray([x for x in values if x is not None and x == x], dtype=float)
    if len(v) == 0:
        return f"undefined (0 of {len(values)})"
    cell = f"{np.median(v):.{digits}f} [{v.min():.{digits}f}, {v.max():.{digits}f}]"
    return cell + (f" ({len(v)} of {len(values)})" if len(v) < len(values) else "")


def paired(rows: list[dict], stream: str, metric: str, a: str, b: str) -> np.ndarray:
    by = {(r["variant"], r["seed"]): r.get(metric) for r in rows if r["stream"] == stream and not r.get("error")}
    seeds = sorted({s for v, s in by if v == a} & {s for v, s in by if v == b})
    return np.array([by[(a, s)] - by[(b, s)] for s in seeds], dtype=float)


def full_tables(rows: list[dict], folder: Path, seeds) -> str:
    def table(title, header, lines):
        return ["", f"### {title}", "", "| " + " | ".join(header) + " |", "|---" * len(header) + "|", *lines]

    errors = [r for r in rows if r.get("error")]
    about = json.loads((folder / "about.json").read_text()) if (folder / "about.json").exists() else {}
    out = [f"# Step 4 full run (replay seeds {seeds[0]}-{seeds[-1]})", "",
           f"Commit {about.get('commit', '?')} {about.get('tags', '')}. {len(rows)} runs, {len(errors)} failed."
           + "".join(f"\n- {r['stream']} {r['variant']} seed {r['seed']}: {r['error']}" for r in errors), "",
           "Cells: median [min, max] over the replays. Paired differences are taken within each replay; "
           "`>0` counts the replays where the first variant is higher. No p-values. The replays share most "
           "of their rows, so they are not independent samples."]  # fmt: skip
    for stream in STREAMS:
        part = [r for r in rows if r["stream"] == stream and not r.get("error")]
        if not part:
            continue
        meta = load_meta(folder, stream, seeds[0])
        variants = [v for v in SHOWN if any(r["variant"] == v for r in part)]
        get = lambda v, c: [r.get(c) for r in part if r["variant"] == v]  # noqa: E731
        out += ["", f"## {stream}", "", f"Replays: {len({r['seed'] for r in part})}. "
                f"Scored positives per replay: {spread([r['positives_before'] + r['positives_after'] for r in part if 'positives_before' in r]) if stream in CONTROL or stream in CONTROL.values() else '-'}."]  # fmt: skip
        cols = ["prequential_gmean", "positive_recall", "fpr"]
        if stream.startswith("cic"):
            cols += ["post_drift_gmean", "fpr_benign_stretches", "first_gmean", "first_recall", "first_fpr"]
        cols += ["drift_alarms", "ratio_alarms", "replacements"]
        out += table("Scores", ["Variant", *cols], ["| " + v + " | " + " | ".join(spread(get(v, c)) for c in cols) + " |" for v in variants])
        for metric in headline(stream):
            lines = []
            for a, b in COMPARISONS:
                d = paired(rows, stream, metric, a, b)
                if len(d):
                    up, down = (d > TIE).sum(), (d < -TIE).sum()
                    lines.append(f"| {a}-{b} | {np.median(d):+.4f} | [{d.min():+.4f}, {d.max():+.4f}] | {up} | {len(d) - up - down} | {down} |")
            out += table(f"Paired differences: {metric}", ["Comparison", "median", "range", ">0", "equal", "<0"], lines)
        cols = ["precision", "false_positives", "true_positives", "fp_per_tp", "fpr"]
        out += table("Precision and false alerts (added after the run, from the same saved predictions)", ["Variant", "precision", "false positives", "true positives", "false positives per true positive", "fpr"],
                     ["| " + v + " | " + " | ".join(spread_n(get(v, c), 0 if c.endswith("positives") else 4 if c == "fpr" else 3) for c in cols) + " |" for v in variants])  # fmt: skip
        lines = []
        for metric in ("precision", "fpr"):
            d = paired(rows, stream, metric, "C", "KF50")
            d = d[~np.isnan(d)]
            if len(d):
                up, down = (d > TIE).sum(), (d < -TIE).sum()
                lines.append(f"| {metric} | {np.median(d):+.4f} | [{d.min():+.4f}, {d.max():+.4f}] | {up} | {len(d) - up - down} | {down} |")
        if lines:
            out += table("Paired differences C-KF50: precision and FPR", ["Metric", "median", "range", ">0", "equal", "<0"], lines)
        if stream in CONTROL:
            cols = ["gmean_before", "gmean_after", "control_after", "lost_after", "gmean_rest", "recovery_positives"]
            lines = []
            for v in variants:
                status = pd.Series([r.get("recovery_status") for r in part if r["variant"] == v]).value_counts()
                lines.append("| " + v + " | " + " | ".join(spread(get(v, c)) for c in cols) + " | " + ", ".join(f"{k} {n}" for k, n in status.items()) + " |")
            out += table(f"Injected drift beside the uninjected control (drift cosine {spread([load_meta(folder, stream, s)['cosine'] for s in seeds if (folder / 'streams' / f'{stream}_{s}.pkl').exists()])})",
                         ["Variant", "G-mean before", "after", "control after", "lost to drift", "after to end", "positives to recover", "recovery"], lines)  # fmt: skip
        if stream in ("cic_natural", "cic_thinned"):
            blocks = sorted({k for r in part for k in r if k.startswith("recall[")})
            out += table("Attack recall per block (median over replays)", ["Variant", *[b[7:-1] for b in blocks]],
                         ["| " + v + " | " + " | ".join(f"{np.nanmedian(np.asarray(get(v, b), float)):.3f}" for b in blocks) + " |" for v in variants])  # fmt: skip
        cols = ["total_seconds", "initial_seconds", "retrain_seconds", "rows_per_second", "ms_per_batch", "ms_per_batch_p95", "peak_memory_gb"]
        out += table("Runtime", ["Variant", "total s", "warm-up training s", "retraining s", "rows/s", "ms/batch", "ms/batch p95", "peak GB"],
                     ["| " + v + " | " + " | ".join(spread(get(v, c)) for c in cols) + " |" for v in variants])  # fmt: skip
    return "\n".join(out) + "\n"


def plots(rows: list[dict], prefix: str, titles: dict | None = None, only: tuple | None = None) -> list[str]:
    """Write results/<prefix>_<name>.png. The report passes plain panel titles (`titles` maps a
    stream to its title) and `only` to draw just the named figures; the defaults draw them all."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if not r.get("error")]
    streams = [s for s in STREAMS if any(r["stream"] == s for r in ok)]
    files = []

    def strip(ax, groups, labels):
        for i, values in enumerate(groups):
            v = np.asarray([x for x in values if x == x], float)
            ax.plot(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, "o", ms=3, alpha=0.6, color="#0072B2")
            if len(v):
                ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="black", lw=1.5)
        ax.set_xticks(range(len(labels)), labels, rotation=45)

    def figure(name, panels, draw, ylabel, zero=False):
        if only is not None and name not in only:
            return
        cols = min(4, len(panels))
        rows_ = -(-len(panels) // cols)
        fig, axes = plt.subplots(rows_, cols, figsize=(4.2 * cols, 3.8 * rows_), constrained_layout=True, squeeze=False)
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        for ax, panel in zip(axes.flat, panels):
            draw(ax, panel)
            if zero:
                ax.axhline(0, color="grey", lw=0.8)
            label = panel if isinstance(panel, str) else panel[0]
            ax.set_title((titles or {}).get(label, label), fontsize=10)
            ax.set_ylabel(ylabel)
        path = f"results/{prefix}_{name}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        files.append(path)

    def by_variant(stream, metric):
        variants = [v for v in SHOWN if any(r["stream"] == stream and r["variant"] == v for r in ok)]
        return [[r.get(metric, np.nan) for r in ok if r["stream"] == stream and r["variant"] == v] for v in variants], variants

    figure("gmean", streams, lambda ax, s: strip(ax, *by_variant(s, "prequential_gmean")), "prequential G-mean (one dot per replay)")
    cic = [s for s in ("cic_natural", "cic_thinned") if s in streams]
    if cic:
        figure("post_drift", cic, lambda ax, s: strip(ax, *by_variant(s, "post_drift_gmean")), "post-drift G-mean")
    panels = [(f"{s}: {m}", s, m) for s in streams for m in headline(s) if m != "lost_after"]
    figure("paired", panels, lambda ax, p: strip(ax, [paired(rows, p[1], p[2], a, b) for a, b in COMPARISONS],
                                                 [f"{a}-{b}" for a, b in COMPARISONS]), "paired difference", zero=True)  # fmt: skip
    drift = [s for s in CONTROL if s in streams]
    if drift:
        figure("lost_to_drift", drift, lambda ax, s: strip(ax, *by_variant(s, "lost_after")), "G-mean lost to the drift (control - injected)", zero=True)
    figure("throughput", streams, lambda ax, s: (strip(ax, *by_variant(s, "rows_per_second")), ax.set_yscale("log")), "rows per second")
    if cic and (only is None or "block_recall" in only):
        fig, axes = plt.subplots(1, len(cic), figsize=(7 * len(cic), 4.5), constrained_layout=True, squeeze=False)
        for ax, s in zip(axes[0], cic):
            part = [r for r in ok if r["stream"] == s]
            variants = [v for v in SHOWN if any(r["variant"] == v for r in part)]
            blocks = sorted({k for r in part for k in r if k.startswith("recall[")})
            grid = np.array([[np.nanmedian([r.get(b, np.nan) for r in part if r["variant"] == v]) for b in blocks] for v in variants])
            image = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(blocks)), [b[7:-1] for b in blocks], rotation=60, ha="right", fontsize=8)
            ax.set_yticks(range(len(variants)), variants)
            ax.set_title(f"{s}: median attack recall per block", fontsize=10)
        fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8)
        path = f"results/{prefix}_block_recall.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        files.append(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "full", "report"])
    parser.add_argument("which", nargs="?", default="pilot", choices=["pilot", "full"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--confirm", action="store_true", help="needed to use the final seeds 100-114")
    args = parser.parse_args()
    if args.stage == "full" or args.which == "full":
        folder = DATA / "step4_full"
        if args.stage == "full":
            if not args.confirm:
                parser.error("the final seeds are used once: add --confirm")
            run_full(folder, args.workers)
        rows = report(folder, FULL_SEEDS, "step4_full", full_tasks(folder, FULL_SEEDS))
        add_control(rows)
        text = full_tables(rows, folder, FULL_SEEDS)
        files = plots(rows, "step4_full")
        Path("results/step4_full.md").write_text(text + "\nPlots: " + ", ".join(f"`{f}`" for f in files) + "\n", encoding="utf-8")
        print(text)
        return
    folder, seeds = DATA / "step4_pilot", (0,)
    if args.stage == "pilot":
        build_all(folder, seeds, min(args.workers, 3))  # building holds a whole dataset in memory
        run_all(folder, seeds, args.workers)
    rows = report(folder, seeds, "step4_pilot")
    text = tables(rows, folder, seeds)
    if any(r["variant"] == "KF200" for r in rows):
        rule = retrain_rule(rows)
        text += "\n## Retraining interval rule\n\n" + "\n".join(
            f"- {k}: post-drift G-mean gap {v['post_drift_gap']:.4f}, largest per-block recall gap {v['max_block_recall_gap']:.4f} ({v['worst_block']}): {'passes' if v['passes'] else 'fails'}"
            for k, v in rule.items() if k != "use_200") + f"\n- Decision: {'200' if rule['use_200'] else '50'} batches.\n"  # fmt: skip
    for w in (2, 3):
        e = estimate(rows, w)
        text += f"\nFull run (15 replays, without KF200): {e['cpu_hours']:.1f} CPU hours, about {e['wall_hours']:.1f} hours with {w} workers."
    Path("results/step4_pilot.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
