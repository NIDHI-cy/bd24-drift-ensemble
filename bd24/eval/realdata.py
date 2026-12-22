"""Step 4 runs on the real datasets.

    python -m bd24.eval.realdata pilot              # replay seed 0, every stream and variant
    python -m bd24.eval.realdata report pilot

Each replay is built once: rows chosen, features prepared on its warm-up, drift
injected, then saved so every variant reads identical rows. Scores are computed
from the saved predictions (`score_run`), so methods and baselines are scored
by the same code. Positive class: attack or fraud.
"""

import argparse
import json
import multiprocessing
import os
import pickle
import platform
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
from bd24.eval.experiment import DATA, settings_for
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


def variants_for(stream: str) -> tuple[str, ...]:
    """Retrained baselines are left out of the small injected CIC-IDS2017 run;
    the 200-batch schedule runs only to check the retraining rule."""
    base = (*METHODS, "KF", "KF50", "KK", "KK50")
    if stream == "cic_thinned_drift":
        return (*METHODS, "KF", "KK")
    if stream in ("cic_natural", "cic_thinned"):
        return (*base, "KF200")
    return base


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
    np.save(folder / "streams" / f"{name}_{seed}_X.npy", X)
    with open(folder / "streams" / f"{name}_{seed}.pkl", "wb") as f:
        pickle.dump(meta, f)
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


def run_task(task: tuple[Path, str, str, int]) -> str:
    """One variant on one replay; the result is saved, errors are recorded."""
    folder, stream, variant, seed = task
    out = folder / "runs" / f"{stream}_{variant}_{seed}.pkl"
    if out.exists():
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
    with open(out, "wb") as f:
        pickle.dump(record, f)
    status = "ERROR" if record["error"] else f"{record['total_seconds']:.0f}s"
    return f"{out.name}: {status}"


# ---------------------------------------------------------------- scoring


def rates(p: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """Recall of positives, false-positive rate of negatives and G-mean on `mask`."""
    pos, neg = mask & (y == 1), mask & (y == 0)
    recall = float((p[pos] == 1).mean()) if pos.any() else np.nan
    fpr = float((p[neg] == 1).mean()) if neg.any() else np.nan
    return dict(recall=recall, fpr=fpr, gmean=float(np.sqrt(recall * (1 - fpr))))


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


def score_run(meta: dict, record: dict) -> dict:
    y, p, warm = meta["y"].astype(int), record["predictions"].astype(int), meta["warmup"]
    scored = np.arange(len(y)) >= warm
    row = dict(stream=meta["stream"], variant=record["variant"], seed=meta["seed"])
    if record["error"]:
        return row | dict(error=record["error"].strip().splitlines()[-1])
    whole = rates(p, y, scored)
    row |= dict(prequential_gmean=whole["gmean"], positive_recall=whole["recall"], fpr=whole["fpr"])
    if meta["stream"].startswith("cic"):
        blocks = block_scores(p, y, meta["kind"], meta["kind_names"], warm)
        row["post_drift_gmean"] = float(np.mean([b["window_gmean"] for b in blocks.values()]))
        row["fpr_benign_stretches"] = rates(p, y, scored & benign_stretches(y, warm))["fpr"]
        first = rates(p, y, scored & meta["first"])
        row |= {f"first_{k}": v for k, v in first.items()}
        row |= {f"recall[{k}]": b["recall"] for k, b in blocks.items()}
        alarms = np.asarray(record["alarms"])
        found = [((alarms >= b["first_row"]) & (alarms < b["window_end"])).any() for b in blocks.values()]
        row["blocks_with_alarm"] = f"{sum(found)}/{len(found)}"
    if meta["stream"] in CONTROL or meta["stream"] in CONTROL.values():
        row |= drift_scores(p, y, meta["drift_row"], warm)
    seconds = record["batch_seconds"]
    row |= dict(alarms=len(record["alarms"]), replacements=len(record["replacements"]),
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


def build_all(folder: Path, seeds, workers: int) -> None:
    jobs = [(s, seed) for seed in seeds for s in STREAMS if not (folder / "streams" / f"{s}_{seed}.pkl").exists()]
    with ProcessPoolExecutor(max(1, min(workers, len(jobs)))) as pool:
        for meta in pool.map(build_stream, *zip(*jobs), [folder] * len(jobs)) if jobs else []:
            print(f"built {meta['stream']} seed {meta['seed']}: {meta['rows']:,} rows, warm-up {meta['warmup']:,}", flush=True)


def run_all(folder: Path, seeds, workers: int) -> None:
    """A fresh process per task, so its peak memory is its own."""
    os.environ["BD24_WORKERS"] = str(workers)
    with multiprocessing.Pool(workers, maxtasksperchild=1) as pool:
        for message in pool.imap(run_task, tasks_for(folder, seeds)):
            print(message, flush=True)


def report(folder: Path, seeds, prefix: str) -> list[dict]:
    rows = []
    for _, stream, variant, seed in tasks_for(folder, seeds):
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
                main += ["post_drift_gmean", "fpr_benign_stretches", "first_gmean", "first_recall", "first_fpr", "blocks_with_alarm"]
            main += ["alarms", "replacements"]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "report"])
    parser.add_argument("which", nargs="?", default="pilot")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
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
