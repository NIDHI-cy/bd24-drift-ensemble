"""Follow-up experiments (docs/FOLLOWUP_PLAN.md), kept apart from the Step 3-5 results.

    python -m bd24.eval.followup f1-build    # credit replays for tuning seeds 0-7
    python -m bd24.eval.followup f1-tune     # A and C x 5 settings x seeds 0-7, then the selection rule
    python -m bd24.eval.followup f1-final    # the chosen setting once on seeds 100-114
    python -m bd24.eval.followup f1-report
    python -m bd24.eval.followup f2-check     # k = 0 identity on seed 100 (a few minutes)
    python -m bd24.eval.followup f2-run       # label delays, seeds 100-114 (about 3 hours)
    python -m bd24.eval.followup f2-report
    python -m bd24.eval.followup f2-bursts    # per-block recall on cic_thinned, from saved predictions only
    python -m bd24.eval.followup f2-r7-change # C at k > 0: rerun after the audit fix R7 against before it

Outputs: BD24_DATA/followup/ and results/followup_*. Runs are resumable: a run
whose record exists is skipped.
"""

import argparse
import json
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
from bd24.eval.experiment import DATA, settings_for
from bd24.eval.realdata import BATCH, FULL_SEEDS, build_stream, finished, load_meta, peak_memory_gb, save_atomic, score_run
from bd24.runners.local import run

FOLLOWUP = DATA / "followup"
STEP4_PILOT, STEP4_FULL = DATA / "step4_pilot", DATA / "step4_full"
CREDIT = ("credit_control", "credit_drift")
TUNING_SEEDS = tuple(range(8))
WORKERS = 2

# F1 settings, fixed in the plan before any run
F1_SETTINGS = {
    "R1": {},
    "R4": dict(oversample_ratio=0.25),
    "R10": dict(oversample_ratio=0.10),
    "R20": dict(oversample_ratio=0.05),
    "T": dict(decision_threshold="warmup_f1"),
}
F1_ORDER = tuple(F1_SETTINGS)  # closeness to the current setting, for ties
GMEAN_MARGIN, PRECISION_TIE = 0.02, 0.005
METRICS = ("prequential_gmean", "positive_recall", "precision", "fp_per_tp", "fpr")


def record_path(kind: str, stream: str, variant: str, setting: str, seed: int) -> Path:
    return FOLLOWUP / "runs" / kind / f"{stream}_{variant}_{setting}_{seed}.pkl"


def run_method(task) -> str:
    """One variant with one follow-up setting on one replay; same record as Step 4."""
    kind, folder, stream, variant, setting, seed = task
    out = record_path(kind, stream, variant, setting, seed)
    if finished(out):
        return f"{out.name}: exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = load_meta(folder, stream, seed)
    X = np.asarray(np.load(folder / "streams" / f"{stream}_{seed}_X.npy", mmap_mode="r"))
    y, warm = meta["y"].astype(np.int64), meta["warmup"]
    record = dict(stream=stream, variant=f"{variant}/{setting}", method=variant, setting=setting, seed=seed, error=None)
    try:
        start = time.perf_counter()
        config = Config(seed=seed, **(settings_for(variant, 0.002) | F1_SETTINGS[setting]))
        result = run(X, y, config, batch_size=BATCH, warmup_batches=warm // BATCH)
        total = time.perf_counter() - start
        seconds = np.asarray(result.seconds, dtype=float)
        threshold = [e for e in result.events if e["type"] == "threshold"]
        record |= dict(predictions=result.predictions.astype(np.int8),
                       alarms=[e["row"] for e in result.events if e["type"] == "alarm"],
                       replacements=[e["row"] for e in result.events if e["type"] == "replacement"],
                       threshold=threshold[0] if threshold else None, total_seconds=total, batch_seconds=seconds,
                       initial_seconds=total - float(seconds.sum()), retrain_seconds=0.0)  # fmt: skip
    except Exception:  # recorded and reported, never hidden
        record["error"] = traceback.format_exc()
    record |= dict(machine=platform.processor(), peak_memory_gb=peak_memory_gb())
    save_atomic(out, lambda f: pickle.dump(record, f))
    status = "ERROR" if record["error"] else f"{record['total_seconds']:.0f}s"
    return f"{out.name}: {status}"


def run_tasks(tasks: list) -> None:
    todo = [t for t in tasks if not finished(record_path(t[0], *t[2:]))]
    print(f"{len(tasks)} runs, {len(todo)} to do", flush=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, message in enumerate(pool.map(run_method, todo), 1):
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(todo)}, {time.time() - started:.0f} s] {message}", flush=True)


def score(kind: str, folder: Path, stream: str, variant: str, setting: str, seed: int) -> dict:
    with open(record_path(kind, stream, variant, setting, seed), "rb") as f:
        record = pickle.load(f)
    row = score_run(load_meta(folder, stream, seed), record)
    if record.get("error"):
        raise SystemExit(f"run failed: {stream} {variant} {setting} {seed}: {row.get('error')}")
    t = record.get("threshold")
    return row | dict(method=variant, setting=setting, threshold=t["threshold"] if t else None)


def score_step4(stream: str, variant: str, seed: int) -> dict:
    with open(STEP4_FULL / "runs" / f"{stream}_{variant}_{seed}.pkl", "rb") as f:
        record = pickle.load(f)
    row = score_run(load_meta(STEP4_FULL, stream, seed), record)
    return row | dict(method=variant, setting="Step 4", threshold=None)


# ---------------------------------------------------------------- F1


def f1_build() -> None:
    for seed in TUNING_SEEDS:
        for stream in CREDIT:
            if not (FOLLOWUP / "streams" / f"{stream}_{seed}.pkl").exists():
                build_stream(stream, seed, FOLLOWUP)
                print(f"built {stream} {seed}", flush=True)
    for stream in CREDIT:  # seed 0 must be the Step 4 pilot replay
        same = np.array_equal(np.load(FOLLOWUP / "streams" / f"{stream}_0_X.npy"), np.load(STEP4_PILOT / "streams" / f"{stream}_0_X.npy"))
        same &= np.array_equal(load_meta(FOLLOWUP, stream, 0)["y"], load_meta(STEP4_PILOT, stream, 0)["y"])
        if not same:
            raise SystemExit(f"{stream} seed 0 differs from the Step 4 pilot replay")
    print("seed-0 replays identical to the Step 4 pilot replays", flush=True)


def f1_tune() -> dict:
    tasks = [("f1_tuning", FOLLOWUP, s, v, k, seed) for seed in TUNING_SEEDS for s in CREDIT for v in ("C", "A") for k in F1_SETTINGS]
    run_tasks(tasks)
    for stream in CREDIT:  # default settings must reproduce Step 4 (pilot, seed 0) on every row
        for variant in ("C", "A"):
            with open(record_path("f1_tuning", stream, variant, "R1", 0), "rb") as f:
                mine = pickle.load(f)
            with open(STEP4_PILOT / "runs" / f"{stream}_{variant}_0.pkl", "rb") as f:
                step4 = pickle.load(f)
            if not (np.array_equal(mine["predictions"], step4["predictions"]) and mine["alarms"] == list(step4["alarms"])
                    and mine["replacements"] == list(step4["replacements"])):  # fmt: skip
                raise SystemExit(f"CHECK FAILED: {stream} {variant} R1 seed 0 differs from Step 4")
    print("R1 on seed 0 identical to Step 4 (both credit streams, C and A)", flush=True)
    rows = pd.DataFrame([score(*t) for t in tasks])
    rows.to_csv("results/followup_f1_tuning_runs.csv", index=False)
    means = rows.groupby(["method", "setting"])[list(METRICS)].mean()
    c = means.loc["C"].reindex(F1_ORDER)
    best = c.prequential_gmean.max()
    eligible = c[c.prequential_gmean >= best - GMEAN_MARGIN]
    top = eligible.precision.max()
    chosen = next(k for k in F1_ORDER if k in eligible.index and eligible.precision[k] >= top - PRECISION_TIE)
    choice = dict(chosen=chosen, best_gmean=float(best), eligible=list(eligible.index), top_precision=float(top),
                  rule=f"C, mean over seeds 0-7 and both credit streams: G-mean >= best - {GMEAN_MARGIN}, then highest "
                       f"precision; ties within {PRECISION_TIE} go to the setting closest to R1 (order {', '.join(F1_ORDER)})")  # fmt: skip
    (FOLLOWUP / "f1_choice.json").write_text(json.dumps(choice, indent=2))
    print(json.dumps(choice, indent=2), flush=True)
    return choice


def f1_final() -> None:
    choice = json.loads((FOLLOWUP / "f1_choice.json").read_text())
    run_tasks([("f1_final", STEP4_FULL, s, v, choice["chosen"], seed) for seed in FULL_SEEDS for s in CREDIT for v in ("C", "A")])


def spread(v, digits=3):
    """Median [min, max]; values that are NaN (undefined) are left out, and then the
    number kept is shown (audit R10)."""
    v = np.asarray(v, float)
    total = len(v)
    v = v[~np.isnan(v)]
    if not len(v):
        return "-"
    f = f"{{:.{digits}f}}"
    kept = f" ({len(v)} of {total})" if len(v) < total else ""
    return f"{f.format(np.median(v))} [{f.format(v.min())}, {f.format(v.max())}]{kept}"


def f1_report() -> None:
    choice = json.loads((FOLLOWUP / "f1_choice.json").read_text())
    chosen = choice["chosen"]
    tune = pd.read_csv("results/followup_f1_tuning_runs.csv")
    final = [score("f1_final", STEP4_FULL, s, v, chosen, seed) for seed in FULL_SEEDS for s in CREDIT for v in ("C", "A")]
    final += [score_step4(s, v, seed) for seed in FULL_SEEDS for s in CREDIT for v in ("C", "A", "N", "KF50")]
    final = pd.DataFrame(final)
    final["label"] = np.where(final.setting == "Step 4", final.method + " (Step 4, 1:1)", final.method + f" ({chosen})")
    final.loc[final.method.isin(["N", "KF50"]), "label"] = final.method + " (Step 4)"
    final.to_csv("results/followup_f1_final_runs.csv", index=False)

    names = {"R1": "1:1 (current)", "R4": "1:4", "R10": "1:10", "R20": "1:20", "T": "1:1 + warm-up F1 threshold"}
    out = ["# Follow-up F1: precision on credit card", "",
           "**Follow-up experiment**, separate from the Step 3-5 results, which are unchanged. Plan: `docs/FOLLOWUP_PLAN.md`.", "",
           "## Tuning (seeds 0-7, credit_control and credit_drift; mean over the 16 replays)", "",
           f"Selection rule, fixed before any run: {choice['rule']}.", "",
           "| Variant | Setting | G-mean | Recall | Precision | False alerts per fraud caught | FPR | |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    means = tune.groupby(["method", "setting"])[list(METRICS)].mean()
    for method in ("C", "A"):
        for k in F1_ORDER:
            m = means.loc[(method, k)]
            mark = ""
            if method == "C":
                mark = "**chosen**" if k == chosen else ("eligible" if k in choice["eligible"] else "")
            out.append(f"| {method} | {names[k]} | {m.prequential_gmean:.3f} | {m.positive_recall:.3f} | {m.precision:.3f} | {m.fp_per_tp:.1f} | {m.fpr:.4f} | {mark} |")
    thresholds = tune[tune.setting == "T"].threshold
    out += ["", f"Thresholds chosen on the warm-up (setting T): median {thresholds.median():.5f} [{thresholds.min():.5f}, {thresholds.max():.5f}] "
            "(the members' fraud probabilities are extreme: on seed 0, credit_control, the median warm-up score of a fraud is 1.0, so the F1-best cut lies just below 1).", ""]
    out += [f"## Final: {names[chosen]} on seeds 100-114, once", "",
            "Median [min, max] over the 15 replays. N, KF50 and the 1:1 runs of C and A are Step 4's saved runs of the same replays.", ""]  # fmt: skip
    order = [f"C ({chosen})", f"A ({chosen})", "C (Step 4, 1:1)", "A (Step 4, 1:1)", "KF50 (Step 4)", "N (Step 4)"]
    for stream in CREDIT:
        out += [f"### {stream}", "", "| Method | G-mean | Recall | Precision | False alerts per fraud caught | FPR |", "|---|---|---|---|---|---|"]
        part = final[final.stream == stream]
        for label in order:
            r = part[part.label == label]
            out.append(f"| {label} | {spread(r.prequential_gmean)} | {spread(r.positive_recall)} | {spread(r.precision)} | {spread(r.fp_per_tp, 1)} | {spread(r.fpr, 4)} |")
        out += ["", "Paired differences per replay (median [min, max]; replays where the first is higher / lower):", "",
                "| Comparison | G-mean | Recall | Precision |", "|---|---|---|---|"]  # fmt: skip
        for a, b in ((f"C ({chosen})", "KF50 (Step 4)"), (f"C ({chosen})", "C (Step 4, 1:1)"), (f"C ({chosen})", "N (Step 4)")):
            cells = []
            for metric in ("prequential_gmean", "positive_recall", "precision"):
                x = part[part.label == a].set_index("seed")[metric]
                y = part[part.label == b].set_index("seed")[metric]
                d = (x - y).dropna()
                cells.append(f"{spread(d)} ({int((d > 1e-9).sum())} / {int((d < -1e-9).sum())})")
            out.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
        out.append("")
    Path("results/followup_f1.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("written results/followup_f1.md")


def f1_figure(path="results/followup_f1_pr.png", title=True, names=None, chosen=None) -> None:
    """Precision against recall, one point per setting (median, min-max bars); existing runs only.

    The defaults draw the results figure. The report passes its own path, no title, plain stream
    names (`names` maps a stream to its panel title) and the committed choice."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if chosen is None:
        chosen = json.loads((FOLLOWUP / "f1_choice.json").read_text())["chosen"]
    names_ = names or {}
    final, tune = pd.read_csv("results/followup_f1_final_runs.csv"), pd.read_csv("results/followup_f1_tuning_runs.csv")
    blue, orange, aqua, ink, muted, grid = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#6b6b6b", "#e6e6e6"
    names = {"R1": "1:1", "R4": "1:4", "R10": "1:10", "R20": "1:20", "T": "1:1 + threshold"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    for ax, stream in zip(axes, CREDIT):
        f, tu = final[final.stream == stream], tune[(tune.stream == stream) & (tune.method == "C")]
        points = []  # (name, runs, colour, final seeds?)
        for k in F1_ORDER:
            if k == "R1":
                points.append((names[k], f[f.label == "C (Step 4, 1:1)"], blue, True))
            elif k == chosen:
                points.append((names[k], f[f.label == f"C ({chosen})"], blue, True))
            else:
                points.append((names[k], tu[tu.setting == k], blue, False))
        line = [(r.positive_recall.median(), r.precision.median()) for name, r, _, _ in points if name != names["T"]]  # ratios only
        ax.plot(*zip(*line), color=blue, lw=1, alpha=0.5, zorder=1)
        for label, runs, colour in (("KF50", f[f.label == "KF50 (Step 4)"], orange), ("N", f[f.label == "N (Step 4)"], aqua)):
            points.append((label, runs, colour, True))
        for label, runs, colour, final_seeds in points:
            x, y = runs.positive_recall, runs.precision
            mx, my = x.median(), y.median()
            ax.errorbar(mx, my, xerr=[[mx - x.min()], [x.max() - mx]], yerr=[[my - y.min()], [y.max() - my]],
                        fmt="o" if final_seeds else "D", ms=8, color=colour, mfc=colour if final_seeds else "white",
                        mec=colour, mew=2, elinewidth=1.2, capsize=0, zorder=3)  # fmt: skip
            name = label if label in ("KF50", "N") else f"C {label}"
            ax.annotate(name, (mx, my), xytext=(8, 6), textcoords="offset points", fontsize=9, color=ink)
        ax.set_title(names_.get(stream, stream), fontsize=11, color=ink, loc="left")
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted, labelsize=9)
        ax.set_xlabel("Fraud recall", color=ink)
    axes[0].set_ylabel("Precision", color=ink)
    handles = [plt.Line2D([], [], marker="o", ls="", color=muted, ms=8, label="seeds 100-114 (15 replays)"),
               plt.Line2D([], [], marker="D", ls="", color=muted, mfc="white", mew=2, ms=8,
                          label="tuning seeds 0-7 only (8 replays): no runs on 100-114")]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    if title:
        fig.suptitle("Follow-up F1: precision against recall on credit card (C settings, KF50, N)", fontsize=12, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95 if title else 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"written {path}")


# ---------------------------------------------------------------- F2


F2_DELAYS = (0, 10_000, 50_000)
F2_STREAMS = ("credit_control", "cic_thinned")
F2_COST = {"KF50": 3, "C": 2, "A": 1}  # longest first, so the two workers finish together


def f2_path(stream, variant, setting, k, seed, before_fix=False) -> Path:
    """C at k > 0 was rerun after the audit fix R7 (new members no longer take on the
    weights of votes cast before they existed): those runs are in f2_r7/. The runs made
    before the fix stay in f2/, for f2-r7-change only."""
    folder = "f2_r7" if variant == "C" and k and not before_fix else "f2"
    return FOLLOWUP / "runs" / folder / f"{stream}_{variant}_{setting}_k{k}_{seed}.pkl"


def run_f2(task) -> str:
    """One variant at one label delay on one Step 4 replay; same record as Step 4."""
    stream, variant, setting, k, seed = task
    out = f2_path(*task)
    if finished(out):
        return f"{out.name}: exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = load_meta(STEP4_FULL, stream, seed)
    X = np.asarray(np.load(STEP4_FULL / "streams" / f"{stream}_{seed}_X.npy", mmap_mode="r"))
    y, warm = meta["y"].astype(np.int64), meta["warmup"]
    record = dict(stream=stream, variant=f"{variant}/{setting}/k{k}", method=variant, setting=setting, delay=k, seed=seed, error=None)
    try:
        start = time.perf_counter()
        if variant == "KF50":
            result = run_batch(X, y, lambda: KDTreeBaseline("forest", seed=seed), warm, BATCH, retrain_every=50, label_delay=k)
            total = time.perf_counter() - start
            record |= dict(predictions=result.predictions.astype(np.int8), alarms=[], replacements=[], trainings=result.trainings,
                           initial_seconds=float(result.fit_seconds[0]), retrain_seconds=float(sum(result.fit_seconds[1:])),
                           batch_seconds=result.predict_seconds.copy())  # fmt: skip
        else:
            settings = settings_for(variant, 0.002) | F1_SETTINGS[setting] | dict(label_delay=k)
            result = run(X, y, Config(seed=seed, **settings), batch_size=BATCH, warmup_batches=warm // BATCH)
            total = time.perf_counter() - start
            seconds = np.asarray(result.seconds, dtype=float)
            record |= dict(predictions=result.predictions.astype(np.int8),
                           alarms=[e["row"] for e in result.events if e["type"] == "alarm"],
                           replacements=[e["row"] for e in result.events if e["type"] == "replacement"],
                           batch_seconds=seconds, initial_seconds=total - float(seconds.sum()), retrain_seconds=0.0)  # fmt: skip
        record["total_seconds"] = total
    except Exception:  # recorded and reported, never hidden
        record["error"] = traceback.format_exc()
    record |= dict(machine=platform.processor(), peak_memory_gb=peak_memory_gb())
    save_atomic(out, lambda f: pickle.dump(record, f))
    status = "ERROR" if record["error"] else f"{record['total_seconds']:.0f}s"
    return f"{out.name}: {status}"


def f2_tasks(seeds=FULL_SEEDS) -> list:
    tasks = [(s, v, "R1", k, seed) for seed in seeds for s in F2_STREAMS for v in ("A", "C") for k in F2_DELAYS]
    tasks += [(s, "KF50", "R1", k, seed) for seed in seeds for s in F2_STREAMS for k in F2_DELAYS if k or seed == 100]
    tasks += [("credit_control", "C", "R20", k, seed) for seed in seeds for k in F2_DELAYS]
    return sorted(tasks, key=lambda t: (t[0] != "cic_thinned", -F2_COST[t[1]]))


def run_f2_tasks(tasks) -> None:
    todo = [t for t in tasks if not finished(f2_path(*t))]
    print(f"{len(tasks)} runs, {len(todo)} to do", flush=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, message in enumerate(pool.map(run_f2, todo), 1):
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(todo)}, {time.time() - started:.0f} s] {message}", flush=True)


def f2_reference(stream, variant, setting, seed) -> dict:
    """The run that k = 0 must reproduce: Step 4 (1:1) or the F1 final run (1:20)."""
    path = (STEP4_FULL / "runs" / f"{stream}_{variant}_{seed}.pkl" if setting == "R1"
            else record_path("f1_final", stream, variant, setting, seed))  # fmt: skip
    with open(path, "rb") as f:
        return pickle.load(f)


def f2_verify(tasks) -> None:
    """Every k = 0 run must equal its reference on every row; a difference stops the work."""
    checked = 0
    for stream, variant, setting, k, seed in tasks:
        if k or not f2_path(stream, variant, setting, k, seed).exists():
            continue
        with open(f2_path(stream, variant, setting, k, seed), "rb") as f:
            mine = pickle.load(f)
        if mine["error"]:
            raise SystemExit(f"run failed: {stream} {variant} {setting} k=0 {seed}:\n{mine['error']}")
        ref = f2_reference(stream, variant, setting, seed)
        same = np.array_equal(mine["predictions"], ref["predictions"])
        same &= list(mine["alarms"]) == list(ref["alarms"]) and list(mine["replacements"]) == list(ref["replacements"])
        if not same:
            raise SystemExit(f"CHECK FAILED: {stream} {variant} {setting} k=0 seed {seed} differs from its reference")
        checked += 1
    print(f"k = 0 identical to the reference on every row: {checked} runs", flush=True)


def f2_check() -> None:
    tasks = [t for t in f2_tasks((100,)) if t[3] == 0 and (t[0] == "credit_control" or t[1] != "KF50")]
    run_f2_tasks(tasks)
    f2_verify(tasks)


def f2_run() -> None:
    tasks = f2_tasks()
    run_f2_tasks(tasks)
    f2_verify(tasks)
    errors = [t for t in tasks if not finished(f2_path(*t))]
    if errors:
        raise SystemExit(f"{len(errors)} runs failed, first: {errors[0]}")
    print("F2 runs complete", flush=True)


def f2_report() -> None:
    rows = []
    for stream, variant, setting, k, seed in f2_tasks() + [(s, "KF50", "R1", 0, seed) for s in F2_STREAMS for seed in FULL_SEEDS if seed != 100]:
        record = f2_record(stream, variant, setting, k, seed)
        if record.get("error"):
            raise SystemExit(f"run failed: {f2_path(stream, variant, setting, k, seed).name}")
        row = score_run(load_meta(STEP4_FULL, stream, seed), record)
        rows.append(row | dict(method=variant, setting=setting, delay=k, seed=seed))
    df = pd.DataFrame(rows).drop_duplicates(["stream", "method", "setting", "delay", "seed"])
    df.to_csv("results/followup_f2_runs.csv", index=False)
    label = {("A", "R1"): "A", ("C", "R1"): "C", ("C", "R20"): "C at 1:20", ("KF50", "R1"): "KF50"}
    out = ["# Follow-up F2: delayed labels", "",
           "**Follow-up experiment**, separate from the Step 3-5 results, which are unchanged. Plan: `docs/FOLLOWUP_PLAN.md`.", "",
           "A row's label reaches the method only k rows after the row was predicted (detectors, weights, replacement, training; "
           "KF50 retrains only on labelled rows). Every prediction is still scored against its true label. Seeds 100-114; "
           "median [min, max] over 15 replays. k = 0 runs were checked identical to Step 4 (and C at 1:20 to the F1 final runs) "
           "on every row; KF50 at k = 0 is Step 4's run (rerun and checked identical on seed 100).", ""]  # fmt: skip
    for stream in F2_STREAMS:
        out += [f"## {stream}", "", "| Method | k (rows) | G-mean | Recall | Precision | False alerts per positive caught |", "|---|---|---|---|---|---|"]
        part = df[df.stream == stream]
        for (m, s), name in label.items():
            for k in F2_DELAYS:
                r = part[(part.method == m) & (part.setting == s) & (part.delay == k)]
                if len(r):
                    out.append(f"| {name} | {k:,} | {spread(r.prequential_gmean)} | {spread(r.positive_recall)} | {spread(r.precision)} | {spread(r.fp_per_tp, 1)} |")
        out += ["", "Paired differences against k = 0 (median [min, max]; replays higher / lower):", "",
                "| Method | k | G-mean | Recall | Precision |", "|---|---|---|---|---|"]  # fmt: skip
        for (m, s), name in label.items():
            base = part[(part.method == m) & (part.setting == s) & (part.delay == 0)].set_index("seed")
            for k in F2_DELAYS[1:]:
                r = part[(part.method == m) & (part.setting == s) & (part.delay == k)].set_index("seed")
                if not len(r):
                    continue
                cells = []
                for metric in ("prequential_gmean", "positive_recall", "precision"):
                    d = (r[metric] - base[metric]).dropna()
                    cells.append(f"{spread(d)} ({int((d > 1e-9).sum())} / {int((d < -1e-9).sum())})")
                out.append(f"| {name} | {k:,} | " + " | ".join(cells) + " |")
        out += ["", "Paired differences against KF50 at the same k (median [min, max]; replays higher / lower):", "",
                "| Method − KF50 | k | G-mean | Recall | Precision |", "|---|---|---|---|---|"]  # fmt: skip
        for (m, s), name in label.items():
            if m == "KF50":
                continue
            for k in F2_DELAYS:
                r = part[(part.method == m) & (part.setting == s) & (part.delay == k)].set_index("seed")
                kf = part[(part.method == "KF50") & (part.delay == k)].set_index("seed")
                if not len(r):
                    continue
                cells = []
                for metric in ("prequential_gmean", "positive_recall", "precision"):
                    d = (r[metric] - kf[metric]).dropna()
                    cells.append(f"{spread(d)} ({int((d > 1e-9).sum())} / {int((d < -1e-9).sum())})")
                out.append(f"| {name} | {k:,} | " + " | ".join(cells) + " |")
        out.append("")
    Path("results/followup_f2.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("written results/followup_f2.md")


def f2_r7_change() -> None:
    """How much the audit fix R7 changed C at k > 0: rerun (f2_r7/) against before (f2/)."""
    rows = []
    for stream, variant, setting, k, seed in f2_tasks():
        if variant != "C" or not k:
            continue
        meta = load_meta(STEP4_FULL, stream, seed)
        runs = {}
        for when, before in (("before", True), ("after", False)):
            with open(f2_path(stream, variant, setting, k, seed, before_fix=before), "rb") as f:
                runs[when] = pickle.load(f)
            if runs[when]["error"]:
                raise SystemExit(f"run failed: {f2_path(stream, variant, setting, k, seed, before_fix=before)}")
        scores = {when: score_run(meta, r) for when, r in runs.items()}
        rows.append(dict(stream=stream, setting=setting, delay=k, seed=seed,
                         rows_differing=int((runs["before"]["predictions"] != runs["after"]["predictions"]).sum()),
                         **{f"d_{m}": scores["after"][m] - scores["before"][m] for m in ("prequential_gmean", "positive_recall", "precision")},
                         replacements_before=scores["before"]["replacements"], replacements_after=scores["after"]["replacements"]))  # fmt: skip
    df = pd.DataFrame(rows)
    df.to_csv("results/followup_f2_r7_change.csv", index=False)
    out = ["# Follow-up F2: change made by the audit fix R7", "",
           "C at k > 0, rerun after the fix (new members' recall weights and ranking are no longer updated with votes cast by the "
           "members they replaced, on batches predicted before the replacement), against the runs made before it. "
           "Seeds 100-114; median [min, max] over 15 replays; after − before (replays higher / lower).", "",
           "| Stream | C at | k | Rows with a different prediction | G-mean | Recall | Precision | Replacements before → after (median) |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (stream, setting, k), r in df.groupby(["stream", "setting", "delay"], sort=False):
        cells = [f"{spread(r[f'd_{m}'], 4)} ({int((r[f'd_{m}'] > 1e-9).sum())} / {int((r[f'd_{m}'] < -1e-9).sum())})"
                 for m in ("prequential_gmean", "positive_recall", "precision")]  # fmt: skip
        out.append(f"| {stream} | {'1:1' if setting == 'R1' else '1:20'} | {k:,} | {spread(r.rows_differing, 0)} | " + " | ".join(cells)
                   + f" | {r.replacements_before.median():.0f} → {r.replacements_after.median():.0f} |")  # fmt: skip
    Path("results/followup_f2_r7_change.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("written results/followup_f2_r7_change.md, .csv")


def f2_record(stream, variant, setting, k, seed) -> dict:
    """A saved F2 run. Only KF50 at k = 0 on seeds other than 100 is Step 4's run (it
    was not rerun); any other missing run is an error, never replaced by k = 0."""
    if variant == "KF50" and k == 0 and seed != 100:
        return f2_reference(stream, variant, setting, seed) | dict(variant="KF50")
    path = f2_path(stream, variant, setting, k, seed)
    if not path.exists():
        raise SystemExit(f"F2 run missing: {path} (run f2-run first)")
    with open(path, "rb") as f:
        return pickle.load(f)


def f2_bursts() -> None:
    """Test of the burst explanation on cic_thinned, from the saved predictions only.

    Blocks are Step 4's: each attack type with scored flows. Length = rows from its
    first to its last scored flow. Predictions fixed before looking: (a) the recall
    lost to a delay is larger for blocks shorter than k; (b) within a block, flows in
    the first k rows after its first flow lose more recall than later flows."""
    stream, rows = "cic_thinned", []
    for seed in FULL_SEEDS:
        meta = load_meta(STEP4_FULL, stream, seed)
        kind, warm = meta["kind"], meta["warmup"]
        for method in ("A", "C", "KF50"):
            for k in F2_DELAYS:
                p = f2_record(stream, method, "R1", k, seed)["predictions"]
                for code, name in enumerate(meta["kind_names"], start=1):
                    flows = np.flatnonzero(kind == code)
                    flows = flows[flows >= warm]
                    if not len(flows):
                        continue
                    hit = p[flows] == 1
                    row = dict(seed=seed, method=method, delay=k, block=name, flows=len(flows),
                               length=int(flows[-1] - flows[0] + 1), recall=float(hit.mean()))  # fmt: skip
                    for d in F2_DELAYS[1:]:  # recall on flows within the first d rows of the block, and after
                        early = flows - flows[0] < d
                        row[f"early{d}"] = float(hit[early].mean())
                        row[f"late{d}"] = float(hit[~early].mean()) if (~early).any() else np.nan
                        row[f"n_late{d}"] = int((~early).sum())
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv("results/followup_f2_bursts.csv", index=False)
    base = df[df.delay == 0].set_index(["seed", "method", "block"])
    out = ["| Method | k | Blocks shorter than k: recall loss | Blocks at least k long: recall loss | "
           "Early flows (first k rows of a block): loss | Later flows: loss |", "|---|---|---|---|---|---|"]  # fmt: skip
    summary = {}
    for method in ("A", "C", "KF50"):
        for k in F2_DELAYS[1:]:
            cur = df[(df.method == method) & (df.delay == k)].set_index(["seed", "method", "block"])
            loss = base.loc[cur.index, "recall"] - cur["recall"]
            short = cur["length"] < k
            early = base.loc[cur.index, f"early{k}"] - cur[f"early{k}"]
            late = (base.loc[cur.index, f"late{k}"] - cur[f"late{k}"]).dropna()
            cells = [loss[short], loss[~short], early, late]
            summary[(method, k)] = [float(c.median()) if len(c) else np.nan for c in cells]
            out.append(f"| {method} | {k:,} | " + " | ".join(f"{spread(c)} (n = {len(c)})" if len(c) else "none" for c in cells) + " |")
    Path("results/followup_f2_bursts.md").write_text(
        "# Follow-up F2: per-block attack recall on cic_thinned (saved predictions only)\n\n"
        "Recall loss = recall at k = 0 minus recall at k, paired by replay and block; median [min, max] "
        "over (replay, block) pairs.\n\n" + "\n".join(out) + "\n", encoding="utf-8")  # fmt: skip
    f2_bursts_figure(df)
    print("written results/followup_f2_bursts.md, .csv, .png")


def f2_bursts_figure(df, path="results/followup_f2_bursts.png", title=True) -> None:
    """Per-block attack recall against block length; `df` is the table saved as results/followup_f2_bursts.csv.

    The defaults draw the results figure; the report passes its own path and no title."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    ink, muted, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    shades = {0: ("#8fbcf2", "o", 0.93), 10_000: ("#2a7de1", "s", 1.0), 50_000: ("#0b3d7a", "^", 1.075)}  # x nudge, so points do not hide
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, method in zip(axes, ("A", "C", "KF50")):
        part = df[df.method == method]
        for k, (colour, marker, nudge) in shades.items():
            g = part[part.delay == k].groupby("block").agg(length=("length", "median"), recall=("recall", "median"),
                                                          lo=("recall", "min"), hi=("recall", "max"))  # fmt: skip
            g = g.sort_values("length")
            ax.errorbar(g.length * nudge, g.recall, yerr=[g.recall - g.lo, g.hi - g.recall], fmt=marker, ms=7, color=colour,
                        ecolor=colour, elinewidth=1, alpha=0.9, label=f"k = {k:,}", mec="white", mew=1)  # fmt: skip
        for k in F2_DELAYS[1:]:
            ax.axvline(k, color=muted, lw=1, ls=":")
            ax.text(k, 1.03, f"{k:,}", color=muted, fontsize=8, ha="center", transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xticks([5_000, 10_000, 20_000, 50_000])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(method, loc="left", color=ink, fontsize=11)
        ax.set_xlabel("Block length (rows from first to last scored flow)", color=ink)
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=muted)
    axes[0].set_ylabel("Attack recall in the block", color=ink)
    axes[0].set_ylim(-0.03, 1.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    if title:
        fig.suptitle("Follow-up F2: attack recall per attack block on cic_thinned, by label delay k "
                     "(median and range over 15 replays; dotted lines mark k)", color=ink, fontsize=11, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Follow-up experiments")
    parser.add_argument("stage", choices=["f1-build", "f1-tune", "f1-final", "f1-report", "f1-figure", "f2-check", "f2-run", "f2-report", "f2-bursts", "f2-r7-change"])
    args = parser.parse_args()
    {"f1-build": f1_build, "f1-tune": f1_tune, "f1-final": f1_final, "f1-report": f1_report, "f1-figure": f1_figure,
     "f2-check": f2_check, "f2-run": f2_run, "f2-report": f2_report, "f2-bursts": f2_bursts, "f2-r7-change": f2_r7_change}[args.stage]()


if __name__ == "__main__":
    main()
