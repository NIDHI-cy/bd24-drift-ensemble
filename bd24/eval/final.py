"""Final experiments of Step 3. The rules are in docs/ANALYSIS_PLAN.md.

    python -m bd24.eval.final schedule   # variant E's schedule, from C on seeds 0-7
    python -m bd24.eval.final rehearse   # everything on two tuning seeds, separate files
    python -m bd24.eval.final run --confirm   # seeds 100-114, once, after approval
    python -m bd24.eval.final report

Results: results/final_{runs,summary,pairs}.csv and results/final_*.png.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from bd24.eval.detection import TUNING_SEEDS
from bd24.eval.experiment import (
    DATA,
    SCHEDULE_FILE,
    interval,
    is_drift,
    load,
    paired,
    result_file,
    run_all,
    score_all,
    stream_of,
    write_csv,
)
from bd24.eval.headroom import BATCH, CONCEPTS, KINDS, ROWS

FINAL_SEEDS = range(100, 115)
REHEARSAL_SEEDS = (0, 1)
VARIANTS = ("A", "A10", "B", "C", "D", "E", "F", "G", "H", "S")
PRIMARY = "gmean_after"
MAIN_PAIRS = (("C", "A"), ("C", "H"), ("C", "S"), ("C", "A10"), ("H", "A"))
OTHER_PAIRS = (("C", "B"), ("C", "D"), ("C", "E"), ("C", "F"), ("G", "C"))
SECONDARY = (
    "gmean_before", "gmean_lowest", "gmean_overall", "prequential_gmean", "minority_recall",
    "gmean_lost_vs_a", "recovery_minority",
)  # fmt: skip
EQUAL = 0.005  # differences entirely within this margin count as practically equal
STREAMS = (*((k, s) for s, k in product(CONCEPTS, KINDS)), ("imbalance", "-"), ("none", "-"))


def make_schedule(workers: int) -> None:
    """Variant E replaces as often as C does on the drift streams, on average."""
    folder = DATA / "schedule"
    streams = tuple(s for s in STREAMS if is_drift(s[0]))
    run_all([(folder, "C", r, s, streams) for r, s in product(sorted(ROWS), TUNING_SEEDS)], workers)
    schedule = {}
    for ratio in ROWS:
        records = [r for r in load(folder, ["C"], TUNING_SEEDS) if r["minority_ratio"] == ratio]
        events = [e for r in records for e in r["events"]]
        count = sum(e["type"] == "replacement" for e in events)
        lags = [e["row"] - e["used_change_row"] for e in events if e["type"] == "alarm" and e["kind"] == "error"]
        rows = sum(len(r["batches"]) for r in records) * BATCH
        schedule[str(ratio)] = dict(
            interval=round(rows / count), lag=round(float(np.mean(lags))),
            replacements_of_c_per_run=round(count / len(records), 2),
        )  # fmt: skip
    SCHEDULE_FILE.parent.mkdir(exist_ok=True)
    SCHEDULE_FILE.write_text(json.dumps(schedule, indent=2) + "\n")
    print(SCHEDULE_FILE.read_text())


def across_drifts(runs: list[dict], first: str, second: str, ratio: float, metric: str) -> dict:
    """Paired differences of each seed's mean over the drift streams."""
    means = {}
    for variant in (first, second):
        for r in runs:
            if r["variant"] == variant and r["minority_ratio"] == ratio and is_drift(r["drift"]):
                means.setdefault((variant, r["seed"]), []).append(r[metric])
    seeds = sorted({s for _, s in means})
    return interval([np.mean(means[first, s]) - np.mean(means[second, s]) for s in seeds])


def verdict(low: float, high: float) -> str:
    words = ["better"] if low > 0 else ["worse"] if high < 0 else []
    if -EQUAL < low and high < EQUAL:
        words.append("practically equal")
    return ", ".join(words) or "inconclusive"


def summarise(runs: list[dict]) -> list[dict]:
    """Mean, standard deviation and count of every metric, per variant and stream."""
    rows = []
    for stream, variant in product(dict.fromkeys(map(stream_of, runs)), VARIANTS):
        part = [r for r in runs if stream_of(r) == stream and r["variant"] == variant]
        row = dict(zip(("minority_ratio", "drift", "severity"), stream)) | dict(variant=variant)
        status = [r["recovery_status"] for r in part]
        row |= {s: status.count(s) for s in ("recovered", "no_drop", "not_recovered")}
        for metric in part[0]:
            # missed drifts have no delay and unrecovered seeds no recovery time
            values = [r[metric] for r in part if r[metric] is not None]
            if metric != "seed" and metric not in row and not any(isinstance(v, str) for v in values):
                row |= {
                    metric: float(np.mean(values)) if values else None,
                    f"{metric}_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    f"{metric}_n": len(values),
                }
        rows.append(row)
    return rows


def report(folder: Path, seeds, prefix: str) -> None:
    records = load(folder, VARIANTS, seeds)
    runs = score_all(records)
    write_csv(Path(f"results/{prefix}_runs.csv"), runs)
    write_csv(Path(f"results/{prefix}_summary.csv"), summarise(runs))

    pairs = []
    for (first, second), ratio in product(MAIN_PAIRS + OTHER_PAIRS, ROWS):
        name = dict(pair=f"{first}-{second}", main=(first, second) in MAIN_PAIRS, minority_ratio=ratio)
        pooled = across_drifts(runs, first, second, ratio, PRIMARY)
        pairs.append(name | dict(drift="all drifts", severity="-", metric=PRIMARY) | pooled)
        for (kind, severity), metric in product(STREAMS, (PRIMARY, *SECONDARY)):
            result = paired(runs, first, second, (ratio, kind, severity), metric)
            pairs.append(name | dict(drift=kind, severity=severity, metric=metric) | result)
    write_csv(Path(f"results/{prefix}_pairs.csv"), pairs)

    print("Primary metric: mean G-mean after the drift, mean +/- std over seeds")
    for stream in dict.fromkeys(map(stream_of, runs)):
        cells = []
        for variant in VARIANTS:
            values = [r[PRIMARY] for r in runs if stream_of(r) == stream and r["variant"] == variant]
            cells.append(f"{variant} {np.mean(values):.3f}+/-{np.std(values, ddof=1):.3f}")
        print(" ", *stream, "|", "  ".join(cells))
    print("\nDifference in the primary metric, 95% interval, seeds won/lost")
    for p in pairs:
        if p["metric"] == PRIMARY:
            print(f"  {p['pair']:<7}{p['minority_ratio']:<6} {p['drift']:<11}{p['severity']:<7}"
                  f"{p['mean']:+.4f} [{p['low']:+.4f}, {p['high']:+.4f}]  {p['higher']}/{p['lower']}"
                  f"  {verdict(p['low'], p['high'])}")  # fmt: skip
    plot(records, prefix)


def plot(records: list[dict], prefix: str, shown=("A", "H", "C", "S")) -> None:
    """Mean G-mean over time per stream; true drift shaded, alarms of C as ticks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = dict(zip(shown, ("#7f7f7f", "#0072B2", "#D55E00", "#009E73")))
    for ratio in ROWS:
        fig, axes = plt.subplots(5, 2, figsize=(12, 14), sharey=True, constrained_layout=True)
        for ax, (kind, severity) in zip(axes.flat, STREAMS):
            part = [r for r in records if stream_of(r) == (ratio, kind, severity)]
            for variant in shown:
                traces = [r["probe"] for r in part if r["variant"] == variant]
                # an imbalance shift drops rows, so stream lengths differ by seed
                shortest = min(map(len, traces))
                traces = [t[:shortest] for t in traces]
                x = np.arange(shortest) * BATCH / 1000
                ax.plot(x, np.mean(traces, axis=0), color=colours[variant], label=variant, lw=1.2)
            if kind != "none":
                ax.axvline(part[0]["start"] / 1000, color="black", ls="--", lw=1, label="true drift")
                ax.axvspan(part[0]["start"] / 1000, part[0]["end"] / 1000, color="black", alpha=0.08)
            alarms = [e["row"] / 1000 for r in part if r["variant"] == "C"
                      for e in r["events"] if e["type"] == "alarm" and e["kind"] == "error"]  # fmt: skip
            ax.plot(alarms, np.full(len(alarms), 0.03), "|", color=colours["C"], ms=9,
                    label="alarms of C (all seeds)", transform=ax.get_xaxis_transform())  # fmt: skip
            ax.set_title(f"{kind} {severity}".removesuffix(" -"))
            ax.set_xlabel("rows (thousands)")
            ax.set_ylabel("G-mean on fresh records")
        axes.flat[0].legend(fontsize=8, loc="lower left")
        fig.suptitle(f"Mean over seeds, {ratio:.1%} minority")
        fig.savefig(f"results/{prefix}_gmean_{ratio}.png", dpi=110)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Final experiments of Step 3")
    parser.add_argument("stage", choices=("schedule", "rehearse", "run", "report"))
    parser.add_argument("--confirm", action="store_true", help="needed to use the final seeds")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.stage == "schedule":
        make_schedule(args.workers)
        return
    rehearsal = args.stage == "rehearse"
    folder, seeds, prefix = DATA / "final", FINAL_SEEDS, "final"
    if rehearsal:
        folder, seeds, prefix = DATA / "rehearsal", REHEARSAL_SEEDS, "rehearsal"
    if args.stage == "run" and not args.confirm:
        parser.error("the final seeds may be used only once: add --confirm")
    if args.stage != "report":
        tasks = [(folder, v, r, s, STREAMS) for r, v, s in product(sorted(ROWS), VARIANTS, seeds)]
        # finished runs are kept, so an interrupted run can be continued
        run_all([t for t in tasks if not result_file(folder, t[1], t[2], t[3]).exists()], args.workers)
    report(folder, seeds, prefix)


if __name__ == "__main__":
    main()
