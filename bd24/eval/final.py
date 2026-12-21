"""Final experiments of Step 3. The rules are in docs/ANALYSIS_PLAN.md.

    python -m bd24.eval.final schedule   # variant E's schedule, from C on seeds 0-7
    python -m bd24.eval.final rehearse   # everything on two tuning seeds, separate files
    python -m bd24.eval.final run --confirm   # seeds 100-114, once, after approval
    python -m bd24.eval.final report

Results: results/final_{runs,summary,averages,streams}.csv, final_tables.md,
final_provenance.json and final_gmean_*.png.
"""

import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from bd24.eval.detection import TUNING_SEEDS
from bd24.eval.experiment import (
    DATA,
    SCHEDULE_FILE,
    holm,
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
VARIANTS = ("N", "A", "A10", "B", "C", "D", "E", "F", "G", "H", "S")
PRIMARY = "gmean_after"
FAMILIES = {  # Holm's correction is applied within each of the first two, over both ratios
    "headline": (("C", "A"), ("C", "H"), ("C", "S"), ("C", "A10"), ("H", "A")),
    "secondary": (("C", "B"), ("C", "E"), ("C", "D")),
    "descriptive": (("A", "N"), ("C", "F"), ("G", "C")),
}
WHOLE = "gmean_overall"  # used instead on streams without a drift
OTHER_METRICS = (
    "gmean_before", "gmean_lowest", WHOLE, "prequential_gmean", "minority_recall",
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


def verdict(low: float, high: float, adjusted_p: float) -> str:
    """The labels of the analysis plan; `low` and `high` are not adjusted."""
    if -EQUAL < low and high < EQUAL:
        return "consistent but negligible difference" if adjusted_p < 0.05 else "practically equal"
    if adjusted_p < 0.05:
        return "better" if low + high > 0 else "worse"
    return "inconclusive"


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


def compare(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Averages over the drift streams, with labels, and every single stream."""
    averages, single = [], []
    for family, pairs in FAMILIES.items():
        rows = []
        for (first, second), ratio in product(pairs, sorted(ROWS, reverse=True)):
            name = dict(family=family, pair=f"{first}-{second}", minority_ratio=ratio)
            rows.append(name | across_drifts(runs, first, second, ratio, PRIMARY))
            for (kind, severity), metric in product(STREAMS, (PRIMARY, *OTHER_METRICS)):
                result = paired(runs, first, second, (ratio, kind, severity), metric)
                single.append(name | dict(drift=kind, severity=severity, metric=metric) | result)
        if family != "descriptive":
            for row, p in zip(rows, holm([row["p"] for row in rows])):
                row |= dict(holm_p=p, label=verdict(row["low"], row["high"], p))
        averages += rows
    return averages, single


def adopt_g(single: list[dict]) -> bool:
    """G-C on whole-stream G-mean: above 0 on the shift, at most 0.001 worse without drift."""
    rows = [r for r in single if r["pair"] == "G-C" and r["metric"] == WHOLE]
    shift = [r["low"] > 0 for r in rows if r["drift"] == "imbalance"]
    steady = [r["mean"] >= -0.001 for r in rows if r["drift"] == "none"]
    return all(shift + steady)


def report(folder: Path, seeds, prefix: str) -> None:
    records = load(folder, VARIANTS, seeds)
    provenance = json.loads((folder / "provenance.json").read_text())
    runs = [r | dict(commit=provenance["commit"][:12]) for r in score_all(records)]
    averages, single = compare(runs)
    write_csv(Path(f"results/{prefix}_runs.csv"), runs)
    write_csv(Path(f"results/{prefix}_summary.csv"), summarise(runs))
    write_csv(Path(f"results/{prefix}_averages.csv"), averages)
    write_csv(Path(f"results/{prefix}_streams.csv"), single)
    Path(f"results/{prefix}_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    text = tables(runs, averages, single)
    Path(f"results/{prefix}_tables.md").write_text(text, encoding="utf-8")
    print(text)
    plot(records, prefix)


def tables(runs: list[dict], averages: list[dict], single: list[dict]) -> str:
    """Markdown tables; the per-stream table always follows the averages."""
    lines = []

    def table(title, header, rows):
        lines.extend(["", f"## {title}", "", "| " + " | ".join(header) + " |", "|---" * len(header) + "|"])
        lines.extend("| " + " | ".join(row) + " |" for row in rows)

    def cell(r):
        return f"{r['mean']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] {r['higher']}/{r['lower']}"

    streams = [(k, s) for k, s in STREAMS if is_drift(k)]
    titles = {
        "headline": "Headline comparisons", "secondary": "Secondary comparisons",
        "descriptive": "Descriptive comparisons (no test, no label)",
    }  # fmt: skip
    for family, title in titles.items():
        part = [r for r in averages if r["family"] == family]
        table(
            f"{title}: G-mean after the drift, averaged over the 8 drift streams",
            ["Pair", "Minority", "Difference [95% interval]", "Seeds higher/lower", "Holm p", "Label"],
            [
                [r["pair"], f"{r['minority_ratio']:.1%}", f"{r['mean']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]",
                 f"{r['higher']}/{r['lower']}", f"{r['holm_p']:.2g}" if "holm_p" in r else "-", r.get("label", "-")]
                for r in part
            ],
        )  # fmt: skip
        pairs = list(dict.fromkeys(r["pair"] for r in part))
        for metric, chosen, name in (
            (PRIMARY, streams, "the same, per stream (descriptive)"),
            (WHOLE, STREAMS[len(streams):], "whole-stream G-mean without a drift (descriptive)"),
        ):  # fmt: skip
            found = {
                (r["pair"], r["minority_ratio"], r["drift"], r["severity"]): r
                for r in single if r["metric"] == metric
            }  # fmt: skip
            table(
                f"{title}: {name}", ["Minority", "Stream", *pairs],
                [
                    [f"{ratio:.1%}", f"{k} {s}".removesuffix(" -"), *(cell(found[p, ratio, k, s]) for p in pairs)]
                    for ratio in sorted(ROWS, reverse=True) for k, s in chosen
                ],
            )  # fmt: skip

    def levels(metric, chosen, digits=3):
        for ratio, (k, s) in product(sorted(ROWS, reverse=True), chosen):
            row = [f"{ratio:.1%}", f"{k} {s}".removesuffix(" -")]
            for v in VARIANTS:
                values = [r[metric] for r in runs if stream_of(r) == (ratio, k, s) and r["variant"] == v]
                row.append(f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}")
            yield row

    header = ["Minority", "Stream", *VARIANTS]
    steady = STREAMS[len(streams):]  # fmt: skip
    table("G-mean after the drift, mean ± std", header, levels(PRIMARY, streams))
    table("G-mean before the drift, mean ± std", header, levels("gmean_before", streams[:1]))
    table("Whole-stream G-mean without a drift, mean ± std", header, levels(WHOLE, steady))
    table("False alarms per run without a drift", header, levels("false_alarms", steady, 2))
    table("Replacements per run without a drift", header, levels("replacements", steady, 2))
    lines += ["", f"Variant G meets its adoption rule: {'yes' if adopt_g(single) else 'no'}."]
    return "\n".join(lines).strip() + "\n"


def record_provenance(folder: Path, rehearsal: bool) -> None:
    """Commit, versions and platform. The final run needs a clean, unchanged commit."""

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()

    path, commit = folder / "provenance.json", git("rev-parse", "HEAD")
    if not rehearsal:
        if git("status", "--porcelain"):
            raise SystemExit("commit everything before using the final seeds")
        if path.exists() and json.loads(path.read_text())["commit"] != commit:
            raise SystemExit(f"{folder} holds runs of another commit; rerun all variants instead")
    folder.mkdir(parents=True, exist_ok=True)
    packages = {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "river")}
    about = dict(commit=commit, tags=git("tag", "--points-at", "HEAD").split(), rehearsal=rehearsal)
    about |= dict(python=platform.python_version(), platform=platform.platform(), packages=packages)
    path.write_text(json.dumps(about, indent=2))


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
        record_provenance(folder, rehearsal)
        tasks = [(folder, v, r, s, STREAMS) for r, v, s in product(sorted(ROWS), VARIANTS, seeds)]
        # finished runs are kept, so an interrupted run can be continued
        run_all([t for t in tasks if not result_file(folder, t[1], t[2], t[3]).exists()], args.workers)
    report(folder, seeds, prefix)


if __name__ == "__main__":
    main()
