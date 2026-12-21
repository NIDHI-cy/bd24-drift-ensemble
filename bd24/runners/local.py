"""Replay a stream through the pipeline in plain Python, without Spark.

Order for every batch: predict, update metrics, update detectors, update vote
weights, replace members if triggered, oversample, train. No record is trained
on before it has been predicted.

Assumption: labels arrive immediately, together with their records. In fraud
detection they can take weeks, so detection and recovery would be slower.

`python -m bd24.runners.local` compares methods on a synthetic stream.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from bd24.core.pipeline import METHODS, SINGLE_SGD, VARIANTS, Config, Pipeline
from bd24.data.drift import DriftEvent, inject_drift
from bd24.data.synthetic import make_stream
from bd24.eval.recovery import recovery_time
from bd24.eval.reference import TrueChangeTrigger


@dataclass(frozen=True)
class RunResult:
    """Arrays cover the whole stream, so drift-log positions index them directly.

    Warm-up records are not scored: prediction -1, G-mean NaN.
    """

    predictions: np.ndarray
    gmean: np.ndarray
    batch_ends: np.ndarray
    recalls: np.ndarray  # (batches, classes), at each batch end
    agreement: np.ndarray  # mean pairwise member agreement in each batch
    events: list[dict]  # alarms, replacements and skipped training, in order
    seconds: np.ndarray  # processing time of each batch


def run(
    X: np.ndarray,
    y: np.ndarray,
    config: Config,
    batch_size: int = 1000,
    warmup_batches: int = 5,
    trigger=None,
) -> RunResult:
    """`trigger` replaces the detectors, for reference runs only (variant F)."""
    n = len(y)
    if batch_size < 1 or warmup_batches < 1:
        raise ValueError("batch_size and warmup_batches must be at least 1")
    if n <= batch_size * warmup_batches:
        raise ValueError("the stream ends during warm-up")

    pipeline = Pipeline(config, trigger)
    predictions = np.full(n, -1, dtype=np.int64)
    gmean = np.full(n, np.nan)
    ends, recalls, agreement = [], [], []
    for i, start in enumerate(range(0, n, batch_size)):
        batch = slice(start, min(start + batch_size, n))
        if i < warmup_batches:
            pipeline.warm_up(X[batch], y[batch])
            continue
        result = pipeline.process(X[batch], y[batch])
        predictions[batch] = result.predictions
        gmean[batch] = result.gmean
        ends.append(batch.stop)
        recalls.append(result.recalls)
        agreement.append(result.agreement)
    return RunResult(
        predictions, gmean, np.array(ends), np.array(recalls), np.array(agreement),
        pipeline.events, np.array([b["seconds"] for b in pipeline.batches]),
    )  # fmt: skip


def save_events(path: str | Path, events: list[dict], **about) -> None:
    """Write events.json: `about` describes the run, NaN becomes null.

    Every alarm has its row, detector and class (`label`). Every replacement also
    has the members replaced and their scores, and `row`, where it takes effect.
    """
    content = dict(labels="assumed to arrive immediately, with each record", **about)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(content | dict(events=events)), indent=1, allow_nan=False)
    path.write_text(text, encoding="utf-8")


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare methods on a synthetic stream")
    parser.add_argument("--rows", type=int, default=60_000)
    parser.add_argument("--minority-ratio", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, default=3)
    known = {**METHODS, "single_sgd": SINGLE_SGD, **VARIANTS}
    del known["E"]  # needs a schedule matched to variant C, see bd24.eval.final
    default = [*METHODS, "single_sgd"]
    parser.add_argument("--methods", nargs="+", choices=known, default=default)
    parser.add_argument("--out", type=Path, help="folder for one events.json per run")
    args = parser.parse_args()

    print(f"{'method':<21}{'seed':>4}{'G-mean':>9}{'min. recall':>13}  recovery after drift")
    for method in args.methods:
        for seed in range(args.seeds):
            X, y = make_stream(args.rows, minority_ratio=args.minority_ratio, seed=seed)
            drift = DriftEvent("abrupt", args.rows // 2, features=(0, 1, 2, 3))
            X, y, log = inject_drift(X, y, [drift], seed=seed)
            config = Config(seed=seed, **known[method])
            result = run(X, y, config, trigger=TrueChangeTrigger(log) if method == "F" else None)
            if args.out:
                about = dict(method=method, config=asdict(config), true_drifts=[asdict(e) for e in log])
                save_events(args.out / f"{method}_{seed}" / "events.json", result.events, **about)
            recovery = recovery_time(result.gmean, log[0].start)
            print(
                f"{method:<21}{seed:>4}{np.nanmean(result.gmean):>9.3f}"
                f"{np.nanmean(result.recalls[:, 1]):>13.3f}"
                f"  {recovery.status} {'' if recovery.records is None else recovery.records}"
            )


if __name__ == "__main__":
    main()
