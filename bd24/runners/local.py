"""Replay a stream through the pipeline in plain Python, without Spark.

`python -m bd24.runners.local` compares the methods on a synthetic stream.
"""

import argparse
from dataclasses import dataclass

import numpy as np

from bd24.core.pipeline import METHODS, SINGLE_SGD, Config, Pipeline
from bd24.data.drift import DriftEvent, inject_drift
from bd24.data.synthetic import make_stream
from bd24.eval.recovery import recovery_time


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


def run(
    X: np.ndarray,
    y: np.ndarray,
    config: Config,
    batch_size: int = 1000,
    warmup_batches: int = 5,
) -> RunResult:
    n = len(y)
    if batch_size < 1 or warmup_batches < 1:
        raise ValueError("batch_size and warmup_batches must be at least 1")
    if n <= batch_size * warmup_batches:
        raise ValueError("the stream ends during warm-up")

    pipeline = Pipeline(config)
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
        predictions, gmean, np.array(ends), np.array(recalls), np.array(agreement)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare methods on a synthetic stream")
    parser.add_argument("--rows", type=int, default=60_000)
    parser.add_argument("--minority-ratio", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    print(f"{'method':<21}{'seed':>4}{'G-mean':>9}{'min. recall':>13}  recovery after drift")
    for method, settings in {**METHODS, "single_sgd": SINGLE_SGD}.items():
        for seed in range(args.seeds):
            X, y = make_stream(args.rows, minority_ratio=args.minority_ratio, seed=seed)
            drift = DriftEvent("abrupt", args.rows // 2, features=(0, 1, 2, 3))
            X, y, log = inject_drift(X, y, [drift], seed=seed)
            result = run(X, y, Config(seed=seed, **settings))
            recovery = recovery_time(result.gmean, log[0].start)
            print(
                f"{method:<21}{seed:>4}{np.nanmean(result.gmean):>9.3f}"
                f"{np.nanmean(result.recalls[:, 1]):>13.3f}"
                f"  {recovery.status} {'' if recovery.records is None else recovery.records}"
            )


if __name__ == "__main__":
    main()
