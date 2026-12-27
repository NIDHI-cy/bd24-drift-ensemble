"""Follow-up F3: votes computed on real Spark executors equal the driver's votes.
Needs PySpark, so it runs inside the Spark image only (skipped elsewhere):

    docker compose run --rm --no-deps spark sh -c 'export PYTHONPATH=/app:/opt/spark/python:$(ls /opt/spark/python/lib/py4j-*.zip); python3 -m pytest -q -p no:cacheprovider tests/test_f3_spark.py'
"""

import datetime

import numpy as np
import pytest

pyspark = pytest.importorskip("pyspark")

from bd24.core.pipeline import Pipeline  # noqa: E402
from bd24.runners.codec import encode  # noqa: E402
from bd24.runners.spark import executor_votes  # noqa: E402
from test_runner import config, drifting  # noqa: E402


@pytest.mark.parametrize("cores", [1, 2, 4])
def test_executor_votes_equal_driver_votes(cores):
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.master(f"local[{cores}]").config("spark.ui.enabled", "false").getOrCreate()
    try:
        X, y, _ = drifting(n=4_000)
        X = X.astype(np.float32)
        p = Pipeline(config("C"))
        for start in range(0, 3_000, 1_000):
            p.warm_up(X[start : start + 1_000], y[start : start + 1_000])
        rows = np.random.default_rng(0).permutation(np.arange(3_000, 4_000))
        now = datetime.datetime(2026, 12, 27)
        df = spark.createDataFrame([(v, now) for v in encode(rows, y[rows], X[rows])], "value binary, timestamp timestamp")
        seq, y_out, X_out, ts, votes, _ = executor_votes(spark, df, p.members, cores)
        expected = p.predict_members(X_out)
        assert sorted(seq) == list(range(3_000, 4_000)) and len(ts) == 1_000
        assert np.array_equal(y_out, y[seq]) and np.array_equal(X_out, X[seq])
        assert votes.shape == expected.shape and np.array_equal(votes, expected)
    finally:
        spark.stop()
