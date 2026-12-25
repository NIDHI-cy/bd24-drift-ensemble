"""Kafka message format of the Step 5 runners: one message per row.

value = row number (int64, little-endian) + label (int8) + features (float32 each).
Packed, no padding: 9 + 4 × features bytes. The number of features follows from
the message length, so the format needs no schema registry. Features keep their
exact float32 bits, so the Spark runner sees the same numbers as the local runner.
"""

import numpy as np

HEADER = 9  # row number + label


def row_type(n_features: int) -> np.dtype:
    return np.dtype([("seq", "<i8"), ("y", "i1"), ("x", "<f4", (n_features,))])


def encode(seq: np.ndarray, y: np.ndarray, X: np.ndarray) -> list[bytes]:
    """One bytes value per row."""
    X = np.asarray(X, dtype=np.float32)
    rows = np.empty(len(X), dtype=row_type(X.shape[1]))
    rows["seq"], rows["y"], rows["x"] = seq, y, X
    size, data = rows.dtype.itemsize, rows.tobytes()
    return [data[i : i + size] for i in range(0, len(data), size)]


def decode(values: list[bytes]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row numbers (int64), labels (int64) and features (float32), in message order."""
    if not values:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty((0, 0), np.float32)
    size = len(values[0])
    if (size - HEADER) % 4 or any(len(v) != size for v in values):
        raise ValueError("messages of different or impossible lengths")
    rows = np.frombuffer(b"".join(values), dtype=row_type((size - HEADER) // 4))
    return rows["seq"].astype(np.int64), rows["y"].astype(np.int64), rows["x"].copy()


def topic_name(stream: str, seed: int) -> str:
    return f"bd24.{stream}.{seed}"
