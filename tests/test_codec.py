import numpy as np
import pytest

from bd24.runners.codec import HEADER, decode, encode, topic_name


def test_round_trip_keeps_exact_float32_bits_and_order():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 79)).astype(np.float32)
    X[3, 5], X[4, 6] = np.float32(1e-38), np.float32(-0.0)
    y = rng.integers(0, 2, 50)
    values = encode(np.arange(1000, 1050), y, X)
    assert len(values) == 50 and all(len(v) == HEADER + 4 * 79 for v in values)
    seq, y2, X2 = decode(values)
    assert seq.tolist() == list(range(1000, 1050)) and (y2 == y).all()
    assert X2.dtype == np.float32 and X2.tobytes() == X.tobytes()


def test_decode_rejects_mixed_lengths_and_handles_empty():
    a = encode(np.arange(2), np.zeros(2), np.zeros((2, 3)))
    b = encode(np.arange(1), np.zeros(1), np.zeros((1, 4)))
    with pytest.raises(ValueError):
        decode(a + b)
    assert len(decode([])[0]) == 0


def test_topic_names():
    assert topic_name("cic_natural", 100) == "bd24.cic_natural.100"
