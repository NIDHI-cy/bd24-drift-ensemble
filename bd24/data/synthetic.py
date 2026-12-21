"""Synthetic imbalanced stream with a known, stationary concept."""

import numpy as np


def make_stream(
    n: int,
    n_features: int = 8,
    n_informative: int = 4,
    minority_ratio: float = 0.05,
    separation: float = 2.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) in stream order; class 1 is the minority.

    Both classes are unit Gaussians. The minority mean is shifted on the first
    `n_informative` features by a different amount per feature, so permuting
    those features genuinely changes the concept.
    """
    if not 2 <= n_informative <= n_features:
        raise ValueError("need 2 <= n_informative <= n_features")
    n_minority = round(n * minority_ratio)
    if not 0 < n_minority < n:
        raise ValueError("minority_ratio must leave at least one row in each class")

    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.int64)
    y[:n_minority] = 1
    rng.shuffle(y)

    shift = np.zeros(n_features)
    shift[:n_informative] = separation * np.linspace(1, -1, n_informative)
    X = rng.normal(size=(n, n_features)) + y[:, None] * shift
    return X, y
