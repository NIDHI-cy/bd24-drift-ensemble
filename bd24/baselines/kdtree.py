"""Batch KD-tree baselines from Sleeman et al. (2024), reimplemented in Python.

A reimplementation of the paper's Algorithms 1-4, checked against the authors'
Scala code (github.com/fsleeman/spark-knn, Apache-2.0; no code copied).

- `KDTreeSMOTE` (Algorithms 2-4): one tree per class to be oversampled, split at
  the median of the feature with the smallest standard deviation in the node,
  using only features with more than two distinct values. The leaves (at most
  `leaf_size` records) are clusters. Each new record is the mean of 5 records
  drawn with replacement from one leaf chosen uniformly at random, until the
  class is as large as the largest class.
- `KDTreeClassifier` (Algorithm 1): features taken in turn, split at the median,
  each side keeping a buffer of 25% of the node around it, no backtracking: one
  leaf is searched by brute force and the k nearest records vote.
- `KDTreeBaseline`: KD-tree SMOTE, then a random forest (the paper's own pairing)
  or the KD-tree classifier (our combination).

The class to oversample is the smaller one; the positive class does not change.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier

SMOTE_LEAF = 64  # the paper's leaf size for KD-tree SMOTE
N_AVERAGED = 5  # records averaged into one new record
K = 5  # neighbours, as in all of the paper's experiments
CLASSIFIER_LEAF = 100  # leaf size of the KD-tree classifier: the authors' code default
BUFFER = 0.25  # share of a node's records copied into the other side
# The paper names no random-forest settings, so scikit-learn is set to Spark ML's
# defaults. It is not Spark ML: Spark bins continuous features (maxBins = 32) and
# draws Poisson bootstraps; scikit-learn tries every threshold.
FOREST = dict(n_estimators=20, max_depth=5, max_features="sqrt", bootstrap=True)


class KDTreeSMOTE:
    def __init__(self, leaf_size: int = SMOTE_LEAF, n_averaged: int = N_AVERAGED, seed: int = 0):
        self.leaf_size, self.n_averaged = leaf_size, n_averaged
        self.rng = np.random.default_rng(seed)

    def leaves(self, X: np.ndarray) -> list[np.ndarray]:
        """Row indices of each leaf, left to right; together a partition of X."""
        axes = np.flatnonzero([len(np.unique(X[:, j])) > 2 for j in range(X.shape[1])])
        if len(axes) == 0:
            return [np.arange(len(X))]
        out, stack = [], [np.arange(len(X))]
        while stack:
            rows = stack.pop()
            if len(rows) == 0:
                continue
            if len(rows) <= self.leaf_size:
                out.append(rows)
                continue
            axis = axes[np.argmin(X[np.ix_(rows, axes)].std(axis=0))]  # first on ties
            rows = rows[np.argsort(X[rows, axis], kind="stable")]
            middle = len(rows) // 2
            stack += [rows[middle:], rows[:middle]]  # left is popped first
        return out

    def resample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Originals first, then new records of every smaller class."""
        classes, counts = np.unique(y, return_counts=True)
        parts_X, parts_y = [X], [y]
        for c, n in zip(classes, counts):
            missing = counts.max() - n
            if missing == 0:
                continue
            own = X[y == c]
            leaves = self.leaves(own)
            sizes = np.array([len(leaf) for leaf in leaves])
            flat, starts = np.concatenate(leaves), np.concatenate([[0], np.cumsum(sizes)[:-1]])
            chosen = self.rng.integers(len(leaves), size=missing)
            picks = (self.rng.random((missing, self.n_averaged)) * sizes[chosen, None]).astype(int)
            members = flat[starts[chosen, None] + picks]
            parts_X.append(own[members].mean(axis=1))
            parts_y.append(np.full(missing, c, dtype=y.dtype))
        return np.concatenate(parts_X), np.concatenate(parts_y)


class KDTreeClassifier:
    def __init__(self, leaf_size: int = CLASSIFIER_LEAF, k: int = K, buffer: float = BUFFER):
        self.leaf_size, self.k, self.buffer = leaf_size, k, buffer

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KDTreeClassifier":
        self.X_, self.y_ = np.ascontiguousarray(X, dtype=np.float32), np.asarray(y)
        # node arrays: axis (-1 = leaf), median, children, leaf number
        self.axis_, self.median_, self.left_, self.right_, self.leaf_ = [], [], [], [], []
        self.leaves_ = []
        stack = [(np.arange(len(y)), 0, None, None)]  # rows, axis, parent, is_left
        while stack:
            rows, axis, parent, is_left = stack.pop()
            node = len(self.axis_)
            if parent is not None:
                (self.left_ if is_left else self.right_)[parent] = node
            self.left_.append(-1), self.right_.append(-1)
            if len(rows) <= self.leaf_size:
                self.axis_.append(-1), self.median_.append(0.0), self.leaf_.append(len(self.leaves_))
                self.leaves_.append(rows)
                continue
            rows = rows[np.argsort(self.X_[rows, axis], kind="stable")]
            middle = len(rows) // 2
            self.axis_.append(axis), self.median_.append(float(self.X_[rows[middle], axis])), self.leaf_.append(-1)
            spill = int(middle * self.buffer)
            nxt = (axis + 1) % self.X_.shape[1]
            stack.append((rows[middle - spill :], nxt, node, False))
            stack.append((rows[: middle + spill], nxt, node, True))
        for name in ("axis_", "left_", "right_", "leaf_"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int64))
        self.median_ = np.asarray(self.median_)
        return self

    def leaf_of(self, X: np.ndarray) -> np.ndarray:
        """Leaf reached by each query: left when below the median, else right."""
        node = np.zeros(len(X), dtype=np.int64)
        inner = self.axis_[node] >= 0
        while inner.any():
            i = np.flatnonzero(inner)
            n = node[i]
            go_left = X[i, self.axis_[n]] < self.median_[n]
            node[i] = np.where(go_left, self.left_[n], self.right_[n])
            inner[i] = self.axis_[node[i]] >= 0
        return self.leaf_[node]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        leaves, out = self.leaf_of(X), np.empty(len(X), dtype=self.y_.dtype)
        for leaf in np.unique(leaves):
            queries, rows = np.flatnonzero(leaves == leaf), self.leaves_[leaf]
            d = ((X[queries, None, :] - self.X_[rows][None]) ** 2).sum(axis=2)
            k = min(self.k, len(rows))
            nearest = np.argpartition(d, k - 1, axis=1)[:, :k]
            votes = self.y_[rows][nearest]
            out[queries] = (votes.mean(axis=1) >= 0.5).astype(self.y_.dtype)  # binary; ties go to 1
        return out

    def size(self) -> int:
        """Stored row indices; the buffer makes this exceed the training rows."""
        return int(sum(len(leaf) for leaf in self.leaves_))


@dataclass
class KDTreeBaseline:
    """`classifier`: "forest" (main) or "kdtree" (our combination)."""

    classifier: str = "forest"
    seed: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KDTreeBaseline":
        if len(np.unique(y)) < 2:
            raise ValueError("training data must hold both classes")
        Xb, yb = KDTreeSMOTE(seed=self.seed).resample(np.asarray(X, dtype=np.float64), np.asarray(y))
        if self.classifier == "forest":
            self.model_ = RandomForestClassifier(**FOREST, random_state=self.seed, n_jobs=1).fit(Xb, yb)
        elif self.classifier == "kdtree":
            self.model_ = KDTreeClassifier().fit(Xb, yb)
        else:
            raise ValueError(f"unknown classifier {self.classifier!r}")
        self.trained_rows_ = len(y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(np.asarray(X))
