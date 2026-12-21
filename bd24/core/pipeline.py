"""The micro-batch loop shared by the local and Spark runners."""

from dataclasses import dataclass

import numpy as np

from bd24.core.ensemble import Member
from bd24.core.metrics import PrequentialMetrics
from bd24.core.oversampling import RecentRows
from bd24.core.voting import (
    VOTING,
    MemberRecalls,
    combine_votes,
    pairwise_agreement,
    vote_weights,
)


@dataclass(frozen=True)
class Config:
    n_classes: int = 2
    n_members: int = 10
    oversample_ratio: float | None = 1.0  # None = no oversampling
    voting: str = "recall"
    feature_fraction: float = 1.0  # below 1, each member sees a random subset
    learning_rate: float = 0.01
    recall_fading: float = 0.99  # memory of the voting weights
    metric_fading: float = 0.99  # memory of the reported metrics
    recent_capacity: int = 100
    seed: int = 0

    def __post_init__(self):
        if self.voting not in VOTING:
            raise ValueError(f"unknown voting {self.voting!r}, expected one of {VOTING}")
        if self.n_members < 1:
            raise ValueError("need at least one member")
        if self.oversample_ratio is not None and not 0 < self.oversample_ratio <= 1:
            raise ValueError("oversample_ratio must be None or in (0, 1]")
        if not 0 < self.feature_fraction <= 1:
            raise ValueError("feature_fraction must be in (0, 1]")


# Settings that define each method; everything else is shared between them.
METHODS = {
    "no_resampling": dict(oversample_ratio=None, voting="uniform"),
    "random_oversampling": dict(voting="uniform"),
    "recall_voting": dict(voting="recall"),
    "recall_gmean_voting": dict(voting="recall_gmean"),
}
# Shows whether the ensemble is worth having at all; also fixes n_members.
SINGLE_SGD = dict(n_members=1, voting="uniform")


@dataclass(frozen=True)
class BatchResult:
    predictions: np.ndarray
    gmean: np.ndarray  # after each record
    recalls: list[float]  # per class, at the end of the batch
    agreement: float  # mean pairwise agreement between members


class Pipeline:
    """Call warm_up() at least once, then process() for each batch in order."""

    def __init__(self, config: Config):
        self.config = config
        self.members = [
            Member(
                i, config.n_classes, config.learning_rate, config.seed, config.feature_fraction
            )
            for i in range(config.n_members)
        ]
        self.recalls = MemberRecalls(config.n_members, config.n_classes, config.recall_fading)
        self.metrics = PrequentialMetrics(config.n_classes, config.metric_fading)
        self.recent = RecentRows(config.n_classes, config.recent_capacity)
        self.batch_index = 0

    def warm_up(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train without predicting or scoring."""
        self._learn(X, y)

    def process(self, X: np.ndarray, y: np.ndarray) -> BatchResult:
        """Predict, score, update weights, then train: the order is essential."""
        if self.batch_index == 0:
            raise RuntimeError("call warm_up() before process()")
        votes = self.predict_members(X)
        predictions = self._combine(votes)
        gmean = self.metrics.update(y, predictions)
        self.recalls.update(votes, y)
        self._learn(X, y)
        return BatchResult(predictions, gmean, self.metrics.recalls, pairwise_agreement(votes))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Ensemble predictions without changing any state."""
        return self._combine(self.predict_members(X))

    def _combine(self, votes):
        return combine_votes(votes, vote_weights(self.recalls.values, self.config.voting))

    def _learn(self, X, y):
        self.train_members(X, y)
        self.recent.add(X, y)
        self.batch_index += 1

    # The two expensive steps; the Spark runner overrides them.

    def predict_members(self, X: np.ndarray) -> np.ndarray:
        """Votes with one row per member and one column per record."""
        return np.stack([m.predict(X) for m in self.members])

    def train_members(self, X: np.ndarray, y: np.ndarray) -> None:
        self.members = [
            m.train(X, y, self.batch_index, self.recent, self.config.oversample_ratio)
            for m in self.members
        ]
