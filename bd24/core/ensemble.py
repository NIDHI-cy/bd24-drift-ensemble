"""One ensemble member: an incremental logistic regression."""

import numpy as np
from sklearn.linear_model import SGDClassifier

from bd24.core.oversampling import RecentRows, random_oversample


class Member:
    """Self-contained and picklable, so a Spark task can train it remotely."""

    def __init__(
        self,
        member_id: int,
        n_classes: int,
        learning_rate: float,
        seed: int,
        feature_fraction: float = 1.0,
    ):
        self.member_id = member_id
        self.n_classes = n_classes
        self.seed = seed
        self.feature_fraction = feature_fraction
        self.features = None  # columns this member sees, chosen on first training
        # A constant rate keeps adapting for the whole stream; the scikit-learn
        # default decays, which would handicap the baselines after a drift.
        # Rows are shuffled in train(), so scikit-learn's own shuffle is off.
        self._model = SGDClassifier(
            loss="log_loss", learning_rate="constant", eta0=learning_rate, shuffle=False
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X[:, self.features])

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_index: int,
        recent: RecentRows,
        oversample_ratio: float | None,
    ) -> "Member":
        """Update on one batch, oversampling it first unless the ratio is None.

        The random draw depends only on (seed, member, batch), so results do
        not depend on where or in which order members are trained.
        """
        if self.features is None:
            self.features = self._choose_features(X.shape[1])
        rng = np.random.default_rng([self.seed, self.member_id, batch_index])
        if oversample_ratio is not None:
            X, y = random_oversample(X, y, rng, recent, self.n_classes, oversample_ratio)
        order = rng.permutation(len(y))
        self._model.partial_fit(
            X[np.ix_(order, self.features)], y[order], classes=np.arange(self.n_classes)
        )
        return self

    def _choose_features(self, n_features: int) -> np.ndarray:
        """Random columns that depend only on (seed, member)."""
        size = max(1, round(self.feature_fraction * n_features))
        # The trailing 1 keeps this draw separate from the per-batch ones: numpy
        # pads seeds with zeros, so [seed, id] would equal [seed, id, batch 0].
        rng = np.random.default_rng([self.seed, self.member_id, 0, 1])
        return np.sort(rng.choice(n_features, size=size, replace=False))
