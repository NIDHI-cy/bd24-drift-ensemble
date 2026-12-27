"""Votes weighted by each member's per-class recall."""

import numpy as np

VOTING = ("uniform", "recall", "recall_gmean")


class MemberRecalls:
    """Faded recall of every member on every class.

    A class fades only when a sample of that class arrives, so the majority
    cannot dilute the minority. The Beta(1, 1) prior gives a new member 0.5.
    `fading` is one number for all classes or one per class.
    """

    def __init__(self, n_members: int, n_classes: int, fading: float | tuple = 0.99):
        self.fading = np.broadcast_to(np.asarray(fading, dtype=float), n_classes)
        if not ((self.fading > 0) & (self.fading <= 1)).all():
            raise ValueError("fading must be in (0, 1]")
        self._hits = np.zeros((n_members, n_classes))
        self._seen = np.zeros((n_members, n_classes))

    def update(self, votes: np.ndarray, y: np.ndarray, members: np.ndarray | None = None) -> None:
        """`votes` has one row per member and one column per record, in order.

        `members` (follow-up F2): a boolean mask of the members to update; the
        others keep their state. None updates all."""
        rows = slice(None) if members is None else np.asarray(members, dtype=bool)
        for c in range(self._hits.shape[1]):
            hits = votes[rows][:, y == c] == c
            k = hits.shape[1]
            fade = self.fading[c] ** np.arange(k - 1, -1, -1)
            self._hits[rows, c] = self._hits[rows, c] * self.fading[c] ** k + hits @ fade
            self._seen[rows, c] = self._seen[rows, c] * self.fading[c] ** k + fade.sum()

    def restart(self, members: list[int], strength: float) -> None:
        """Give new members the survivors' average recall, worth `strength` records.

        Their own results are then blended in as usual, so with few records the
        average dominates and it fades away as they prove themselves. Without
        survivors they start at the neutral 0.5.
        """
        survivors = np.delete(np.arange(len(self._hits)), members)
        average = self.values[survivors].mean(axis=0) if len(survivors) else 0.5
        self._seen[members] = strength
        self._hits[members] = average * (strength + 2) - 1  # makes `values` exact

    @property
    def values(self) -> np.ndarray:
        """Array of shape (members, classes)."""
        return (self._hits + 1) / (self._seen + 2)


def pairwise_agreement(votes: np.ndarray) -> float:
    """Mean share of records on which two members agree; NaN for one member."""
    m = len(votes)
    if m < 2:
        return float("nan")
    counts = np.stack([(votes == c).sum(axis=0) for c in np.unique(votes)])
    return float((counts * (counts - 1)).sum(axis=0).mean() / (m * (m - 1)))


def vote_weights(recalls: np.ndarray, voting: str) -> np.ndarray:
    """Weight of each member's vote for each class, shape (members, classes)."""
    if voting == "uniform":
        return np.ones_like(recalls)
    if voting == "recall":
        return recalls
    if voting == "recall_gmean":
        gmean = recalls.prod(axis=1, keepdims=True) ** (1 / recalls.shape[1])
        return recalls * gmean
    raise ValueError(f"unknown voting {voting!r}, expected one of {VOTING}")


def combine_votes(votes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Class with the largest total weight per record; ties go to the lower label."""
    scores = np.stack(
        [weights[:, c] @ (votes == c) for c in range(weights.shape[1])], axis=1
    )
    return scores.argmax(axis=1)
