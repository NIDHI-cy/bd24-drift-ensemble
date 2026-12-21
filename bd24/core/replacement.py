"""When to replace members after an alarm, which ones, and how they turn out."""

from dataclasses import dataclass

import numpy as np

from bd24.core.detectors import Alarm
from bd24.core.voting import pairwise_agreement


def worst_members(
    scores: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, bool]:
    """Indices of the `n` lowest scores, and whether a tie decided who is in.

    Near-identical members often have equal scores, so ties are broken at
    random rather than always in favour of the same position.
    """
    scores = np.round(scores, 12)
    order = np.lexsort((rng.random(len(scores)), scores))
    tied = n < len(scores) and scores[order[n - 1]] == scores[order[n]]
    return np.sort(order[:n]), bool(tied)


def gmean_of(hits: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """G-mean from hits per class (last axis); NaN if a class was not seen."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.prod(hits / seen, axis=-1) ** (1 / hits.shape[-1])


@dataclass(frozen=True)
class Order:
    """A replacement that is wanted, but may still wait for enough records."""

    change_row: int
    alarm_row: int
    reference: float  # ensemble G-mean before the change
    repeat: int  # 0 for the first replacement after an alarm


class ReplacementPolicy:
    """Turns alarms into replacements.

    Fallback: with fewer than `min_minority` minority records since the change
    point there is too little to learn from, so the order waits until a later
    batch brings enough. The old members keep working and learning meanwhile.

    Still low: `cooldown` minority records after a replacement, the ensemble's
    G-mean over all records since then is compared with its level before the
    change. Below `still_low` times that level, another replacement is ordered
    from the same change point, at most `max_repeats` times per alarm.
    """

    def __init__(self, min_minority: int, cooldown: int, still_low: float, max_repeats: int):
        self.min_minority = min_minority
        self.cooldown = cooldown
        self.still_low = still_low
        self.max_repeats = max_repeats
        self.order: Order | None = None
        self._watched: Order | None = None  # last replacement, until judged

    def alarm(self, change_row: int, alarm_row: int, reference: float) -> None:
        """A new alarm overrides anything still waiting."""
        self.order = Order(change_row, alarm_row, reference, repeat=0)
        self._watched = None

    def observe(self, y: np.ndarray, predictions: np.ndarray, minority_label: int) -> None:
        """Results of a batch; may order a repeat."""
        if self._watched is None:
            return
        for c in range(len(self._seen)):
            self._seen[c] += (y == c).sum()
            self._hits[c] += ((y == c) & (predictions == c)).sum()
        if self._seen[minority_label] < self.cooldown:
            return
        last, self._watched = self._watched, None
        low = gmean_of(self._hits, self._seen) < self.still_low * last.reference
        if low and last.repeat < self.max_repeats:
            self.order = Order(last.change_row, last.alarm_row, last.reference, last.repeat + 1)

    def take(self, n_minority: int) -> Order | None:
        """The order to carry out now, given the minority records available."""
        if self.order is None or n_minority < self.min_minority:
            return None
        order, self.order = self.order, None
        return order

    def replaced(self, order: Order, n_classes: int) -> None:
        self._watched = order
        self._seen = np.zeros(n_classes)
        self._hits = np.zeros(n_classes)


class FixedInterval:
    """Alarms on a schedule, without looking at the errors (variant E).

    The first alarm comes after a random part of one interval, drawn from the
    seed, so the schedule cannot line up with a drift by design. Each alarm
    dates the change `lag` rows back.
    """

    def __init__(self, interval: int, lag: int, seed: int, minority_label: int = 1):
        if interval < 1 or lag < 0:
            raise ValueError("interval must be at least 1 and lag not negative")
        self.interval = interval
        self.lag = lag
        self.minority_label = minority_label
        # The trailing 4 separates this draw from all others.
        self._wait = int(np.random.default_rng([seed, 0, 0, 4]).integers(interval))
        self._seen = 0

    def update(self, rows: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> list[Alarm]:
        alarms, nan = [], float("nan")
        for row, label in zip(rows.tolist(), y_true.tolist()):
            self._seen += label == self.minority_label
            if self._wait == 0:
                change = max(0, row - self.lag)
                alarms.append(
                    Alarm("fixed_interval", "error", self.minority_label, row, self._seen, change, nan, nan)
                )
                self._wait = self.interval
            self._wait -= 1
        return alarms


class Comparison:
    """G-mean of new members, the ones they replaced, and the survivors.

    For diagnosis only. The replaced members are kept learning on the side, so
    they show what would have happened without the replacement. Scores cover
    the records since the replacement, up to the 10th, 20th and 50th minority
    record. Ends early if another replacement happens.
    """

    CHECKPOINTS = (10, 20, 50)

    def __init__(self, event: dict, new: list, retired: list, n_classes: int, minority_label: int):
        self.event = event
        event["comparison"] = {}
        self.new = new  # positions in the ensemble
        self.retired = retired  # Member objects
        self._minority_label = minority_label
        self._hits = None  # (members, classes), current members first
        self._seen = np.zeros(n_classes)

    def update(self, votes: np.ndarray, X: np.ndarray, y: np.ndarray) -> bool:
        """Score one batch; returns False once the last checkpoint is reached."""
        if "agreement_after" not in self.event:
            self.event["agreement_after"] = pairwise_agreement(votes)
        everyone = np.concatenate([votes, np.stack([m.predict(X) for m in self.retired])])
        n_classes = len(self._seen)
        hits = np.stack([(everyone == c) & (y == c) for c in range(n_classes)], axis=-1)
        if self._hits is None:
            self._hits = np.zeros((len(everyone), n_classes))

        minority = np.flatnonzero(y == self._minority_label)
        before = int(self._seen[self._minority_label])
        for checkpoint in self.CHECKPOINTS:
            if before < checkpoint <= before + len(minority):
                stop = minority[checkpoint - before - 1] + 1
                seen = self._seen + np.bincount(y[:stop], minlength=n_classes)
                scores = gmean_of(self._hits + hits[:, :stop].sum(axis=1), seen)
                self._record(checkpoint, scores, len(votes))
        self._hits += hits.sum(axis=1)
        self._seen += np.bincount(y, minlength=n_classes)
        return bool(self._seen[self._minority_label] < self.CHECKPOINTS[-1])

    def _record(self, checkpoint: int, scores: np.ndarray, n_members: int) -> None:
        old = [i for i in range(n_members) if i not in self.new]
        self.event["comparison"][checkpoint] = {
            "new": scores[self.new].tolist(),
            "replaced": scores[n_members:].tolist(),
            "survivors": scores[old].tolist(),
        }
