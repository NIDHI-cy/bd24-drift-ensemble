"""The micro-batch loop shared by the local and Spark runners."""

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from bd24.core.detectors import DETECTOR_PARAMS, ErrorDetectors, RatioDetector
from bd24.core.ensemble import Member
from bd24.core.metrics import PrequentialMetrics
from bd24.core.oversampling import RecentRows
from bd24.core.replacement import Comparison, ReplacementPolicy, worst_members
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
    recent_capacity: int = 100  # latest minority rows kept
    majority_capacity: int = 5000  # latest majority rows kept, for warm starts only
    minority_label: int = 1
    seed: int = 0

    # Reaction to drift
    detector: str | None = None  # "adwin" or "page_hinkley"
    on_alarm: str | None = None  # "clear" old rows, or clear and "replace" members
    replace_fraction: float = 0.3
    cooldown: int = 30  # minority records, for detectors and for judging a replacement
    rank_fading: tuple[float, float] = (0.999, 0.9)  # majority, minority: recent G-mean
    prior_strength: float = 5  # minority records the survivors' average is worth
    min_warm_minority: int = 5  # fewer than this after the change: wait
    warm_start_records: int = 10_000  # the same as the initial warm-up
    still_low: float = 0.9  # replace again below this share of the old G-mean
    max_repeats: int = 1
    log_comparison: bool = True  # new vs replaced vs surviving members

    def __post_init__(self):
        if self.voting not in VOTING:
            raise ValueError(f"unknown voting {self.voting!r}, expected one of {VOTING}")
        if self.n_members < 1:
            raise ValueError("need at least one member")
        if self.oversample_ratio is not None and not 0 < self.oversample_ratio <= 1:
            raise ValueError("oversample_ratio must be None or in (0, 1]")
        if not 0 < self.feature_fraction <= 1:
            raise ValueError("feature_fraction must be in (0, 1]")
        if self.on_alarm not in (None, "clear", "replace"):
            raise ValueError("on_alarm must be None, 'clear' or 'replace'")
        if self.on_alarm == "replace" and self.oversample_ratio is None:
            raise ValueError("warm starts need oversampling")
        if not 0 < self.replace_fraction <= 1 or self.prior_strength <= 0:
            raise ValueError("replace_fraction must be in (0, 1] and prior_strength positive")


# Settings that define each method; everything else is shared between them.
METHODS = {
    "no_resampling": dict(oversample_ratio=None, voting="uniform"),
    "random_oversampling": dict(voting="uniform"),
    "recall_voting": dict(voting="recall"),
    "recall_gmean_voting": dict(voting="recall_gmean"),
}
# Shows whether the ensemble is worth having at all; also fixes n_members.
SINGLE_SGD = dict(n_members=1, voting="uniform")

# Step 3 variants. F needs a TrueChangeTrigger, which lives outside the core.
VARIANTS = {
    "A": dict(voting="recall"),
    "A10": dict(voting="recall", recent_capacity=10),
    "F": dict(voting="recall", on_alarm="replace"),
    "H": dict(voting="recall", on_alarm="clear", detector="adwin"),
    "C": dict(voting="recall", on_alarm="replace", detector="adwin"),
    "S": SINGLE_SGD | dict(on_alarm="replace", detector="adwin", replace_fraction=1.0),
}


@dataclass(frozen=True)
class BatchResult:
    predictions: np.ndarray
    gmean: np.ndarray  # after each record
    recalls: list[float]  # per class, at the end of the batch
    agreement: float  # mean pairwise agreement between members


class Pipeline:
    """Call warm_up() at least once, then process() for each batch in order.

    `trigger` replaces the detectors named in the config; anything with their
    update(rows, y_true, y_pred) method works. Labels are assumed to arrive
    with the records.
    """

    def __init__(self, config: Config, trigger=None):
        self.config = config
        self.events: list[dict] = []
        self.next_row = 0  # stream row of the next record
        self.members = [
            Member(
                i, config.n_classes, config.learning_rate, config.seed, config.feature_fraction
            )
            for i in range(config.n_members)
        ]
        self.recalls = MemberRecalls(config.n_members, config.n_classes, config.recall_fading)
        self.metrics = PrequentialMetrics(config.n_classes, config.metric_fading)
        rare = (config.recent_capacity,) * (config.n_classes - 1)
        capacities = list(rare)
        capacities.insert(0 if config.minority_label else 1, config.majority_capacity)
        self.recent = RecentRows(config.n_classes, tuple(capacities))
        self.batch_index = 0

        self.trigger, self.ratio_detector = trigger, None
        if config.detector:
            self.ratio_detector = RatioDetector(config.minority_label)
            if trigger is None:
                self.trigger = ErrorDetectors(
                    config.detector, DETECTOR_PARAMS[config.detector],
                    config.minority_label, config.cooldown,
                )  # fmt: skip
        self.policy = ReplacementPolicy(
            config.min_warm_minority, config.cooldown, config.still_low, config.max_repeats
        )
        majority_fading, minority_fading = config.rank_fading
        fading = [majority_fading] * config.n_classes
        fading[config.minority_label] = minority_fading
        self.ranking = MemberRecalls(config.n_members, config.n_classes, tuple(fading))
        self._next_id = config.n_members
        self._new = set()  # ids of members that already learned the current batch
        self._comparison = None
        self._gmeans = deque(maxlen=1000)  # (last row, G-mean) of recent batches

    def warm_up(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train without predicting or scoring."""
        self._learn(X, y)

    def process(self, X: np.ndarray, y: np.ndarray) -> BatchResult:
        """Predict, score, detect, update weights, replace, train: in this order."""
        if self.batch_index == 0:
            raise RuntimeError("call warm_up() before process()")
        votes = self.predict_members(X)
        predictions = self._combine(votes)
        gmean = self.metrics.update(y, predictions)
        agreement = pairwise_agreement(votes)

        rows = np.arange(self.next_row, self.next_row + len(y))
        alarms = self.trigger.update(rows, y, predictions) if self.trigger else []
        if self.ratio_detector:
            alarms = alarms + self.ratio_detector.update(rows, y)
        self.recalls.update(votes, y)
        self.ranking.update(votes, y)
        self.policy.observe(y, predictions, self.config.minority_label)
        if self._comparison and not self._comparison.update(votes, X, y):
            self._comparison = None
        self._learn(X, y, alarms, agreement)
        self._gmeans.append((int(rows[-1]), self.metrics.gmean))
        return BatchResult(predictions, gmean, self.metrics.recalls, agreement)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Ensemble predictions without changing any state."""
        return self._combine(self.predict_members(X))

    def _combine(self, votes):
        return combine_votes(votes, vote_weights(self.recalls.values, self.config.voting))

    def _learn(self, X, y, alarms=(), agreement=None):
        rows = np.arange(self.next_row, self.next_row + len(y))
        self.recent.add(X, y, rows)
        self.next_row += len(y)
        for alarm in alarms:
            self._react(alarm)
        self._new = set(self._replace_if_due(agreement))

        rare = self.config.minority_label
        if (
            self.config.oversample_ratio is not None
            and self.recent.emptied(rare)
            and not (y == rare).any()
        ):
            # Clearing old rows left nothing to balance this batch with, and
            # training on the majority alone would push members towards it.
            self.events.append(dict(type="training_skipped", row=int(rows[0])))
        else:
            self.train_members(X, y)
            if self._comparison:
                for m in self._comparison.retired:
                    self._train(m, X, y)
        self.batch_index += 1

    def _react(self, alarm):
        self.events.append(dict(type="alarm") | asdict(alarm))
        # Alarms of any other kind, such as "ratio", are only logged.
        if alarm.kind != "error" or self.config.on_alarm is None:
            return
        self.recent.drop_before(alarm.change_row)
        if self.config.on_alarm == "replace":
            before = [g for row, g in self._gmeans if row < alarm.change_row]
            self.policy.alarm(alarm.change_row, alarm.row, before[-1] if before else np.nan)

    def _replace_if_due(self, agreement) -> list[int]:
        """Replace the worst members if an order is due; return the new ids."""
        config = self.config
        available = [len(self.recent.rows(c)) for c in range(config.n_classes)]
        n_minority = available[config.minority_label] if min(available) else 0
        order = self.policy.take(n_minority)
        if order is None:
            return []

        recalls = self.ranking.values
        scores = recalls.prod(axis=1) ** (1 / config.n_classes)
        n = max(1, round(config.replace_fraction * len(self.members)))
        # The trailing 3 separates this draw from those of the members.
        rng = np.random.default_rng([config.seed, self.batch_index, 0, 3])
        positions, tied = worst_members(scores, n, rng)
        positions = positions.tolist()

        # everything before the change point was dropped when the alarm came
        X = np.concatenate([self.recent.get(c) for c in range(config.n_classes)])
        y = np.repeat(np.arange(config.n_classes), available)
        retired = [self.members[i] for i in positions]
        for i in positions:
            member = Member(
                self._next_id, config.n_classes, config.learning_rate, config.seed,
                config.feature_fraction,
            )  # fmt: skip
            self._next_id += 1
            self.members[i] = member.warm_start(
                X, y, self.recent, config.oversample_ratio, config.warm_start_records
            )
        self.recalls.restart(positions, config.prior_strength)
        self.ranking.restart(positions, config.prior_strength)
        self.policy.replaced(order, config.n_classes)

        event = dict(
            type="replacement",
            row=self.next_row,  # first record the new members predict
            alarm_row=order.alarm_row,
            change_row=order.change_row,
            repeat=order.repeat,
            positions=positions,
            replaced=[m.member_id for m in retired],
            new=[self.members[i].member_id for i in positions],
            scores=scores.tolist(),
            tied=tied,
            minority_available=n_minority,
            agreement_before=agreement,
        )
        self.events.append(event)
        self._comparison = None
        if config.log_comparison:
            self._comparison = Comparison(
                event, positions, retired, config.n_classes, config.minority_label
            )
        return event["new"]

    # The two expensive steps; the Spark runner overrides them.

    def predict_members(self, X: np.ndarray) -> np.ndarray:
        """Votes with one row per member and one column per record."""
        return np.stack([m.predict(X) for m in self.members])

    def train_members(self, X: np.ndarray, y: np.ndarray) -> None:
        """New members already learned this batch in their warm start."""
        self.members = [
            m if m.member_id in self._new else self._train(m, X, y) for m in self.members
        ]

    def _train(self, member: Member, X: np.ndarray, y: np.ndarray) -> Member:
        return member.train(X, y, self.batch_index, self.recent, self.config.oversample_ratio)
