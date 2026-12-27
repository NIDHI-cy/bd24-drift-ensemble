"""The micro-batch loop shared by the local and Spark runners."""

from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from bd24.core.detectors import DETECTOR_PARAMS, ErrorDetectors, RatioDetector
from bd24.core.ensemble import Member
from bd24.core.metrics import PrequentialMetrics
from bd24.core.oversampling import RecentRows
from bd24.core.replacement import Comparison, FixedInterval, ReplacementPolicy, worst_members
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
    # "batch": balance every batch; "ratio": repeat minority rows as often as the
    # minority ratio asks for, updated when the ratio detector alarms (variant G)
    duplication: str = "batch"
    voting: str = "recall"
    feature_fraction: float = 1.0  # below 1, each member sees a random subset
    learning_rate: float = 0.01
    recall_fading: float = 0.99  # memory of the voting weights
    metric_fading: float = 0.99  # memory of the reported metrics
    recent_capacity: int = 100  # latest minority rows kept
    # (minority rows, learning rate) of each member; None = the same for all
    member_mix: tuple[tuple[int, float], ...] | None = None
    majority_capacity: int = 5000  # latest majority rows kept, for warm starts only
    minority_label: int = 1
    seed: int = 0

    # Reaction to drift
    detector: str | None = None  # "adwin" or "page_hinkley"
    fixed_schedule: tuple[int, int] | None = None  # (interval, lag) in rows, no detector
    on_alarm: str | None = None  # "clear" old rows, or clear and "replace" members
    replace_fraction: float = 0.3
    max_lookback: int | None = 50  # minority records an estimated change may lie back
    cooldown: int = 30  # minority records, for detectors and for judging a replacement
    rank_fading: tuple[float, float] = (0.999, 0.9)  # majority, minority: recent G-mean
    prior_strength: float = 5  # minority records the survivors' average is worth
    min_warm_minority: int = 5  # fewer than this after the change: wait
    warm_start_records: int = 10_000  # the same as the initial warm-up
    still_low: float = 0.9  # replace again below this share of the old G-mean
    max_repeats: int = 1
    log_comparison: bool = True  # new vs replaced vs surviving members
    # Follow-up F1 only. "warmup_f1": flag the minority when the members' minority
    # probability, averaged with their minority voting weights, reaches a threshold
    # chosen to maximise F1 on the warm-up (each warm-up block from
    # threshold_from_block on scored before it is trained on). None = weighted vote.
    decision_threshold: str | None = None
    threshold_from_block: int = 10
    # Follow-up F2 only: rows between predicting a row and receiving its label. The
    # method (detectors, weights, replacement, training, its own G-mean) uses a
    # batch's labels only once label_delay more rows have been predicted.
    label_delay: int = 0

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
        if self.duplication not in ("batch", "ratio"):
            raise ValueError("duplication must be 'batch' or 'ratio'")
        if self.duplication == "ratio" and (self.detector is None or self.oversample_ratio is None):
            raise ValueError("ratio-based duplication needs a detector and oversampling")
        if self.fixed_schedule and self.detector:
            raise ValueError("use either a fixed schedule or a detector")
        if self.member_mix is not None:
            if len(self.member_mix) != self.n_members:
                raise ValueError("member_mix needs one entry per member")
            if not all(0 < size <= self.recent_capacity for size, _ in self.member_mix):
                raise ValueError("member_mix buffers must be in 1..recent_capacity")
        if self.max_lookback is not None and self.max_lookback < 1:
            raise ValueError("max_lookback must be None or at least 1")
        if self.decision_threshold not in (None, "warmup_f1"):
            raise ValueError("decision_threshold must be None or 'warmup_f1'")
        if self.label_delay < 0:
            raise ValueError("label_delay must be at least 0")
        if self.decision_threshold and self.n_classes != 2:
            raise ValueError("a decision threshold needs two classes")


# Settings that define each method; everything else is shared between them.
METHODS = {
    "no_resampling": dict(oversample_ratio=None, voting="uniform"),
    "random_oversampling": dict(voting="uniform"),
    "recall_voting": dict(voting="recall"),
    "recall_gmean_voting": dict(voting="recall_gmean"),
}
# Shows whether the ensemble is worth having at all; also fixes n_members.
SINGLE_SGD = dict(n_members=1, voting="uniform")

# Varied members, tried once in the Part 2 pilot. Fixed before the first run:
# buffers of 100, 30 and 10 minority rows (4, 3 and 3 members), and learning
# rates a factor of about 3 below and above the default (5 members each).
MEMBER_MIX = (
    (100, 0.003), (100, 0.003), (100, 0.03), (100, 0.03),
    (30, 0.003), (30, 0.003), (30, 0.03),
    (10, 0.003), (10, 0.03), (10, 0.03),
)  # fmt: skip

# Step 3 variants. F needs a TrueChangeTrigger, which lives outside the core, and
# E a fixed_schedule. E never repeats a replacement, or it would exceed its count.
VARIANTS = {
    "N": dict(voting="recall", oversample_ratio=None),
    "A": dict(voting="recall"),
    "A10": dict(voting="recall", recent_capacity=10),
    "B": dict(voting="uniform", on_alarm="replace", detector="adwin"),
    "D": dict(voting="recall", on_alarm="replace", detector="page_hinkley"),
    "E": dict(voting="recall", on_alarm="replace", max_repeats=0),
    "F": dict(voting="recall", on_alarm="replace"),
    "G": dict(voting="recall", on_alarm="replace", detector="adwin", duplication="ratio"),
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
        self.batches: list[dict] = []  # one entry per processed batch
        self._diagnosis_seconds = 0.0
        self.next_row = 0  # stream row of the next record
        mix = config.member_mix or ((None, config.learning_rate),) * config.n_members
        self.members = [self._new_member(i, *settings) for i, settings in enumerate(mix)]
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
        elif config.fixed_schedule and trigger is None:
            self.trigger = FixedInterval(
                *config.fixed_schedule, config.seed, config.minority_label
            )
        self._cause = None  # the latest error alarm: every replacement follows from it
        self._warm_counts = np.zeros(config.n_classes)
        self._copies = None  # (minority label, copies per row) with duplication="ratio"
        self.policy = ReplacementPolicy(
            config.min_warm_minority, config.cooldown, config.still_low, config.max_repeats
        )
        majority_fading, minority_fading = config.rank_fading
        fading = [majority_fading] * config.n_classes
        fading[config.minority_label] = minority_fading
        self.ranking = MemberRecalls(config.n_members, config.n_classes, tuple(fading))
        self._minority_rows = np.empty(0, dtype=np.int64)  # the latest, for max_lookback
        self._next_id = config.n_members
        self._new = set()  # ids of members that already learned the current batch
        self._comparison = None
        self._gmeans = deque(maxlen=1000)  # (last row, G-mean) of recent batches
        self.threshold = None  # follow-up F1: set when the warm-up ends
        # follow-up F2: predicted batches waiting for their labels, and the metric the
        # method itself may see (only labels that have arrived)
        self._pending = deque()
        self._predicted_end = None  # first row not yet predicted
        self._known_metrics = PrequentialMetrics(config.n_classes, config.metric_fading)
        self._warm_scores = []  # (scores, labels) of warm-up blocks, for the threshold

    def _new_member(self, member_id: int, recent_rows: int | None, rate: float) -> Member:
        config = self.config
        return Member(
            member_id, config.n_classes, rate, config.seed, config.feature_fraction, recent_rows
        )

    def _recent_for(self, member: Member) -> RecentRows:
        if member.recent_rows is None:
            return self.recent
        return self.recent.limited(self.config.minority_label, member.recent_rows)

    def warm_up(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train without predicting or scoring."""
        self._warm_counts += np.bincount(y, minlength=self.config.n_classes)
        self._set_copies(self._warm_counts[self.config.minority_label] / self._warm_counts.sum())
        if self.config.decision_threshold and self.batch_index >= self.config.threshold_from_block:
            self._warm_scores.append((self.minority_score(X), np.asarray(y)))  # before training on it
        self._learn(X, y)

    def process(self, X: np.ndarray, y: np.ndarray, votes: np.ndarray | None = None) -> BatchResult:
        """Predict, score, detect, update weights, replace, train: in this order.

        `votes` (follow-up F3): the members' votes on X, computed elsewhere (on Spark
        executors) from these same members; None computes them here."""
        if self.batch_index == 0:
            raise RuntimeError("call warm_up() before process()")
        started, self._diagnosis_seconds = perf_counter(), 0.0
        votes = self.predict_members(X) if votes is None else votes
        predictions = self._decide(votes, X)
        t_predict = perf_counter()
        gmean = self.metrics.update(y, predictions)  # the evaluation: always against the true labels at once
        agreement = pairwise_agreement(votes)
        t_score = perf_counter()

        delay = self.config.label_delay
        if delay == 0:
            first = self.next_row
            learned = self._absorb(X, y, votes, predictions, agreement, self.metrics)
        else:  # follow-up F2: learn from a batch only once `delay` more rows have been predicted
            if self._predicted_end is None:
                self._predicted_end = self.next_row
            first = self._predicted_end
            self._predicted_end += len(y)
            voters = [m.member_id for m in self.members]  # a later replacement must not inherit these votes
            self._pending.append((X, y, votes, predictions, agreement, voters))
            learned = dict.fromkeys(("detect", "weights", "replace", "train"), 0.0)
            while self._pending and self.next_row + len(self._pending[0][1]) + delay <= self._predicted_end:
                *batch, voters = self._pending.popleft()
                for k, v in self._absorb(*batch, self._known_metrics, voters).items():
                    learned[k] += v
        ended = perf_counter()
        seconds = ended - started - self._diagnosis_seconds
        # stage times, for the Step 5 latency breakdown only (timing, never behaviour)
        stages = dict(predict=t_predict - started, score=t_score - t_predict, **learned)
        self.batches.append(dict(row=int(first), agreement=agreement, seconds=seconds, stages=stages))
        return BatchResult(predictions, gmean, self.metrics.recalls, agreement)

    def _absorb(self, X, y, votes, predictions, agreement, metrics, voters=None) -> dict:
        """Detect, update weights, replace, train: everything that needs the labels.

        `voters` (follow-up F2): ids of the members that cast `votes`. A member
        replaced since then did not vote on this batch, so its weights and ranking
        are left alone, and the replacement log skips the batch."""
        started = perf_counter()
        voted = None  # None: every current member voted on this batch
        if voters is not None and [m.member_id for m in self.members] != voters:
            voted = np.array([m.member_id == v for m, v in zip(self.members, voters)])
        if metrics is not self.metrics:  # follow-up F2: the G-mean the method may see
            metrics.update(y, predictions)
        rows = np.arange(self.next_row, self.next_row + len(y))
        alarms = self.trigger.update(rows, y, predictions) if self.trigger else []
        if self.ratio_detector:
            alarms = alarms + self.ratio_detector.update(rows, y)
        t_detect = perf_counter()
        self.recalls.update(votes, y, voted)
        self.ranking.update(votes, y, voted)
        self.policy.observe(y, predictions, self.config.minority_label)
        t_weights = perf_counter()
        if self._comparison and voted is None:
            with self._diagnosis():
                if not self._comparison.update(votes, X, y):
                    self._comparison = None
        t_learn = perf_counter()
        self._learn(X, y, alarms, agreement)
        self._gmeans.append((int(rows[-1]), metrics.gmean))
        ended = perf_counter()
        return dict(detect=t_detect - started, weights=t_weights - t_detect, replace=self._replace_seconds,
                    train=ended - t_learn - self._replace_seconds)  # fmt: skip

    @contextmanager
    def _diagnosis(self):
        """Work done only for the log, which must not count as run time."""
        started = perf_counter()
        yield
        self._diagnosis_seconds += perf_counter() - started

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Ensemble predictions without changing any state."""
        return self._decide(self.predict_members(X), X)

    def _decide(self, votes, X):
        if not self.config.decision_threshold:
            return self._combine(votes)
        if self.threshold is None:
            self._choose_threshold()
        rare = self.config.minority_label
        return np.where(self.minority_score(X) >= self.threshold, rare, 1 - rare)

    def minority_score(self, X: np.ndarray) -> np.ndarray:
        """Members' minority probabilities, averaged with their minority voting weights."""
        rare = self.config.minority_label
        weights = vote_weights(self.recalls.values, self.config.voting)[:, rare]
        probabilities = np.stack([m.probability(X, rare) for m in self.members])
        if weights.sum() <= 0:
            return probabilities.mean(axis=0)
        return weights @ probabilities / weights.sum()

    def _choose_threshold(self) -> None:
        """The score that maximises F1 on the warm-up scores; ties go to the highest."""
        rare = self.config.minority_label
        if self._warm_scores:
            scores = np.concatenate([s for s, _ in self._warm_scores])
            positive = np.concatenate([y for _, y in self._warm_scores]) == rare
        else:
            scores, positive = np.empty(0), np.empty(0, bool)
        threshold, f1 = 0.5, np.nan
        if positive.any():
            order = np.argsort(-scores, kind="stable")
            s, pos = scores[order], positive[order]
            tp, fp = np.cumsum(pos), np.cumsum(~pos)
            last = np.r_[s[1:] != s[:-1], True]  # flag all records with score >= s[i]
            f1s = np.where(last, 2 * tp / (tp + fp + positive.sum()), -1.0)
            best = np.flatnonzero(f1s == f1s.max())[0]  # highest score among the best
            threshold, f1 = float(s[best]), float(f1s[best])
        self.threshold = threshold
        self.events.append(dict(type="threshold", row=self.next_row, threshold=threshold, warmup_f1=f1,
                                scored_rows=int(len(scores)), positives=int(positive.sum())))  # fmt: skip
        self._warm_scores = []

    def _combine(self, votes):
        return combine_votes(votes, vote_weights(self.recalls.values, self.config.voting))

    def _learn(self, X, y, alarms=(), agreement=None):
        rows = np.arange(self.next_row, self.next_row + len(y))
        self.recent.add(X, y, rows)
        self.next_row += len(y)
        keep = self.config.max_lookback or 0
        latest = self._minority_rows[-keep:] if keep else self._minority_rows[:0]
        self._minority_rows = np.append(latest, rows[y == self.config.minority_label])
        started = perf_counter()
        for alarm in alarms:
            self._react(alarm)
        self._new = set(self._replace_if_due(agreement))
        self._replace_seconds = perf_counter() - started  # timing only (Step 5 stage breakdown)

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
                with self._diagnosis():
                    for m in self._comparison.retired:
                        self._train(m, X, y)
        self.batch_index += 1

    def _react(self, alarm):
        if alarm.kind == "ratio":
            self._set_copies(alarm.level_after)
        change_row = max(alarm.change_row, self._earliest_change(alarm.row))
        self.events.append(dict(type="alarm") | asdict(alarm) | dict(used_change_row=change_row))
        # Alarms of any other kind, such as "ratio", never clear or replace.
        if alarm.kind != "error" or self.config.on_alarm is None:
            return
        self.recent.drop_before(change_row)
        if self.config.on_alarm == "replace":
            before = [g for row, g in self._gmeans if row < change_row]
            self.policy.alarm(change_row, alarm.row, before[-1] if before else np.nan)
            self._cause = alarm

    def _set_copies(self, minority_ratio: float) -> None:
        if self.config.duplication == "ratio" and minority_ratio > 0:
            copies = max(1.0, (1 - minority_ratio) / minority_ratio)
            self._copies = (self.config.minority_label, copies)
            self.events.append(dict(type="duplication", row=self.next_row, copies=copies))

    def _earliest_change(self, alarm_row: int) -> int:
        """Safety limit: an estimate far too early would keep old-concept rows.

        At most `max_lookback` minority records, counted back from the alarm
        and including its own row, are treated as new.
        """
        size = self.config.max_lookback
        rows = self._minority_rows[self._minority_rows <= alarm_row]
        return int(rows[-size]) if size and len(rows) >= size else 0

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

        retired = [self.members[i] for i in positions]
        for i, old in zip(positions, retired):
            # a new member inherits the settings of the one it replaces
            member = self._new_member(self._next_id, old.recent_rows, old.learning_rate)
            self._next_id += 1
            # everything before the change point was dropped when the alarm came
            recent = self._recent_for(member)
            classes = [recent.get(c) for c in range(config.n_classes)]
            X, y = np.concatenate(classes), np.repeat(range(config.n_classes), list(map(len, classes)))
            self.members[i] = member.warm_start(
                X, y, recent, config.oversample_ratio, config.warm_start_records
            )
        self.recalls.restart(positions, config.prior_strength)
        self.ranking.restart(positions, config.prior_strength)
        self.policy.replaced(order, config.n_classes)

        event = dict(
            type="replacement",
            row=self.next_row,  # first record the new members predict
            detector=self._cause.detector,
            label=self._cause.label,  # true class whose errors raised the alarm
            alarm_row=order.alarm_row,
            change_row=order.change_row,
            repeat=order.repeat,
            positions=positions,
            replaced=[m.member_id for m in retired],
            replaced_scores=scores[positions].tolist(),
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
        return member.train(
            X, y, self.batch_index, self._recent_for(member), self.config.oversample_ratio,
            self._copies,
        )  # fmt: skip
