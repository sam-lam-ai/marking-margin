"""Setting the numbers that turn probabilities into decisions: cut-offs, range level, hand-over line and stretch.

All of them are set on dev or on new-topic marks, never on test essays.
"""
from collections import Counter

import numpy as np

from marker.config import COVERAGE, HANDOVER_SHARE, MARKS
from marker.decode import grow
from marker.stats import qwk

PLAIN_CUTS = (1.5, 2.5, 3.5, 4.5, 5.5)
_GRID = np.arange(100, 601) / 100  # 1.00, 1.01, ... 6.00: the values a cut-off can move to
_APART = 1e-6  # the least distance between two starting cut-offs


def _shown(averages: np.ndarray, cuts: list[float]) -> np.ndarray:
    return 1 + np.searchsorted(cuts, averages, side="right")


def _share_cuts(averages: np.ndarray, human: np.ndarray) -> list[float]:
    """The cut-offs that give the shown marks the same shares as the human marks."""
    ordered = np.sort(averages)
    cuts = []
    for mark in MARKS[:-1]:
        count = int((human <= mark).sum())  # this many essays belong below the cut-off
        if count == 0:
            cut = ordered[0] - (len(MARKS) - mark) * _APART
        elif count == len(ordered):
            cut = ordered[-1] + _APART
        else:
            cut = (ordered[count - 1] + ordered[count]) / 2
        cuts.append(float(max(cut, cuts[-1] + _APART) if cuts else cut))
    return cuts


def _agreements(averages: np.ndarray, human: np.ndarray, others: list[float], tries: np.ndarray) -> np.ndarray:
    """qwk for each value in `tries` taken as one more cut-off beside `others`, all worked out at once."""
    marks = _shown(averages, others) + (averages >= tries[:, None])  # one row of shown marks for each try
    mean = marks.mean(axis=1)
    covariance = ((marks - mean[:, None]) * (human - human.mean())).mean(axis=1)
    below = marks.var(axis=1) + human.var() + (mean - human.mean()) ** 2
    return np.divide(2 * covariance, below, out=np.ones(len(tries)), where=below > 0)


def _improve(averages: np.ndarray, human: np.ndarray, cuts: list[float]) -> list[float]:
    """Move one cut-off at a time, between its neighbours, for as long as that raises qwk."""
    cuts, moved = list(cuts), True
    while moved:
        moved = False
        for i in range(len(cuts)):
            low = cuts[i - 1] if i else 1.0
            high = cuts[i + 1] if i + 1 < len(cuts) else 6.0
            tries = np.concatenate([[cuts[i]], _GRID[(_GRID > low) & (_GRID < high)]])
            scores = _agreements(averages, human, cuts[:i] + cuts[i + 1:], tries)
            if scores.max() > scores[0] + 1e-12:
                best = np.flatnonzero(scores >= scores.max() - 1e-12)
                cuts[i] = float(tries[best[len(best) // 2]])  # the middle of the best values, away from the edges
                moved = True
    return cuts


def tune_cuts(averages, human) -> tuple[float, ...]:
    """Five rising cut-offs with the best qwk between the shown marks and the human marks.

    The search goes uphill from two starts, plain rounding and the human marks' own shares, and keeps the better end.
    """
    averages, human = np.asarray(averages, dtype=float), np.asarray(human)
    ends = [_improve(averages, human, start) for start in (_share_cuts(averages, human), list(PLAIN_CUTS))]

    def agreement(cuts):
        value = qwk(human, _shown(averages, cuts))
        return 1.0 if value is None else value  # no spread on either side and the same mark: all agree

    return tuple(max(ends, key=agreement))


def cross_fit(learn, values, human, first) -> tuple[np.ndarray, float]:
    """Settings learned on one half of the essays mark the other half, and the other way round.

    `learn(values, human)` gives a function that marks values; `first` is True for the first half. Returns every essay's
    mark and the mean of the two halves' qwk, so no essay is scored with a setting that it helped to choose.
    """
    shown, scores = np.zeros(len(human)), []
    for tune, judge in ((first, ~first), (~first, first)):
        shown[judge] = learn(values[tune], human[tune])(values[judge])
        scores.append(qwk(human[judge], shown[judge]))
    return shown, float(np.mean(scores))


def needed_level(p, shown: int, human: int) -> float:
    """The level a range must pass to reach the human mark: the total just before that mark joins."""
    if human == shown:
        return 0.0
    for total, mark in grow(p, shown):
        if mark == human:
            return total
    raise ValueError(f"{human!r} is not a mark from 1 to 6")


def range_level(needed, weights, coverage: float = COVERAGE) -> float:
    """The lowest level at which the ranges hold the human mark for `coverage` of the weight (conformal prediction)."""
    needed, weights = np.asarray(needed, dtype=float), np.asarray(weights, dtype=float)
    order = np.argsort(needed)
    share = np.cumsum(weights[order]) / weights.sum()
    goal = min(1.0, coverage * (len(needed) + 1) / len(needed))  # a little over, for having only a sample
    return float(np.nextafter(needed[order][np.searchsorted(share, goal - 1e-12)], np.inf))


def topic_weights(topics) -> np.ndarray:
    """Weights that give every topic the same say: each essay weighs 1 / (the number of essays on its topic)."""
    counts = Counter(topics)
    return np.array([1 / counts[topic] for topic in topics])


def handover_line(confidence, weights, share: float = HANDOVER_SHARE) -> float:
    """The smallest observed confidence with at least `share` of the weight strictly below it."""
    confidence, weights = np.asarray(confidence, dtype=float), np.asarray(weights, dtype=float)
    order = np.argsort(confidence)
    ordered = confidence[order]
    before = np.concatenate([[0.0], np.cumsum(weights[order])])
    below = before[np.searchsorted(ordered, ordered, side="left")] / before[-1]
    enough = np.flatnonzero(below >= share - 1e-12)
    if len(enough):
        return float(ordered[enough[0]])
    # So many are equally sure at the top that no observed value will do: hand them all over.
    return float(np.nextafter(ordered[-1], np.inf))


def tune_stretch(raw, human) -> tuple[float, float]:
    """(a, b) so that a + b * raw has the mean and the spread of the human scores.

    No search is needed: for a given correlation, this is where agreement is highest.
    """
    raw, human = np.asarray(raw, dtype=float), np.asarray(human, dtype=float)
    if raw.min() == raw.max():
        raise ValueError("the raw scores are all the same, so they can't be stretched")
    b = float(human.std() / raw.std())
    return float(human.mean()) - b * float(raw.mean()), b
