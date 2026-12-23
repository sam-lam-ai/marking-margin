"""From the model's output to what a visitor sees: the mark, its range, and whether to ask the teacher.

web/decode.js is the JavaScript twin. Change both together: tests/make_cases.py holds them to the same decisions.
Numbers are added one at a time in a fixed order, because a different order can differ in the last digit and tip a
value that sits on a border. That is also why sum() isn't used: since Python 3.12 it adds decimals more exactly than
JavaScript does.
"""
import math
from collections.abc import Iterator
from dataclasses import dataclass

from marker.config import MARKS


@dataclass(frozen=True)
class Settings:
    cuts: tuple[float, ...]  # five borders between the average mark and the shown mark
    level: float  # the total probability a range must reach
    handover_line: float  # less sure than this and the essay goes to the teacher
    stretch: tuple[tuple[float, float], ...]  # (a, b) for each of the six language scores
    bands: tuple[float, ...]  # three borders between the four bands


@dataclass(frozen=True)
class Decision:
    mark: int
    low: int
    high: int
    confidence: float  # the probability of the shown mark
    hand_over: bool


def average_mark(p) -> float:
    total = 0.0
    for mark, probability in zip(MARKS, p, strict=True):
        total += mark * float(probability)
    if not math.isfinite(total):
        raise ValueError("the model's output is not a number")
    return total


def shown_mark(p, cuts) -> int:
    """1 + the number of cut-offs at or below the average mark."""
    average = average_mark(p)
    return 1 + sum(average >= cut for cut in cuts)


def grow(p, shown: int) -> Iterator[tuple[float, int]]:
    """The other marks in the order they join a range that starts at the shown mark, the likelier neighbour first.

    With each comes the total probability of the range just before it joins.
    """
    low = high = shown
    total = float(p[shown - 1])
    while low > 1 or high < 6:
        below = float(p[low - 2]) if low > 1 else -1.0
        above = float(p[high]) if high < 6 else -1.0
        if below >= above:  # equal neighbours: the lower mark joins first
            low -= 1
            yield total, low
            total += below
        else:
            high += 1
            yield total, high
            total += above


def mark_range(p, shown: int, level: float) -> tuple[int, int]:
    """The run of marks around the shown one, grown until its total probability reaches `level`."""
    low = high = shown
    for total, mark in grow(p, shown):
        if total >= level:
            break
        low, high = min(low, mark), max(high, mark)
    return low, high


def decide(p, settings: Settings, cut: bool = False) -> Decision:
    """`cut` sends the essay to the teacher whatever the model says: only its start was read, or its words are out of
    order.
    """
    mark = shown_mark(p, settings.cuts)
    low, high = mark_range(p, mark, settings.level)
    confidence = float(p[mark - 1])
    return Decision(mark, low, high, confidence, bool(cut or confidence < settings.handover_line))


def language_scores(raw, stretch) -> tuple[float, ...]:
    """Each score as a + b * raw, rounded to the nearest half step (ties go up) and kept within 1.0 to 5.0."""
    return tuple(min(5.0, max(1.0, math.floor(2 * (a + b * float(x)) + 0.5) / 2))
                 for x, (a, b) in zip(raw, stretch, strict=True))


def band(score: float, bands) -> int:
    """0 to 3: the number of borders at or below the score."""
    return sum(score >= border for border in bands)
