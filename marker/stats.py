"""The measures behind every published figure: agreement, average difference and their intervals.

web/stats.js is the JavaScript twin. Change both together: tests/make_cases.py holds them to the same figures.
All variances and standard deviations are over n.
"""
import numpy as np

from marker.config import SEED

# Room for binary arithmetic: 0.4 - 0.3 comes out a hair over 0.1.
_SLACK = 1e-9


def _lists(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"the lists differ in length: {len(a)} and {len(b)}")
    return a, b


def _mean_and_variance(values: np.ndarray) -> tuple[float, float]:
    # A list without spread is found by looking, because its computed variance can be a tiny number above 0.
    if values.min() == values.max():
        return float(values[0]), 0.0
    return float(values.mean()), float(values.var())


def qwk(a, b) -> float | None:
    """Quadratic weighted kappa: 1 is perfect, 0 is chance. None when it can't be worked out."""
    a, b = _lists(a, b)
    if not len(a):
        return None
    mean_a, variance_a = _mean_and_variance(a)
    mean_b, variance_b = _mean_and_variance(b)
    below = variance_a + variance_b + (mean_a - mean_b) ** 2
    if below == 0:
        return None
    covariance = float(((a - mean_a) * (b - mean_b)).mean()) if variance_a and variance_b else 0.0
    return 2 * covariance / below


def smd(human, ai, sd: float | None = None) -> float | None:
    """How far the AI's mean is from the human mean, in standard deviations (by default those of `human`)."""
    human, ai = _lists(human, ai)
    if not len(human):
        return None
    mean_human, variance = _mean_and_variance(human)
    if sd is None:
        sd = variance ** 0.5
    if sd == 0:
        return None
    return (_mean_and_variance(ai)[0] - mean_human) / sd


def _share(hits: np.ndarray) -> float:
    if not len(hits):
        raise ValueError("the lists are empty")
    return float(hits.mean())


def same(a, b) -> float:
    """The share of essays with identical marks."""
    a, b = _lists(a, b)
    return _share(a == b)


def within(a, b, step: float) -> float:
    """The share of essays whose two marks are at most `step` apart."""
    a, b = _lists(a, b)
    return _share(np.abs(a - b) <= step + _SLACK)


def boot(fn, *columns, times: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """The 95% interval of fn(*columns) by bootstrap over essays: all columns are resampled together.

    Resamples that give no figure are left out. (None, None) if that is all of them.
    """
    columns = [np.asarray(column) for column in columns]
    for column in columns[1:]:
        if len(column) != len(columns[0]):
            raise ValueError(f"the columns differ in length: {len(columns[0])} and {len(column)}")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(times):
        drawn = rng.integers(0, len(columns[0]), len(columns[0]))
        value = fn(*(column[drawn] for column in columns))
        if value is not None:
            values.append(value)
    if not values:
        return None, None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_boot(fn, human, ai_1, ai_2, times: int = 2000, seed: int = SEED) -> tuple[float, float, float]:
    """fn(human, ai_1) - fn(human, ai_2) and its 95% interval, both markers judged on the same resampled essays."""
    def difference(h, one, two):
        first, second = fn(h, one), fn(h, two)
        return None if first is None or second is None else first - second

    value = difference(human, ai_1, ai_2)
    if value is None:
        return None, None, None
    return (value, *boot(difference, human, ai_1, ai_2, times=times, seed=seed))
