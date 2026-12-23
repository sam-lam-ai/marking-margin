"""How many essays must a school mark before the marker's marks can be read on its own scale? (spec 9.4)

For each exam topic: draw n essays, turn the marker's average mark into the teachers' scale with a line a + b * x that
gives it the teachers' mean and spread on the drawn ones (as for the six language scores), and judge it on the rest.
The same is done with log(number of words), as a yardstick that sees only length.
"""
import math

import numpy as np

from marker.calibrate import tune_stretch
from marker.config import COVERAGE, SEED, TOP
from marker.stats import qwk

SIZES = (20, 50, 100, 200)


def _scale(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(a, b) that give a + b * x the mean and the spread of y. Without any spread in x there is nothing to spread out:
    every essay then gets the mean of y.
    """
    return tune_stretch(x, y) if np.ptp(x) else (float(y.mean()), 0.0)


def _half_points(values: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(2 * values + 0.5) / 2, 0, TOP)


def _one_draw(x: np.ndarray, teacher: np.ndarray, order: np.ndarray, n: int) -> tuple[float, float, float]:
    """(qwk, share held, half width of the range) on the essays that were not drawn."""
    drawn, rest = order[:n], order[n:]

    a, b = _scale(x[drawn], teacher[drawn])
    agreement = qwk(teacher[rest], _half_points(a + b * x[rest]))

    # Ranges: half of the drawn essays fit a line, and the other half show how far off it is. The predictions are not
    # rounded here, because rounding made the ranges too wide in a trial.
    fit, check = drawn[:n // 2], drawn[n // 2:]
    a, b = _scale(x[fit], teacher[fit])
    errors = np.sort(np.abs(teacher[check] - (a + b * x[check])))
    k = math.ceil(COVERAGE * (len(check) + 1))  # the k-th smallest error gives the width (conformal prediction)
    width = errors[k - 1] if k <= len(errors) else TOP
    held = float(np.mean(np.abs(teacher[rest] - (a + b * x[rest])) <= width))
    return np.nan if agreement is None else agreement, held, float(width)


def _summary(draws: np.ndarray, prefix: str) -> dict:
    """The median and the 5% to 95% spread over the repeats. `draws` has one row for each repeat: qwk, held, width."""
    found = {}
    for column, name in enumerate(("qwk", "held", "range_half_width")):
        values = draws[:, column][~np.isnan(draws[:, column])]
        low, middle, high = np.percentile(values, [5, 50, 95]) if len(values) else (None, None, None)
        for key, value in ((name, middle), (f"{name}_low", low), (f"{name}_high", high)):
            found[prefix + key] = None if value is None else float(value)
    return found


def school_curve(ai_average, teacher, words, topic, sizes=SIZES, repeats: int = 200, seed: int = SEED) -> list[dict]:
    """One row for each topic and size, and one for each size over all topics (topic "all").

    The "all" row takes the mean over the topics within each repeat, so that every topic has the same say. A topic with
    fewer than n + 2 essays is too small for size n, and "all" is then over the other topics.
    """
    ai_average, teacher = np.asarray(ai_average, dtype=float), np.asarray(teacher, dtype=float)
    length, topic = np.log(np.maximum(words, 1)), np.asarray(topic)
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        by_marker, by_words = [], []  # for each topic that is large enough: repeats x (qwk, held, width)
        for name in sorted(set(topic.tolist())):
            member = np.flatnonzero(topic == name)
            row = {"topic": name, "n": n, "essays": len(member)}
            if len(member) < n + 2:
                rows.append({**row, "too_small": True})
                continue
            marker, yardstick = np.empty((repeats, 3)), np.empty((repeats, 3))
            for repeat in range(repeats):
                order = rng.permutation(member)  # the same essays for the marker and for word count
                marker[repeat] = _one_draw(ai_average, teacher, order, n)
                yardstick[repeat] = _one_draw(length, teacher, order, n)
            by_marker.append(marker)
            by_words.append(yardstick)
            rows.append({**row, **_summary(marker, ""), **_summary(yardstick, "words_")})
        if by_marker:
            rows.append({"topic": "all", "n": n, "topics": len(by_marker),
                         **_summary(np.mean(by_marker, axis=0), ""),
                         **_summary(np.mean(by_words, axis=0), "words_")})
        else:
            rows.append({"topic": "all", "n": n, "topics": 0, "too_small": True})
    return rows
