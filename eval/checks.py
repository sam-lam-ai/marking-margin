"""What stage 1 leaves out, and its reasons to stop: something in the test files that the training files don't have.

Such a thing could change a published figure without a word, a label spelt in a new way most of all. A message names
the set, the label and its value, and how many essays: never a mark, a text or an id.
"""
from collections import Counter

import pandas as pd

from eval.freeze import StopRun
from marker.config import TOP
from marker.data import usable

MOST_LEFT_OUT = 0.01  # no usable text or mark; in the training files there is none
MOST_WITHOUT_LABEL = 0.10  # at most 2.3% of the newer training essays lack one
MOST_WITHOUT_RATINGS = 0.05  # 0.4% of the training essays lack two complete ratings
MOST_NEAR_COPIES = 0.01  # about 0.1% of the newer training essays have a copy among the others
NEXT = 'repair the reader or the limit, run python -m eval.freeze --after-crash "what was fixed", commit, run again'
_SHOWN, _LENGTH = 5, 40  # a value that sits in the wrong column must not print at length


def stop(found: str) -> StopRun:
    """A reason to stop before anything is marked. It ends with what to do."""
    return StopRun(f"{found}. To go on: {NEXT}.")


def _usable_exam(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    no_text = table["text"].fillna("").str.strip() == ""
    bad_mark = ~table["teacher"].between(0, TOP) & ~no_text
    return table[~no_text & ~bad_mark], {"no_text": int(no_text.sum()), "no_mark": int(bad_mark.sum())}


def _usable_language(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """As `usable`, and every score must lie within the scale, 1 to 5: a 0 means that no score was given."""
    no_text = table["text"].fillna("").str.strip() == ""
    bad_mark = ~table["scores"].map(lambda scores: all(1 <= score <= 5 for score in scores)) & ~no_text
    return table[~no_text & ~bad_mark], {"no_text": int(no_text.sum()), "no_mark": int(bad_mark.sum())}


USABLE = {"asap": usable, "language": _usable_language, "csee": _usable_exam}


def left_out_limit(name: str, essays: int, lost: dict[str, int]) -> None:
    count = lost["no_text"] + lost["no_mark"]
    if count > MOST_LEFT_OUT * essays:
        raise stop(f"{name}: {count} of {essays} essays lack a text or a usable mark (limit {MOST_LEFT_OUT:.0%})")


def near_copy_limit(name: str, essays: int, copies: int) -> None:
    """Many copies would mean that the file holds training essays."""
    if copies > MOST_NEAR_COPIES * essays:
        raise stop(f"{name}: {copies} of {essays} essays are near-copies of training essays "
                   f"(limit {MOST_NEAR_COPIES:.0%})")


def labels(name: str, groups, keys, training: list[dict]) -> dict[str, int]:
    """`groups` and `training` hold one dict of labels for each essay. Returns how many essays lack each label."""
    without = {}
    for key in keys:
        seen = Counter(labels.get(key) for labels in groups)
        without[key] = seen.pop(None, 0)
        new = sorted(set(seen) - {labels.get(key) for labels in training})
        if new:
            listed = ", ".join(f"the value '{value[:_LENGTH]}' on {seen[value]} essays" for value in new[:_SHOWN])
            raise stop(f"{name}: label {key} has {listed}, which the training file lacks")
        if without[key] > MOST_WITHOUT_LABEL * len(groups):
            raise stop(f"{name}: label {key} is missing on {without[key]} essays (limit {MOST_WITHOUT_LABEL:.0%})")
    return without


def ratings(ids: list[str], found: dict) -> None:
    lacking = sum(i not in found for i in ids)
    if lacking > MOST_WITHOUT_RATINGS * len(ids):
        raise stop(f"language: {lacking} essays lack two complete ratings (limit {MOST_WITHOUT_RATINGS:.0%})")
