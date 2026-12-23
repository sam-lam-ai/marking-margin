"""Fairness: how the marker's marks compare with the human marks for each group of students.

Group labels are used here to measure, and nowhere else.
"""
import numpy as np

from marker.config import MIN_GROUP
from marker.stats import boot, qwk, smd


def _smd(human, ai, member) -> float | None:
    # The yardstick is the spread of all the human marks, so it is worked out again for every resample.
    return smd(human[member], ai[member], sd=float(human.std()))


def _qwk(human, ai, member) -> float | None:
    return qwk(human[member], ai[member])


def group_rows(human, ai, groups, minimum: int = MIN_GROUP) -> list[dict]:
    """One row for each value of each label in `groups` (one dict of labels for each essay).

    `smd` is the marker's mean minus the raters' mean: above 0 the marker is softer on the group than the raters were,
    below 0 harder.

    A group with fewer than `minimum` essays gets no figures. An essay without a label is in none of its groups.
    """
    human, ai = np.asarray(human, dtype=float), np.asarray(ai, dtype=float)
    rows = []
    for label in sorted({label for labels in groups for label in labels}):
        for value in sorted({labels[label] for labels in groups if label in labels}):
            member = np.array([labels.get(label) == value for labels in groups])
            row = {"group": label, "value": value, "n": int(member.sum())}
            if row["n"] < minimum:
                row["too_small"] = True
            else:
                for name, measure in (("smd", _smd), ("qwk", _qwk)):
                    row[name] = measure(human, ai, member)
                    row[f"{name}_low"], row[f"{name}_high"] = boot(measure, human, ai, member)
            rows.append(row)
    return rows
