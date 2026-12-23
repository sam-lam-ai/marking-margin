import numpy as np
import pytest

from eval.groups import group_rows
from marker.config import MIN_GROUP


def test_group_rows():
    """200 essays with one label, 199 with another, and 100 with no label at all, whose marks spread much wider."""
    human = np.concatenate([np.tile([3, 4], 100), np.tile([3, 4], 100)[:199], np.tile([1, 6], 50)])
    ai = human + 1
    groups = [{"gender": "F"}] * 200 + [{"gender": "M"}] * 199 + [{}] * 100
    large, small = group_rows(human, ai, groups)

    assert MIN_GROUP == 200
    assert small == {"group": "gender", "value": "M", "n": 199, "too_small": True}
    assert (large["group"], large["value"], large["n"]) == ("gender", "F", 200)
    assert set(large) == {"group", "value", "n", "smd", "smd_low", "smd_high", "qwk", "qwk_low", "qwk_high"}
    # The difference of 1 mark is divided by the spread of all the human marks, not by that of the group (0.5).
    assert large["smd"] == pytest.approx(1 / human.std())
    # Every essay differs by 1, so only a spread worked out again in each resample can give the interval a width.
    assert large["smd_low"] < large["smd"] < large["smd_high"]
    assert large["qwk_low"] <= large["qwk"] <= large["qwk_high"]


def test_every_label_has_its_own_rows():
    groups = [{"gender": "F", "disability": "no"}, {"gender": "M"}] * 3
    rows = group_rows([3, 4] * 3, [3, 4] * 3, groups, minimum=1)
    assert [(r["group"], r["value"], r["n"]) for r in rows] == [("disability", "no", 3), ("gender", "F", 3),
                                                                ("gender", "M", 3)]
