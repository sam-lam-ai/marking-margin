"""The nine targets, each just met and just missed."""
import copy

import pytest

from eval.targets import targets
from marker.config import SKILLS


def figure(value, low=None, high=None):
    return {"value": value, "low": value if low is None else low, "high": value if high is None else high}


def passing() -> dict:
    groups = [{"group": "g", "value": "x", "n": 300, "smd": 0.02, "smd_low": 0.0, "smd_high": 0.04},
              {"group": "g", "value": "y", "n": 300, "smd": -0.03, "smd_low": -0.05, "smd_high": -0.01},
              {"group": "g", "value": "z", "n": 10, "too_small": True}]
    return {
        "overall": {"qwk": figure(0.80), "full_model": {"eight_bit_minus_full": figure(-0.002)}},
        "new_topics": {"qwk": figure(0.72), "ranges_held": figure(0.90), "same_gain": figure(0.07)},
        "language": {"skills": {skill: {"margin": figure(0.02)} for skill in SKILLS}},
        "fairness": {"overall": {"site_model": groups, "new_topic_marks": []}},
        "comparison": {"difference_from_better": figure(0.05, 0.02, 0.08),
                       "word_count_on_new_topics": figure(0.70)},
        "speed": {"median_s": 1.0},
    }


def rows(results) -> dict:
    return {row["id"]: row for row in targets(results)}


def test_nine_rows_in_order():
    assert [row["id"] for row in targets(passing())] == ["1", "2", "3", "4", "5", "6a", "6b", "7a", "7b"]
    assert all(row["met"] for row in targets(passing()))
    assert all(set(row) >= {"id", "name", "bar", "value", "low", "high", "met"} for row in targets(passing()))
    # The word-count figure travels with target 3, so that no page can show one without the other.
    assert rows(passing())["3"]["word_count"] == 0.70


def put(results, path, value):
    *keys, last = path
    for key in keys:
        results = results[key]
    results[last] = value


@pytest.mark.parametrize("target, path, met, missed", [
    ("1", ("overall", "qwk", "value"), 0.7800, 0.7799),
    ("2", ("language", "skills", "syntax", "margin", "value"), 0.0, -0.0001),
    ("3", ("new_topics", "qwk", "value"), 0.7000, 0.6999),
    ("4", ("comparison", "difference_from_better", "low"), 0.0001, 0.0),
    ("5", ("fairness", "overall", "site_model", 0, "smd"), 0.1000, 0.1001),
    ("5", ("fairness", "overall", "site_model", 1, "smd"), -0.1000, -0.1001),
    ("6a", ("new_topics", "ranges_held", "value"), 0.8800, 0.8799),
    ("6b", ("new_topics", "same_gain", "value"), 0.70 - 0.65, 0.0499),  # 0.70 - 0.65 is a hair under 0.05
    ("7a", ("overall", "full_model", "eight_bit_minus_full", "value"), -0.0100, -0.0101),
    ("7a", ("overall", "full_model", "eight_bit_minus_full", "value"), 0.0100, 0.0101),
    ("7b", ("speed", "median_s"), 5.0, 5.001),
])
def test_targets_at_the_bar(target, path, met, missed):
    for value, expected in ((met, True), (missed, False)):
        results = copy.deepcopy(passing())
        put(results, path, value)
        assert rows(results)[target]["met"] is expected, value


def test_target_2_needs_all_six():
    results = passing()
    put(results, ("language", "skills", "grammar", "margin"), figure(-0.01, -0.03, 0.01))
    row = rows(results)["2"]
    assert (row["met"], row["value"], row["low"], row["high"]) == (False, -0.01, -0.03, 0.01)


def test_target_5_needs_every_group():
    results = passing()
    worst = {"group": "h", "value": "w", "n": 250, "smd": -0.2, "smd_low": -0.3, "smd_high": -0.1}
    results["fairness"]["overall"]["site_model"].append(worst)
    row = rows(results)["5"]
    assert (row["met"], row["value"], row["low"], row["high"]) == (False, -0.2, -0.3, -0.1)


def test_a_figure_that_could_not_be_worked_out_is_not_met():
    results = passing()
    put(results, ("new_topics", "qwk"), {"value": None, "low": None, "high": None})
    results["fairness"]["overall"]["site_model"] = []
    assert rows(results)["3"]["met"] is False and rows(results)["5"]["met"] is False
