"""The school curve, on simulated essays only: no real exam mark is used here."""
import numpy as np
import pytest

from eval.school import _scale, school_curve


def simulated(noise: float, essays: int = 600):
    rng = np.random.default_rng(1)
    ai = rng.uniform(1, 6, essays)
    teacher = np.clip(3 + 2.5 * ai + rng.normal(0, noise, essays), 0, 20)
    words = rng.integers(50, 300, essays)
    return ai, np.round(2 * teacher) / 2, words, np.array(["a", "b"] * (essays // 2))


def rows(curve, topic):
    return {row["n"]: row for row in curve if row["topic"] == topic}


def test_school_curve():
    exact = school_curve(*simulated(noise=0.0), sizes=(20,), repeats=50)
    assert rows(exact, "a")[20]["qwk"] >= 0.99
    assert rows(exact, "all")[20]["qwk"] >= 0.99

    curve = school_curve(*simulated(noise=2.0, essays=4000), sizes=(20, 200), repeats=200)
    assert set(rows(curve, "all")) == {20, 200}
    # Aimed at 90%: with a finite sample the k-th smallest error gives a little over it for 20 essays.
    assert 0.88 <= rows(curve, "all")[200]["held"] <= 0.94
    assert 0.88 <= rows(curve, "all")[20]["held"] <= 0.94
    row = rows(curve, "a")[200]
    assert row["qwk_low"] <= row["qwk"] <= row["qwk_high"]
    assert row["qwk"] > row["words_qwk"]  # word count says nothing about these made-up marks


def test_the_line_keeps_the_teachers_mean_and_spread():
    ai, teacher, _, _ = simulated(noise=3.0, essays=40)
    a, b = _scale(ai, teacher)
    assert (a + b * ai).mean() == pytest.approx(teacher.mean())
    assert (a + b * ai).std() == pytest.approx(teacher.std())
    assert b > 0


def test_drawn_essays_without_any_spread():
    ai, teacher, words, topic = simulated(noise=1.0, essays=100)
    assert _scale(np.full(10, 3.0), teacher[:10]) == (teacher[:10].mean(), 0.0)
    assert _scale(ai[:10], np.full(10, 12.0)) == pytest.approx((12.0, 0.0))
    for marks, given in ((np.full(100, 3.0), teacher), (ai, np.full(100, 12.0))):
        rows_of = rows(school_curve(marks, given, words, topic, sizes=(20,), repeats=5), "all")[20]
        assert rows_of["held"] is not None and rows_of["range_half_width"] is not None


def test_a_topic_too_small_for_a_size_is_said_to_be():
    curve = school_curve(*simulated(noise=1.0, essays=100), sizes=(20, 100), repeats=5)
    assert rows(curve, "a")[100] == {"topic": "a", "n": 100, "essays": 50, "too_small": True}
    assert "qwk" in rows(curve, "a")[20]
    assert rows(curve, "all")[100]["too_small"]
