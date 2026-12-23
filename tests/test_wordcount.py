import numpy as np
import pytest

from marker.calibrate import cross_fit
from marker.data import Essay
from marker.wordcount import WordCountMarker, known_topics, left_out_marks


def test_wordcount_rises_with_length():
    marker = WordCountMarker().fit([100, 200, 400, 800], [1, 2, 3, 4])
    assert marker.average([100, 200, 400, 800]) == pytest.approx([1, 2, 3, 4])  # one mark for each doubling
    assert np.all(np.diff(marker.average([50, 300, 301, 1500])) > 0)


def essays(topic, lengths_and_marks, split):
    return [Essay(f"{topic}-{split}-{n}", " ".join(["word"] * length), topic, "newer", mark, {}, split)
            for n, (length, mark) in enumerate(lengths_and_marks)]


def test_a_left_out_topic_is_marked_by_the_other_topics_only():
    others = [(100, 1), (200, 2), (400, 3), (800, 4)] * 2
    upside_down = [(100, 4), (200, 3), (400, 2), (800, 1)] * 2  # would spoil the line if it were used
    too_high = [(100, 3), (200, 4), (400, 5), (800, 6)] * 20  # would spoil the cut-offs if they were used
    data = essays("Mars", upside_down, "fit") + essays("Mars", too_high, "dev")
    for topic in ("Venus", "Cars"):
        data += essays(topic, others, "fit") + essays(topic, others, "dev")
    marks = left_out_marks(data, ["Mars"])
    assert set(marks) == {e.id for e in data if e.topic == "Mars"}  # fit and dev essays alike
    assert [marks[f"Mars-fit-{n}"] for n in range(4)] == [1, 2, 3, 4]


def test_known_topics_take_the_line_from_fit_and_the_cut_offs_from_dev():
    data = essays("Venus", [(100, 1), (200, 2), (400, 3), (800, 4)] * 4, "fit")
    data += essays("Venus", [(100, 2), (200, 3), (400, 4), (800, 5)] * 4, "dev")  # one mark higher
    found = known_topics(data)
    assert found["a"] + found["b"] * np.log(100) == pytest.approx(1)  # the fit essays' line
    assert found["qwk"] == 1.0  # the cut-offs put the difference right


def test_cross_fitting_never_judges_an_essay_it_learned_from():
    values, human = np.arange(6.0), np.array([1, 1, 1, 2, 2, 2])
    first = np.array([True, False, True, False, True, False])
    seen = []

    def learn(v, h):
        seen.append(set(v))
        return lambda judged: [int(x in seen[-1]) + 1 for x in judged]  # 2 would mean: judged what it learned from

    shown, score = cross_fit(learn, values, human, first)
    assert list(shown) == [1] * 6
    assert score == 0.0
