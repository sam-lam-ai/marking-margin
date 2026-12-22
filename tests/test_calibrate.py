import numpy as np
import pytest

from marker.calibrate import (handover_line, needed_level, range_level, topic_weights, tune_cuts,
                              tune_stretch)
from marker.decode import mark_range, shown_mark
from marker.stats import qwk

PLAIN = (1.5, 2.5, 3.5, 4.5, 5.5)


def rising(cuts):
    return all(low < high for low, high in zip(cuts, cuts[1:]))


def shown(averages, cuts):
    return 1 + np.searchsorted(cuts, averages, side="right")


def test_range_level_covers():
    rng = np.random.default_rng(1)
    essays = []
    for _ in range(5000):
        centre = rng.uniform(1, 6)
        weights = np.exp(-(np.arange(1, 7) - centre) ** 2)
        p = rng.dirichlet(20 * weights / weights.sum())
        human = int(rng.choice(np.arange(1, 7), p=rng.dirichlet(20 * p + 0.01)))  # not quite what the model thinks
        essays.append((p, shown_mark(p, PLAIN), human))
    level = range_level(np.array([needed_level(*essay) for essay in essays]), np.ones(len(essays)))
    ranges = [mark_range(p, mark, level) for p, mark, _ in essays]
    held = np.mean([low <= human <= high for (low, high), (_, _, human) in zip(ranges, essays)])
    assert 0.90 <= held <= 0.91


def test_equal_weight_for_each_topic():
    rng = np.random.default_rng(2)
    easy, hard = rng.uniform(0.0, 0.6, 200), rng.uniform(0.4, 0.95, 200)
    topics = ["easy"] * 200 + ["hard"] * 200
    needed = np.concatenate([easy, hard])
    level = range_level(needed, topic_weights(topics))
    bigger = np.concatenate([np.tile(easy, 10), hard])
    bigger_topics = ["easy"] * 2000 + ["hard"] * 200
    assert range_level(bigger, topic_weights(bigger_topics)) == pytest.approx(level, abs=0.01)
    assert abs(range_level(bigger, np.ones(len(bigger))) - level) > 0.05  # without the weights it would move


def test_topic_weights():
    assert list(topic_weights(["a", "b", "a", "a"])) == pytest.approx([1 / 3, 1.0, 1 / 3, 1 / 3])


def test_handover_line():
    confidence = [n / 10 for n in range(10, 0, -1)]
    assert handover_line(confidence, np.ones(10)) == 0.4


def test_handover_line_counts_weight_not_essays():
    assert handover_line([0.1, 0.2, 0.3, 0.4], [6, 1, 1, 2], share=0.5) == 0.2


def test_handover_line_when_too_many_are_equally_sure():
    line = handover_line([0.8] * 10, np.ones(10))
    assert line > 0.8  # none of them can be told apart, so all go to the teacher


def test_tuned_cuts_rise_and_help():
    rng = np.random.default_rng(3)
    human = rng.choice(np.arange(1, 7), 1000, p=(0.05, 0.15, 0.40, 0.30, 0.08, 0.02))
    averages = 3.2 + 0.4 * (human - 3.2) + rng.normal(0, 0.15, 1000)  # pulled towards the middle
    cuts = tune_cuts(averages, human)
    assert len(cuts) == 5 and rising(cuts)
    assert qwk(human, shown(averages, cuts)) > qwk(human, shown(averages, PLAIN)) + 0.1
    assert cuts == tune_cuts(averages, human)


@pytest.mark.parametrize("human", [[3, 3, 3, 4, 4, 4], [3, 3, 3, 3, 3, 3], [1, 1, 1, 6, 6, 6], [6, 6, 6, 5, 5, 5]])
def test_tuned_cuts_with_marks_that_never_occur(human):
    cuts = tune_cuts([2.0, 2.0, 2.5, 3.0, 3.5, 3.5], human)
    assert len(cuts) == 5 and rising(cuts)
    assert all(isinstance(cut, float) and np.isfinite(cut) for cut in cuts)


def test_tuned_cuts_find_a_perfect_split():
    averages, human = [2.0, 2.1, 2.2, 2.3, 2.4, 2.45], [1, 2, 3, 4, 5, 6]
    assert list(shown(averages, tune_cuts(averages, human))) == human


def test_range_level_by_hand():
    # Not sorted, unequal weights. In order: 0.1 (weight 4), 0.2 (3), 0.3 (2), 0.5 (1).
    needed, weights = [0.5, 0.2, 0.1, 0.3], [1, 3, 4, 2]
    assert range_level(needed, weights, coverage=0.5) == np.nextafter(0.2, 1)  # goal 0.5 * 5/4 = 0.625
    assert range_level(needed, weights, coverage=0.6) == np.nextafter(0.3, 1)  # goal 0.75; without the 5/4 it would be 0.2
    assert range_level(needed, weights, coverage=0.9) == np.nextafter(0.5, 1)  # goal over 1, so every range


def test_handover_line_by_hand():
    # In order: 0.1 (weight 1), 0.2 (1), 0.3 (2), 0.4 (6).
    assert handover_line([0.4, 0.1, 0.3, 0.2], [6, 1, 2, 1], share=0.3) == 0.4


@pytest.mark.parametrize("human", ["3", 0, 7])
def test_needed_level_refuses_what_is_not_a_mark(human):
    with pytest.raises(ValueError):
        needed_level((0.02, 0.10, 0.50, 0.30, 0.07, 0.01), 3, human)


def test_tuned_cuts_when_the_lowest_marks_never_occur():
    averages, human = [4.5, 3.5, 4.5, 4.5, 3.7, 2.9], [6, 4, 6, 6, 4, 4]
    assert list(shown(averages, tune_cuts(averages, human))) == human


@pytest.mark.parametrize("mark", range(1, 7))
def test_tuned_cuts_when_every_human_mark_is_the_same(mark):
    averages = [2.0, 2.0, 2.5, 3.0, 3.5, 3.5]
    assert list(shown(averages, tune_cuts(averages, [mark] * 6))) == [mark] * 6


def test_tune_stretch():
    raw, human = np.array([2.0, 2.5, 3.0, 3.5]), np.array([1.0, 2.0, 3.5, 4.5])
    a, b = tune_stretch(raw, human)
    assert np.mean(a + b * raw) == pytest.approx(human.mean())
    assert np.std(a + b * raw) == pytest.approx(human.std())
    with pytest.raises(ValueError):
        tune_stretch([3.0, 3.0, 3.0], [1.0, 2.0, 3.0])
