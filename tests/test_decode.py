import json

import numpy as np
import pytest

from marker.calibrate import needed_level
from marker.decode import Settings, average_mark, band, decide, language_scores, mark_range, shown_mark
from tests import make_cases

P = (0.02, 0.10, 0.50, 0.30, 0.07, 0.01)
CUTS = (1.5, 2.5, 3.5, 4.5, 5.5)
BANDS = (2.25, 3.25, 3.75)
SETTINGS = Settings(cuts=CUTS, level=0.75, handover_line=0.5, stretch=((0.0, 1.0),) * 6, bands=BANDS)


def test_average_and_shown():
    assert average_mark(P) == pytest.approx(3.33)
    assert shown_mark(P, CUTS) == 3


def test_average_on_a_cut_off_shows_the_higher_mark():
    assert shown_mark((0, 0, 0.5, 0.5, 0, 0), CUTS) == 4


@pytest.mark.parametrize("level, expected", [(0.0, (3, 3)), (0.75, (3, 4)), (0.88, (2, 4)), (1.0, (1, 6))])
def test_range_grows_by_the_likelier_neighbour(level, expected):
    assert mark_range(P, 3, level) == expected


def test_equal_neighbours_lower_first():
    assert mark_range((0, 0.25, 0.5, 0.25, 0, 0), 3, 0.7) == (2, 3)


def test_needed_level():
    assert needed_level(P, 3, 3) == 0.0
    assert needed_level(P, 3, 5) == pytest.approx(0.90, abs=1e-9)
    assert needed_level(P, 3, 1) == pytest.approx(0.97, abs=1e-9)


def test_range_holds_the_human_mark_exactly_when_the_level_passes_the_needed_one():
    for human in range(1, 7):
        needed = needed_level(P, 3, human)
        for level in (needed, np.nextafter(needed, np.inf)):
            low, high = mark_range(P, 3, level)
            assert (low <= human <= high) == (human == 3 or needed < level)


def test_decide():
    result = decide(P, SETTINGS)
    assert (result.mark, result.low, result.high, result.confidence, result.hand_over) == (3, 3, 4, 0.5, False)
    assert not result.hand_over  # a confidence exactly on the line is not below it
    assert decide(P, Settings(CUTS, 0.75, 0.51, SETTINGS.stretch, BANDS)).hand_over


def test_cut_essay_is_always_handed_over():
    sure = (0, 0, 1.0, 0, 0, 0)
    assert not decide(sure, SETTINGS).hand_over
    assert decide(sure, SETTINGS, cut=True).hand_over


def test_model_output_in_single_precision_is_accepted():
    result = decide(np.array(P, dtype=np.float32), SETTINGS)
    assert (type(result.mark), type(result.confidence), type(result.hand_over)) == (int, float, bool)


def test_range_stops_at_the_ends():
    assert mark_range((1.0, 0, 0, 0, 0, 0), 1, 1.5) == (1, 6)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_output_that_is_not_a_number_is_refused(bad):
    with pytest.raises(ValueError):
        decide((bad, 0, 0, 0, 0, 0), SETTINGS)


def test_language_scores_are_half_steps():
    stretch = ((0.0, 1.0),) * 5 + ((1.0, 2.0),)
    # Ties go up, in both languages. Python's round() would give 2.0 for the first.
    assert language_scores((2.25, 2.75, 3.1, 0.2, 7.0, 1.2), stretch) == (2.5, 3.0, 3.0, 1.0, 5.0, 3.5)


def test_bands():
    assert [band(score, BANDS) for score in (2.0, 2.5, 3.0, 3.5, 4.0)] == [0, 1, 1, 2, 3]
    assert band(2.25, BANDS) == 1  # a border belongs to the band above


def test_shared_cases_are_what_the_script_writes():
    assert make_cases.DECODE_FILE.read_bytes() == make_cases.render(make_cases.decode_cases())
    assert len(json.loads(make_cases.DECODE_FILE.read_text(encoding="utf-8"))["cases"]) >= 50
