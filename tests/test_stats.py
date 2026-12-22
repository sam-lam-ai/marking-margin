import json

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from marker.stats import boot, paired_boot, qwk, same, smd, within
from tests import make_cases


def test_qwk_known_values():
    assert qwk([1, 2, 3, 4], [2, 3, 4, 5]) == pytest.approx(0.7142857)
    assert qwk([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert qwk([1, 2, 5, 5], [1, 2, 5, 5]) == pytest.approx(1)


def test_qwk_matches_scikit_learn():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = rng.integers(1, 7, 200)
        b = np.clip(a + rng.integers(-2, 3, 200), 1, 6)
        expected = cohen_kappa_score(a, b, labels=list(range(1, 7)), weights="quadratic")
        assert qwk(a, b) == pytest.approx(expected, abs=1e-9)


def test_no_spread():
    assert qwk([3, 3, 3], [3, 3, 3]) is None
    assert qwk([3, 3, 3], [4, 4, 4]) == 0.0
    assert smd([3, 3, 3], [4, 4, 4]) is None
    # A computed variance of these is a tiny number above 0, not 0.
    assert qwk([0.1] * 3, [0.1] * 3) is None
    assert smd([0.1] * 3, [0.2] * 3) is None


def test_empty_lists_never_give_nan():
    assert qwk([], []) is None
    assert smd([], []) is None
    for measure in (same, lambda a, b: within(a, b, 1)):
        with pytest.raises(ValueError):
            measure([], [])


@pytest.mark.parametrize("measure", [qwk, smd, same, lambda a, b: within(a, b, 1)])
def test_lists_of_different_lengths_are_refused(measure):
    with pytest.raises(ValueError):
        measure([1, 2, 3], [1, 2])


def test_smd():
    assert smd([1, 2, 3, 4, 5], [2, 3, 4, 5, 6]) == pytest.approx(0.7071068)
    assert smd([1, 2, 3], [2, 3, 4], sd=2.0) == pytest.approx(0.5)


def test_same_and_within():
    assert same([1, 2, 3, 4], [1, 2, 4, 6]) == 0.5
    assert within([1, 2, 3, 4], [1, 2, 4, 6], 1) == 0.75
    assert within([0.4], [0.3], 0.1) == 1.0  # 0.4 - 0.3 is a hair over 0.1 in binary


def test_boot_surrounds_the_figure_and_repeats():
    rng = np.random.default_rng(2)
    human = rng.integers(1, 7, 300)
    ai = np.clip(human + rng.integers(-1, 2, 300), 1, 6)
    low, high = boot(qwk, human, ai, times=500)
    assert low < qwk(human, ai) < high
    assert (low, high) == boot(qwk, human, ai, times=500)
    assert (low, high) != boot(qwk, human, ai, times=500, seed=8)


def test_boot_leaves_out_resamples_without_a_figure():
    assert boot(qwk, [3, 3, 3], [3, 3, 3], times=50) == (None, None)
    low, high = boot(qwk, [3, 3, 4], [3, 3, 4], times=200)  # some resamples hold only 3s
    assert (low, high) == pytest.approx((1.0, 1.0))


@pytest.mark.parametrize("second", [[1, 2], [1, 2, 3, 4]])
def test_boot_refuses_columns_of_different_lengths(second):
    with pytest.raises(ValueError):
        boot(lambda a, b: 1.0, [1, 2, 3], second, times=5)


def test_paired_boot():
    rng = np.random.default_rng(3)
    human = rng.integers(1, 7, 300)
    good = np.clip(human + rng.integers(-1, 2, 300), 1, 6)
    poor = np.clip(human + rng.integers(-3, 4, 300), 1, 6)
    difference, low, high = paired_boot(qwk, human, good, poor, times=500)
    assert difference == pytest.approx(qwk(human, good) - qwk(human, poor))
    assert 0 < low < difference < high
    assert paired_boot(qwk, human, good, good, times=100) == (0.0, 0.0, 0.0)
    assert paired_boot(qwk, [3, 3], [3, 3], [3, 3], times=20) == (None, None, None)


def test_shared_cases_are_what_the_script_writes():
    assert make_cases.STATS_FILE.read_bytes() == make_cases.render(make_cases.stats_cases())
    assert len(json.loads(make_cases.STATS_FILE.read_text(encoding="utf-8"))["cases"]) >= 50


def test_boot_takes_a_column_of_labels():
    assert boot(lambda a, group: float((group == "x").mean()), [1, 2, 3], ["x"] * 3, times=5) == (1.0, 1.0)
