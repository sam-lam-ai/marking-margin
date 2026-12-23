import json
from pathlib import Path

import pytest

from marker.textrules import COMMON, RULES, count_words, odd_order, refusal
from tests import make_cases

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


ORDINARY = fixture("ordinary_texts.json")
BAD = fixture("bad_inputs.json")


def test_each_rule():
    fifty = " ".join(ORDINARY[0].split()[:50])
    assert count_words(fifty) == 50
    assert refusal(fifty, RULES) is None
    assert refusal(" ".join(fifty.split()[:49]), RULES) == "short"
    assert refusal("我認為中學應該延遲上課時間，因為很多學生每天早上都很疲倦。" * 5, RULES) == "not_english"
    french = next(item["text"] for item in BAD if item["kind"] == "other_language")
    assert refusal(french, RULES) == "not_english"
    assert refusal("\n\n".join([ORDINARY[5]] * 5), RULES) == "repeated"
    assert refusal("\n\n".join([ORDINARY[5]] * 2), RULES) == "repeated"  # pasted exactly twice
    short_double = " ".join(ORDINARY[0].split()[:27])
    assert refusal(short_double + "\n\n" + short_double, RULES) == "repeated"
    commented_code = [item["text"] for item in BAD if item["kind"] == "code"][-2:]
    assert [refusal(text, RULES) for text in commented_code] == ["not_english"] * 2


@pytest.mark.parametrize("name, text, expected", make_cases.edge_cases(), ids=lambda value: str(value)[:40])
def test_limits(name, text, expected):
    assert refusal(text, RULES) == expected


@pytest.mark.parametrize("name, text, expected", make_cases.order_cases(), ids=lambda value: str(value)[:40])
def test_word_order(name, text, expected):
    assert odd_order(text, RULES) is expected
    if count_words(text):
        assert refusal(text, RULES) is None  # odd word order alone never refuses a text


def test_lines_to_write_on_do_not_count_as_code():
    worksheet = "Name: ____________  Class: ______  Date: __________\n\n" + ORDINARY[0]
    assert refusal(worksheet, RULES) is None


def test_nothing_to_read_is_not_english():
    for text in ("", "   \n", "123 456 !!! 🙂"):
        assert refusal(text, RULES) == "not_english"


def test_words_are_runs_of_a_to_z_with_apostrophes_inside():
    assert count_words("Don't stop: the boys’ well-known 'quoted' word, 42 times!") == 9


def test_capitals_do_not_change_the_answer():
    for text in (ORDINARY[0], ORDINARY[5] * 5):
        assert refusal(text.upper(), RULES) == refusal(text, RULES)


def test_odd_characters_are_not_refused():
    sample = make_cases.odd_sample()
    assert all(odd in sample for odd in ("“", "’", "😴", "\r\n", "\u00a0"))
    assert refusal(sample, RULES) is None


def test_ordinary_texts_are_not_refused():
    assert len(ORDINARY) == 50  # simple school English first, then formal English, then texts with numbers and labels
    for text in ORDINARY:
        assert 50 <= count_words(text) <= 300
        assert refusal(text, RULES) is None, text[:60]
        assert not odd_order(text, RULES), text[:60]


@pytest.mark.parametrize("kind, number", [("gibberish", 8), ("chinese", 8), ("other_language", 6), ("code", 8),
                                          ("repeated", 8), ("short", 6)])
def test_kinds_that_rules_must_catch(kind, number):
    texts = [item["text"] for item in BAD if item["kind"] == kind]
    assert len(texts) == number
    let_through = [text[:16] for text in texts if refusal(text, RULES) is None]
    # A known gap: invented words inside English grammar look like English to every rule (docs/decisions.md).
    assert let_through == (["The florpen grib"] if kind == "gibberish" else [])


def test_repeated_and_short_texts_are_refused_for_their_own_reason():
    for item in BAD:
        if item["kind"] in ("repeated", "short"):
            assert refusal(item["text"], RULES) == item["kind"]


def test_common_words_are_200_lower_case_words_in_order():
    words = json.loads((make_cases.FIXTURES.parents[1] / "web" / "common_words.json").read_text(encoding="utf-8"))
    assert words == sorted(set(words)) and len(words) == 200 == len(COMMON)
    assert all(word.isascii() and word.isalpha() and word.islower() for word in words)


def test_shared_cases_are_up_to_date():
    assert make_cases.REFUSAL_FILE.read_bytes() == make_cases.render(make_cases.refusal_cases())
