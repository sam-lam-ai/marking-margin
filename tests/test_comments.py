"""The comment table of the mark page: every skill and band and every mark, in both languages."""
import json
import re
from pathlib import Path

from marker.config import MARKS, SKILLS
from tests.test_strings import COLLOQUIAL, COLLOQUIAL_WORDS, JOINED

ROOT = Path(__file__).resolve().parents[1]
TABLE = json.loads((ROOT / "web" / "comments.json").read_text(encoding="utf-8"))
STRINGS = json.loads((ROOT / "web" / "strings.json").read_text(encoding="utf-8"))
PAIRS = [pair for skill in SKILLS for pair in TABLE["skills"][skill]] + list(TABLE["marks"].values())


def test_there_are_24_comments_and_6_mark_descriptions():
    assert sorted(TABLE["skills"]) == sorted(SKILLS)
    assert [len(TABLE["skills"][skill]) for skill in SKILLS] == [4] * 6
    assert list(TABLE["marks"]) == [str(mark) for mark in MARKS]
    assert all(sorted(pair) == ["en", "zh"] for pair in PAIRS)


def test_the_english_is_short_and_no_text_is_used_twice():
    assert [pair["en"] for pair in PAIRS if not 12 <= len(pair["en"].split()) <= 35] == []
    for language in ("en", "zh"):
        assert len({pair[language] for pair in PAIRS}) == len(PAIRS)


def test_the_chinese_is_written_chinese_and_spaced():
    assert [pair["zh"] for pair in PAIRS if set(pair["zh"]) & set(COLLOQUIAL) or JOINED.search(pair["zh"])] == []


def test_no_colloquial_words():
    assert [pair["zh"] for pair in PAIRS if any(word in pair["zh"] for word in COLLOQUIAL_WORDS)] == []


def test_no_comment_states_a_plain_fact_about_the_essay():
    """The model gives only the band and saw nothing in the essay, so every comment says how things usually are."""
    comments = [pair for skill in SKILLS for pair in TABLE["skills"][skill]]
    hedge = re.compile(r"\b(usually|often|tends?|may|sometimes)\b")
    assert [pair["en"] for pair in comments if not hedge.search(pair["en"])] == []
    assert [pair["zh"] for pair in comments
            if not any(word in pair["zh"] for word in ("通常", "往往", "大多", "可能", "有時"))] == []


def test_a_mark_description_names_the_rubric():
    assert all("under a US rubric for grades 6 to 10" in pair["en"] for pair in TABLE["marks"].values())
    assert all("美國" in pair["zh"] for pair in TABLE["marks"].values())


def test_the_pages_have_a_name_for_every_skill_and_band():
    keys = [*(f"skill.{skill}" for skill in SKILLS), *(f"band.{band}" for band in range(4))]
    assert sorted(set(keys) - set(STRINGS["en"])) == []


def test_the_page_lists_the_skills_in_the_order_of_the_model():
    listed = re.search(r"const SKILLS = (\[[^\]]*\]);", (ROOT / "web" / "mark.js").read_text(encoding="utf-8"))
    assert tuple(json.loads(listed[1])) == SKILLS
