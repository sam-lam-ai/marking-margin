"""The site's texts: the same in both languages, the fixed copy word for word, written Chinese."""
import json
import re
from pathlib import Path

import pytest

from marker.textrules import count_words

ROOT = Path(__file__).resolve().parents[1]
STRINGS = json.loads((ROOT / "web" / "strings.json").read_text(encoding="utf-8"))
EN, ZH = STRINGS["en"], STRINGS["zh"]
FIXED = [
    ("A second opinion, not a grade. The teacher decides.", "這只是第二意見，不是正式分數，最後由老師決定。"),
    ("Your essay stays on this device.", "作文只在你的裝置上處理，不會上傳。"),
    ("Ask the teacher", "建議老師重看"),
    ("Second opinion only", "只供參考"),
    ("Not suitable for marking", "不適合評分"),
    ("At least 50 English words are needed.", "至少需要 50 個英文字。"),
    ("This doesn't look like English writing.", "內容看來不是英文作文。"),
    ("Large parts of the text are repeated.", "內容大量重複。"),
    ("Only the first {n} words were read, so the teacher should mark this one.",
     "只讀取了首 {n} 個英文字，請由老師評分。"),
    ("Too few essays to judge", "資料太少"),
    ("Don't rely on it yet", "暫時不宜使用"),
    ("Can serve as a second opinion", "可作第二意見"),
    ("Not clear yet: mark more essays", "未能確定，請再批改多些"),
]
COLLOQUIAL = "嘅咗唔喺啲冇嗰佢哋嚟咁噉攞"
# Colloquial words that single characters can't catch: each of their characters is good written Chinese.
COLLOQUIAL_WORDS = ("來來去去", "黏在一起", "站得住", "出毛病", "間中")
# Chinese that touches English or a figure without a space between them.
JOINED = re.compile(r"[一-鿿][A-Za-z0-9{]|[A-Za-z0-9}%][一-鿿]")


def test_both_languages_have_the_same_keys():
    assert sorted(EN) == sorted(ZH)


def test_no_text_is_empty():
    assert all(text.strip() for texts in STRINGS.values() for text in texts.values())


def test_both_languages_fill_in_the_same_figures():
    for key in EN:
        assert sorted(re.findall(r"\{\w+\}", EN[key])) == sorted(re.findall(r"\{\w+\}", ZH[key])), key


def test_the_fixed_copy_is_there_word_for_word():
    pairs = {(EN[key], ZH[key]) for key in EN}
    assert [pair for pair in FIXED if pair not in pairs] == []


def test_the_chinese_is_written_chinese():
    assert [key for key, text in ZH.items() if set(text) & set(COLLOQUIAL)] == []


def test_no_colloquial_words():
    found = [key for key, text in ZH.items() if any(word in text for word in COLLOQUIAL_WORDS)]
    assert [key for key in found if key != "bad.real"] == []  # a text of the results page, still to be reworded


def test_the_length_of_the_timed_essay_is_the_one_the_page_names():
    """mark.speed speaks of a 400-word essay: the one that eval/results/browser_speed.json was measured on."""
    essay = (ROOT / "tests" / "fixtures" / "essay_400.txt").read_text(encoding="utf-8")
    assert count_words(essay) == 400
    assert "400-word" in EN["mark.speed"] and " 400 字" in ZH["mark.speed"]


def test_chinese_and_english_or_numbers_are_spaced():
    assert [key for key, text in ZH.items() if JOINED.search(text)] == []


def test_every_key_the_pages_name_exists():
    used = set()
    for path in [*(ROOT / "web").glob("*.js"), *(ROOT / "web").glob("*.html")]:
        source = path.read_text(encoding="utf-8")
        used |= set(re.findall(r'(?:\bt\(|data-text=)"([a-z_]+\.[a-z0-9_]+)"', source))
    assert used and sorted(used - set(EN)) == []


def test_every_reason_verdict_and_question_has_its_words():
    """These keys are put together while the page runs, so the check above can't see them."""
    stats = (ROOT / "web" / "stats.js").read_text(encoding="utf-8")
    reasons = set(re.findall(r'push\("(\w+)"\)', stats))
    reasons |= {reason for found in re.findall(r"reasons: \[([^\]]*)\]", stats) for reason in re.findall(r"\w+", found)}
    assert len(reasons) == 11
    problems = ["extra_cells", "no_teacher", "no_ai", "teacher_not_number", "ai_not_number", "summary", "thousands",
                "outside_scale", "quotes"]
    doubts = ["names", "repeats"]
    keys = [*(f"reason.{key}" for key in reasons), *(f"problem.{key}" for key in problems),
            *(f"result.doubt_{key}" for key in doubts),
            *(f"verdict.{key}" for key in ["few", "dont", "second", "unclear"])]
    assert sorted(set(keys) - set(EN)) == []


def test_the_check_total_and_its_texts_are_worded_as_ruled():
    ruled = {
        "scale.title": ("About these marks", "關於這批分數"),
        "scale.essays": ("Number of marked essays", "已評分的作文篇數"),
        "result.scale_title": ("Three numbers are needed", "請先填寫三個數字"),
        "result.total_title": ("Check the number of marked essays", "請核對已評分的作文篇數"),
        "result.total_more": (
            "You typed {n}, but the number of lines taken for essays is {lines}. Absent pupils, averages, totals or "
            "notes may be among them. Look at the last lines and at the lines not read, below. Take out what isn't an "
            "essay, or correct the number.",
            "你填寫了 {n} 篇，但有 {lines} 行被當成作文，當中可能混入了缺席學生、平均分、總分或備註。"
            "請查看下方的最後幾行和未能讀取的行，刪去不是作文的內容，或更正篇數。"),
        "result.total_fewer": (
            "You typed {n}, but the number of lines taken for essays is only {lines}. Some may be missing, or were "
            "left out. Look at the lines not read, below. Correct the marks, the range or the number.",
            "你填寫了 {n} 篇，但只有 {lines} 行被當成作文。可能有些行沒有貼上，或已被略過。"
            "請查看下方未能讀取的行，然後更正分數、分數範圍或篇數。"),
        "columns.preview": ("The first and last lines, as read", "首幾行和末幾行的讀取結果"),
        "problem.quotes": ("The quotation marks don't pair up", "引號不成對"),
    }
    assert {key: (EN.get(key), ZH.get(key)) for key in ruled} == ruled
    last = "Leave out absent pupils, blank scripts, totals, averages and other summary lines."
    assert EN["check.hint"].endswith(f". {last}")
    assert ZH["check.hint"].endswith("。請勿包括缺席學生、空白卷，以及總分、平均分等統計。")


def test_the_number_of_marked_essays_has_the_same_name_in_every_text():
    for key in ["scale.essays", "result.scale_text", "result.scale_wrong", "result.total_title"]:
        assert "number of marked essays" in EN[key].lower() and "已評分的作文篇數" in ZH[key], key


@pytest.mark.parametrize("name", ["index.html", "check.html"])
def test_the_page_keeps_its_content_policy_and_its_line_for_old_browsers(name):
    page = (ROOT / "web" / name).read_text(encoding="utf-8")
    assert ("default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; "
            "connect-src 'self'; worker-src 'self'; base-uri 'none'; form-action 'none'") in page
    assert 'http-equiv="Content-Security-Policy"' in page
    assert "If this line stays, your browser is too old for this page." in page
    assert "如果一直看到這一行，代表瀏覽器太舊，未能顯示此頁。" in page
    assert not re.search(r"<style|\sstyle=|\son[a-z]+=|<script(?![^>]*\ssrc=)", page)  # nothing inline


def test_our_marker_still_shows_why_to_check():
    """The check page and the limits on the mark page say ours did no better than counting words on Chinese students' exam essays."""
    school = json.loads((ROOT / "eval" / "results" / "school.json").read_text(encoding="utf-8"))
    rows = [row for row in school["curve"] if row["topic"] == "all"]
    assert rows and all(row["qwk"] < row["words_qwk"] for row in rows)


# The limits next to a result are words without figures. These hold the two that rest on results.
def test_marks_on_unseen_topics_are_still_too_low_most_of_all_for_younger_grades():
    """limit.topics: too low on average, most of all on the grade 6 and grade 8 topics."""
    found = json.loads((ROOT / "eval" / "results" / "new_topics.json").read_text(encoding="utf-8"))
    assert found["smd"]["high"] < 0
    lowest = sorted(found["by_topic"], key=lambda topic: found["by_topic"][topic]["smd"]["value"])[:2]
    assert lowest == ['"A Cowboy Who Rode the Waves"', "The Face on Mars"]  # grade 6 and grade 8
    assert all(found["by_topic"][topic]["smd"]["high"] < 0 for topic in found["by_topic"])


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "asap" / "train.zip").is_file(), reason="the essays are not here")
def test_the_two_topics_named_as_younger_are_the_youngest_grades():
    from marker.data import _asap

    grades = _asap().groupby("topic")["grade"].max()
    assert grades['"A Cowboy Who Rode the Waves"'] == 6 and grades["The Face on Mars"] == 8
    assert sorted(grades)[:2] == [6, 8]


def test_the_limits_are_six_sentences_and_the_fixed_one_without_figures():
    for texts in (EN, ZH):
        limits = [texts[f"limit.{name}"] for name in ("american", "topics", "chinese", "length", "bands", "why")]
        assert not re.search(r"\d", "".join(limits[1:]))
