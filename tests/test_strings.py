"""The site's texts: the same in both languages, the fixed copy word for word, written Chinese."""
import json
import re
from pathlib import Path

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


def test_chinese_and_english_or_numbers_are_spaced():
    joined = re.compile(r"[一-鿿][A-Za-z0-9{]|[A-Za-z0-9}%][一-鿿]")
    assert [key for key, text in ZH.items() if joined.search(text)] == []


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
    doubts = ["names", "repeats", "twice", "unread"]
    keys = [*(f"reason.{key}" for key in reasons), *(f"problem.{key}" for key in problems),
            *(f"result.doubt_{key}" for key in doubts),
            *(f"verdict.{key}" for key in ["few", "dont", "second", "unclear"])]
    assert sorted(set(keys) - set(EN)) == []


def test_the_page_keeps_its_content_policy_and_its_line_for_old_browsers():
    page = (ROOT / "web" / "check.html").read_text(encoding="utf-8")
    assert ("default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; "
            "connect-src 'self'; worker-src 'self'; base-uri 'none'; form-action 'none'") in page
    assert 'http-equiv="Content-Security-Policy"' in page
    assert "If this line stays, your browser is too old for this page." in page
    assert "如果一直看到這一行，代表瀏覽器太舊，未能顯示此頁。" in page


def test_our_marker_still_shows_why_to_check():
    """The check page says ours did no better than counting words on Chinese students' exam essays."""
    school = json.loads((ROOT / "eval" / "results" / "school.json").read_text(encoding="utf-8"))
    rows = [row for row in school["curve"] if row["topic"] == "all"]
    assert rows and all(row["qwk"] < row["words_qwk"] for row in rows)
