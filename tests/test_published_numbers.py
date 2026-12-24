"""The figures that the README and the results page show come from the results files, and the words next to them say
no more than the figures do."""
import copy
import json
import re
from pathlib import Path

import pytest

from eval import report
from marker.textrules import count_words

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def rows_of(block):
    return {line.split("|")[1].strip(): line for line in block.splitlines() if re.match(r"\| \d", line)}


def test_the_block_shows_the_nine_targets_met_and_missed():
    block = report.readme_block()
    rows = rows_of(block)
    assert list(rows) == ["1", "2", "3", "4", "5", "6a", "6b", "7a", "7b"]
    assert [key for key, line in rows.items() if "**missed**" in line] == ["5"]
    assert "met 8 of the 9 targets" in block and "23 December 2026" in block
    assert "0.81 (0.81 to 0.82)" in rows["1"] and "0.11 (0.09 to 0.14)" in rows["5"]
    assert "92% (91% to 92%)" in rows["6a"] and "-0.0002 (-0.002 to 0.001)" in rows["7a"]
    assert "counting words alone: 0.73" in rows["3"]
    assert "The test was run once, on 23 December 2026." in block
    assert "plain means of the five topics they would be 0.76 and 0.69, both below their bars." in block
    assert "| about 70% of the 7,421 | 0.841 | 0.813 |" in block
    assert "Qwen3-VL 8B with the marking guide, six marked examples and tuned mark borders" in block


def test_every_word_and_figure_of_the_block_is_the_one_the_fixture_holds():
    """After a change that is meant, record the file again with this command and read its diff line by line:

        .venv/Scripts/python -m eval.report > tests/fixtures/readme_block.md
    """
    wanted = (ROOT / "tests" / "fixtures" / "readme_block.md").read_text(encoding="utf-8")
    assert report.readme_block() + "\n" == wanted


def test_the_block_follows_the_files():
    found = report.load()
    found["targets"][0].update(value=0.7, low=0.69, high=0.71, met=False)
    block = report._block(found)
    assert "met 7 of the 9 targets" in block and "0.70 (0.69 to 0.71)" in rows_of(block)["1"]


@pytest.mark.parametrize("bars, words", [
    ((0.70, 0.70), "both below their bars"), ((0.70, 0.60), "one of them below its bar"),
    ((0.60, 0.60), "neither below its bar"),
])
def test_what_the_block_says_of_the_plain_means_follows_the_bars(bars, words):
    found = report.load()
    found["targets"][0]["bar"], found["targets"][2]["bar"] = bars[0] + 0.07, bars[1]  # the means are 0.76 and 0.69
    assert f"0.76 and 0.69, {words}." in report._block(found)


@pytest.mark.parametrize("value, bar, met, at_most, shown", [
    (0.1046, 0.10, False, True, "0.105"),   # 0.10 would look like a pass
    (0.6961, 0.70, False, False, "0.696"),  # so would 0.70
    (0.10, 0.10, True, True, "0.10"),
    (0.8133, 0.78, True, False, "0.81"),
    (-0.000249, 0.01, True, True, "-0.0002"),  # "0.00" would hide which way
    (0.0, None, None, False, "0.00"),
])
def test_a_figure_never_looks_as_if_it_meets_a_bar_that_it_misses(value, bar, met, at_most, shown):
    assert report.show(value, 2, bar, met, at_most) == shown


def test_the_readme_holds_the_block():
    readme = ROOT / "README.md"
    if not readme.is_file():
        pytest.skip("the README is not written yet")
    found = re.search(r"<!-- results:start -->\n(.*?)\n<!-- results:end -->", readme.read_text(encoding="utf-8"), re.S)
    assert found and found[1] == report.readme_block()


# The texts of the results page. A result is never typed into one: the page puts it in from the results files.
STRINGS = json.loads((ROOT / "web" / "strings.json").read_text(encoding="utf-8"))
PAGE = ("tr.", "tg.", "topic.", "new.", "known.", "cmp.", "sure.", "grp.", "sk.", "cn.", "bad.", "lim.", "cr.")
# The only digits those texts may hold: names, licences, school grades, and numbers fixed before the test.
FIXED = [
    r"ASAP 2\.0", r"PERSUADE 2\.0", r"CC BY(-NC)? 4\.0", r"8B", r"8-billion", r"80 億",
    r"8 位元", r"8-bit", r"400[- ]?(word|字)", r"(grade |（)(6|8|10)( 年級|\))", r"under 200", r"少於 200", r"200 random", r"200 次",
    r"0–20", r"0 to 20", r"0 至 20", r"\b0 means", r"\b1 means", r"\(1 is", r"0 is no", r"（1 代表", r"0 代表",
    r"above 0\b", r"大於 0", r"高於 0", r"[Tt]argets? 1, 2, 5 and 7a", r"目標 1、2、5 和 7a", r"1 代表每次", r"多於 1 分", r"滿分 20 分",
    r"Qwen3-VL",
]
# Shares that are settings of one text. In any other sentence the same figure would pass for a result.
FIXED_IN = {
    "tr.qwk": [r"95%"], "cn.chart_note": [r"\b5%", r"95%"], "cn.ranges": [r"90%", r"九成"], "tg.measure_6b": [r"30%"],
    "cn.rank": [r"exam topic [12]\b", r"考試題目 [12]"],
    "lim.us": [r"150 words", r"150 字"], "bad.note": [r"150 words", r"150 字"],
}
# A share in Chinese numerals, such as 九成五, would get past a search for digits.
TYPED = re.compile(r"\d|[一二三四五六七八九]成")


def typed_results(texts: dict) -> dict:
    """The texts of the results page that hold a figure which the page didn't put in."""
    left = {}
    for key, text in texts.items():
        if key.startswith(PAGE):
            for allowed in FIXED_IN.get(key, []) + FIXED:
                text = re.sub(allowed, "", text)
            if TYPED.search(re.sub(r"\{\w+\}", "", text)):
                left[key] = text
    return left


def test_the_texts_of_the_results_page_hold_no_result():
    assert {lang: typed_results(texts) for lang, texts in STRINGS.items()} == {"en": {}, "zh": {}}


@pytest.mark.parametrize("key, text", [
    ("tg.mean_1", "It gave the human mark on 90% of essays."), ("tg.mean_1", "It was within one mark on 95%."),
    ("sure.intro", "About 30% were handed over."), ("grp.intro", "Only 5% were wrong."),
    ("tg.mean_1", "有九成五作文得到相同分數。"),
])
def test_a_typed_result_is_noticed(key, text):
    assert list(typed_results({key: text})) == [key]


def test_the_texts_say_no_more_than_the_figures_do():
    """Sentences on the page that say which way a figure points. If a figure changed, the sentence would have to."""
    targets = {row["id"]: row for row in read("targets")}
    new, overall = read("new_topics"), read("overall")
    assert targets["2"]["met"] and targets["4"]["met"]                  # tg.mean_2, tg.mean_4
    judged = [row for row in read("fairness")["overall"]["site_model"] if not row.get("too_small")]
    over = [row["smd"] for row in judged if abs(row["smd"]) > targets["5"]["bar"]]
    assert over and min(over) > 0                                       # tg.mean_5: "too high"
    assert overall["smd"]["value"] > max(over) / 2                      # tg.mean_5: "most of the gap"
    assert abs(targets["7a"]["value"]) < 0.001                          # tg.mean_7a: "hardly at all"
    assert new["smd"]["high"] < 0                                       # new.low, new.advice
    assert new["by_length"][0]["average_error"] == max(fifth["average_error"] for fifth in new["by_length"])  # new.length
    same = read("comparison")["on_the_same_essays"]                     # tg.mean_4: "So did counting words alone"
    assert same["word_count_new_topics"]["value"] > same[read("comparison")["better"]]["value"]
    assert read("joined_essays")["higher"] > 0                          # bad.length: "Length raises the mark"
    assert overall["by_length"][-1]["average_error"] > overall["by_length"][0]["average_error"]   # known.length
    curve = new["handover_curve"]
    assert min(point["qwk"] for point in curve) < curve[0]["qwk"]       # sure.qwk
    assert curve[-1]["same"] > curve[0]["same"]                         # sure.intro, sure.teacher
    assert read("comparison")["differences"]["new_topics_minus_word_count_new_topics"]["value"] > 0   # cmp.words_note


def test_no_essay_behind_the_mark_is_shorter_than_the_page_says():
    """150 words: lim.us, bad.note, mark.intro, and SHORTEST in web/mark.js."""
    assert read("overall")["by_length"][0]["shortest"] == 150
    assert "const SHORTEST = 150;" in (ROOT / "web" / "mark.js").read_text(encoding="utf-8")


def test_no_example_essay_is_short_enough_for_that_warning():
    examples = json.loads((ROOT / "web" / "examples.json").read_text(encoding="utf-8"))
    assert len(examples) == 8 and min(count_words(example["text"]) for example in examples) >= 150


def test_the_school_and_group_sentences_hold():
    school = read("school")["curve"]
    both = [row for row in school if row["topic"] == "all"]
    assert all(row["words_qwk"] > row["qwk"] for row in both)           # cn.finding: "at every size"
    most = max(row["n"] for row in both)
    gaps = sorted(row["qwk"] - row["words_qwk"] for row in school if row["topic"] != "all" and row["n"] == most)
    assert len(gaps) == 2 and gaps[0] < -0.03 and 0 < gaps[1] < 0.03    # "clearly worse", "a little better"
    fairness = read("fairness")
    handed = {(row["group"], row["value"]): row.get("handed_over") for row in fairness["overall"]["new_topic_marks"]}
    assert handed["disability", "Identified as having disability"] > handed["disability", "Not identified as having disability"]
    assert handed["english_learner", "Yes"] > handed["english_learner", "No"]                     # grp.new_handed
    known = {(row["group"], row["value"]): row.get("smd") for row in fairness["overall"]["site_model"]}
    assert known["english_learner", "Yes"] < 0 < known["english_learner", "No"]                   # tg.mean_5, grp.lower
    assert known["disability", "Identified as having disability"] < 0 < known["disability", "Not identified as having disability"]
    ends = {(row["group"], row["value"]): (row.get("smd_low"), row.get("smd_high")) for row in fairness["overall"]["site_model"]}
    for group, lower, other in (("english_learner", "Yes", "No"),
                                ("disability", "Identified as having disability", "Not identified as having disability"),
                                ("low_income", "Economically disadvantaged", "Not economically disadvantaged")):
        assert ends[group, lower][1] < ends[group, other][0]            # grp.lower: "stricter"
    assert all(row["smd"] < -0.10 for row in fairness["overall"]["new_topic_marks"] if not row.get("too_small"))  # grp.new_note
    beyond = [row["smd"] for rows in fairness["language"].values() for row in rows
              if not row.get("too_small") and abs(row["smd"]) > 0.10]
    assert beyond and min(beyond) > 0                                   # sk.groups: "too high"


def test_what_gets_through_is_listed_as_the_results_list_it():
    listed = [STRINGS["en"][f"bad.gets_{i}"] for i in range(len(read("bad_inputs")["known_to_get_through"]))]
    assert listed == read("bad_inputs")["known_to_get_through"]
    assert f"bad.gets_{len(listed)}" not in STRINGS["en"]


def test_the_quoted_figures_are_used_by_their_source():
    quoted = json.loads((ROOT / "web" / "quoted.json").read_text(encoding="utf-8"))["published_larger_models"]
    assert (quoted["qwk_low"], quoted["qwk_high"], quoted["source"]) == (0.784, 0.798, "arXiv 2509.10417, Table 2")
    winner = json.loads((ROOT / "web" / "quoted.json").read_text(encoding="utf-8"))["competition_winner"]
    assert (winner["qwk"], winner["year"], winner["share_of_test_essays"]) == (0.841, 2024, 0.7)
    assert winner["qwk"] > read("overall")["qwk"]["value"]              # known.winner: "did better"


def test_the_pass_marks_borrowed_from_ets_are_the_ones_in_use():
    """0.70, 0.15 and 0.10 in the targets and on the check page, and where the public documents say they come from."""
    limits = json.loads((ROOT / "web" / "quoted.json").read_text(encoding="utf-8"))["automated_scoring_limits"]
    assert (limits["qwk_at_least"], limits["smd_at_most"], limits["group_smd_at_most"]) == (0.7, 0.15, 0.1)
    targets = {row["id"]: row for row in read("targets")}
    assert (targets["3"]["bar"], targets["5"]["bar"]) == (limits["qwk_at_least"], limits["group_smd_at_most"])
    assert "0.70" in STRINGS["en"]["rules.dont"] and "0.15" in STRINGS["en"]["rules.dont"]
    for lang in ("en", "zh"):
        assert "ETS" in STRINGS[lang]["rules.intro"] and "RR-15-03" in STRINGS[lang]["rules.intro"]
    decisions = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert limits["url"] in decisions and "RR-15-03" in decisions
