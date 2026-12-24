"""The eight example essays of the mark page: dev essays, drawn by a fixed rule."""
import hashlib
import json
from pathlib import Path

import pytest

from eval.make_examples import MODEL_MARKS, TEXTS, build, choose
from marker.config import MARKS, VAR
from marker.data import read_splits
from marker.textrules import count_words

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = json.loads((ROOT / "web" / "examples.json").read_text(encoding="utf-8"))
SETTINGS = json.loads((ROOT / "web" / "settings.json").read_text(encoding="utf-8"))


def test_the_rule_two_handed_over_one_wrong_then_the_first_others():
    rows = [{"id": f"e{i:02}", "words": 200, "hand_over": i % 5 == 0, "mark": 3, "human": 4 if i % 7 == 0 else 3}
            for i in range(40)]
    rows += [{"id": "short", "words": 149, "hand_over": True, "mark": 1, "human": 2},
             {"id": "long", "words": 501, "hand_over": True, "mark": 1, "human": 2}]
    chosen = choose(rows)
    assert chosen == choose(list(reversed(rows)))  # the same whatever order the rows come in
    assert len(chosen) == len({row["id"] for row in chosen}) == 8
    assert not {"short", "long"} & {row["id"] for row in chosen}
    assert sum(row["hand_over"] for row in chosen) >= 2
    assert any(not row["hand_over"] and row["mark"] != row["human"] for row in chosen)


def test_eight_dev_essays_of_150_to_500_words():
    listed = read_splits("asap")
    assert len(EXAMPLES) == len({example["id"] for example in EXAMPLES}) == 8
    for example in EXAMPLES:
        assert sorted(example) == ["credit", "id", "mark", "text"]
        assert listed[example["id"]][1] == "dev"
        assert 150 <= count_words(example["text"]) <= 500
        assert example["mark"] in MARKS
        assert "CC BY 4.0" in example["credit"]


@pytest.mark.skipif(not (MODEL_MARKS.is_file() and TEXTS.is_file()), reason="the dev marks or the essays are not here")
def test_the_same_choice_when_run_again():
    assert build() == EXAMPLES


MODEL = VAR / "export" / "marker.int8.onnx"


@pytest.mark.skipif(not (MODEL.is_file() and hashlib.sha256(MODEL.read_bytes()).hexdigest() == SETTINGS["model"]["sha256"]),
                    reason="the site's model is not here")
def test_the_sites_file_hands_two_over_and_gets_one_wrong():
    """The draw uses the dev marks of the run; the page marks each example again with the exported file."""
    pytest.importorskip("onnxruntime")
    from tests.make_page_cases import judge

    found = [(example["mark"], case) for example, case in zip(EXAMPLES, judge([e["text"] for e in EXAMPLES]))]
    assert all(case["refusal"] is None for _, case in found)
    assert sum(case["handOver"] for _, case in found) >= 2
    assert any(not case["handOver"] and case["mark"] != human for human, case in found)
