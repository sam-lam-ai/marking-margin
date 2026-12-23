from pathlib import Path

from eval.bad_inputs import judge

FIXTURES = Path(__file__).resolve().parent / "fixtures"

RULES = {"letters": 0.9, "min_words": 50, "common": 0.25, "symbols": 0.017, "distinct": 0.55}
ESSAY = (FIXTURES / "essay_400.txt").read_text(encoding="utf-8").strip()


def test_each_text_is_counted_once_under_its_kind():
    cases = [{"kind": "short", "text": "Too short."},
             {"kind": "shuffled", "text": ESSAY + " unsure"},
             {"kind": "shuffled", "text": ESSAY}]
    seen = []

    def hand_over(texts):
        seen.extend(texts)
        return [text.endswith("unsure") for text in texts]

    assert judge(cases, RULES, hand_over) == {
        "short": {"refused": 1, "handed_over": 0, "plain_mark": 0},
        "shuffled": {"refused": 0, "handed_over": 1, "plain_mark": 1},
    }
    assert seen == [ESSAY + " unsure", ESSAY]  # a refused text never reaches the model
