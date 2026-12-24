"""Two essays of one topic pasted together: the draw, the counting, and the limit on page 1 that rests on them."""
import json
from pathlib import Path
from types import SimpleNamespace

from eval.joined_essays import draw_pairs, tally

ROOT = Path(__file__).resolve().parents[1]
STRINGS = json.loads((ROOT / "web" / "strings.json").read_text(encoding="utf-8"))


def essays(**sizes):
    return [SimpleNamespace(id=f"{topic}{i:03}", topic=topic) for topic, size in sizes.items() for i in range(size)]


def test_pairs_share_a_topic_no_essay_twice_and_topics_are_even():
    pool = essays(a=100, b=100, c=10)
    pairs = draw_pairs(pool, 30, seed=7)
    assert len(pairs) == 30
    assert all(one.topic == two.topic for one, two in pairs)
    used = [essay.id for pair in pairs for essay in pair]
    assert len(used) == len(set(used))
    per_topic = {topic: sum(one.topic == topic for one, _ in pairs) for topic in "abc"}
    assert per_topic["c"] == 5  # all that its ten essays allow
    assert abs(per_topic["a"] - per_topic["b"]) <= 1
    assert pairs == draw_pairs(list(reversed(pool)), 30, seed=7)
    assert pairs != draw_pairs(pool, 30, seed=8)


def test_the_tally_leaves_out_cut_and_refused_and_compares_with_the_better_essay():
    def pair(joined, one=3, two=4, cut=False, refused=False, hand_over=False):
        return {"one": one, "two": two, "joined": joined, "cut": cut, "refused": refused, "hand_over": hand_over}

    found = tally([pair(5), pair(5, hand_over=True), pair(4), pair(3), pair(6, cut=True), pair(None, refused=True)])
    assert found == {"pairs_drawn": 6, "left_out": {"cut": 1, "refused": 1}, "higher": 2, "same": 1, "lower": 1,
                     "higher_second_opinion_only": 1}


def test_the_limit_on_length_says_no_more_than_the_file():
    """limit.length says "usually": more than half of the compared pairs got a higher mark."""
    found = json.loads((ROOT / "eval" / "results" / "joined_essays.json").read_text(encoding="utf-8"))
    compared = found["pairs_drawn"] - sum(found["left_out"].values())
    assert found["higher"] + found["same"] + found["lower"] == compared
    assert found["higher"] > compared / 2
    assert "usually" in STRINGS["en"]["limit.length"] and "通常" in STRINGS["zh"]["limit.length"]
    live = json.loads((ROOT / "web" / "settings.json").read_text(encoding="utf-8"))
    assert (found["model"], found["seed"]) == (live["model"]["file"], 7)
