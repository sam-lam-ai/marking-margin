import json

import pytest

from eval.make_odd_pairs import FILE, build, odd_pairs
from marker.config import RAW


def test_a_pair_is_odd_when_it_is_far_rarer_than_chance():
    # "the" and "of" are both common here and never side by side in that order or the other; "of a" is usual.
    texts = ["the dog saw one of a kind"] * 40 + ["of a sort the cat ran to the end"] * 40
    found = odd_pairs(texts)
    assert "of" in found["the"] and "a" not in found.get("of", [])
    assert "the" not in found["the"]  # the same word twice is a slip, not a sign
    assert list(found) == sorted(found) and all(found[word] == sorted(found[word]) for word in found)


@pytest.mark.skipif(not (RAW / "asap" / "train.zip").is_file() or not (RAW / "ellipse" / "train.csv").is_file(),
                    reason="the datasets are not here")
def test_the_committed_list_is_what_the_script_builds():
    assert json.loads(FILE.read_text(encoding="utf-8")) == build()
