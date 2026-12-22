import random

from marker.nearcopies import near_copies, normalise


def words(seed: int, count: int) -> list[str]:
    """Made-up words, so that two texts share nothing unless a test copies it."""
    rng = random.Random(seed)
    return ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)) for _ in range(count)]


def test_normalise():
    assert normalise("It’s  A\r\nTest!!") == "it s a test"


def test_near_copy_after_small_edits():
    original = words(1, 300)
    edited = list(original)
    for place in range(15, 300, 30):
        edited[place] = "changed"
    texts = {"a": " ".join(original), "b": " ".join(edited), "c": " ".join(words(2, 300))}
    [(first, second, share)] = near_copies(texts)
    assert (first, second) == ("a", "b")
    assert 0.5 <= share < 1


def test_shared_quote_is_not_a_copy():
    quote = words(3, 60)
    texts = {"a": " ".join(words(1, 120) + quote + words(2, 120)),
             "b": " ".join(words(4, 120) + quote + words(5, 120))}
    assert near_copies(texts) == []


def test_share_is_of_the_shorter_essay():
    long = words(1, 300)
    assert near_copies({"long": " ".join(long), "part": " ".join(long[:100])}) == [("long", "part", 1.0)]


def test_a_quote_in_many_essays_does_not_pair_them():
    quote = words(3, 60)
    # The quote is most of each essay, but 21 essays hold it, so it is a source and not a copy.
    texts = {f"e{n:02}": " ".join(quote + words(100 + n, 10)) for n in range(21)}
    assert near_copies(texts) == []


def test_very_short_essays_have_no_copies():
    assert near_copies({"a": "too short to compare", "b": "too short to compare"}) == []


def test_against_pairs_only_across_the_two_sets():
    text, other = " ".join(words(1, 100)), " ".join(words(2, 100))
    assert near_copies({"x": text, "y": text}, {"x": text, "z": other}) == [("x", "x", 1.0), ("y", "x", 1.0)]
