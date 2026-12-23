"""Which texts get no mark. web/refuse.js is the JavaScript twin: change both together.

The model can be quite sure that nonsense deserves a 1, so these rules look at a text before the model does.
"""
import json
import re

from marker.config import MIN_WORDS, ROOT

# "letters": the smallest share of letters that are A to Z. "common": the smallest share of words that are among
# the 200 commonest in English. "symbols": the most code symbols there may be for each letter; code with long comments
# reads like English, so its symbols give it away. "odd_pairs": the largest share of words that may form an odd pair with
# the next one, which shuffled words do often. "distinct": the smallest share of 5-word sequences that are different.
RULES = {"letters": 0.9, "min_words": MIN_WORDS, "common": 0.25, "symbols": 0.017, "odd_pairs": 0.03,
         "distinct": 0.55}
ODD_LEAST = 2  # one odd pair can happen in any sentence
# Common in code, rare in essays. A row of three or more _ or = counts once: worksheets have lines to write on.
SYMBOLS = re.compile(r"_{3,}|={3,}|[{}\[\]<>=_;]")
COMMON = frozenset(json.loads((ROOT / "web" / "common_words.json").read_text(encoding="utf-8")))
# word -> the common words that hardly ever follow it (eval/make_odd_pairs.py).
ODD = {first: frozenset(seconds) for first, seconds in
       json.loads((ROOT / "web" / "odd_pairs.json").read_text(encoding="utf-8")).items()}
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")


def count_words(text: str) -> int:
    return len(WORD.findall(text))


def refusal(text: str, rules: dict) -> str | None:
    """Why a text gets no mark ("not_english", "short" or "repeated"), or None if it gets one."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < rules["letters"]:
        return "not_english"
    words = [word.lower().replace("’", "'") for word in WORD.findall(text)]
    if len(words) < rules["min_words"]:
        return "short"
    if sum(word in COMMON for word in words) / len(words) < rules["common"]:
        return "not_english"
    if len(SYMBOLS.findall(text)) / len(letters) > rules["symbols"]:
        return "not_english"
    odd = sum(second in ODD.get(first, ()) for first, second in zip(words, words[1:]))
    if odd >= ODD_LEAST and odd / len(words) > rules["odd_pairs"]:
        return "not_english"
    runs = [" ".join(words[i:i + 5]) for i in range(len(words) - 4)]
    if len(set(runs)) / len(runs) < rules["distinct"]:
        return "repeated"
    return None
