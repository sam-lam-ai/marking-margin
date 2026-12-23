"""Builds web/odd_pairs.json: common words that hardly ever stand side by side in real essays ("the of", "they is").

`python -m eval.make_odd_pairs` rebuilds the file from the fit essays. marker/textrules.py and web/refuse.js count these
pairs to tell shuffled words from English.
"""
import json
import sys
from collections import Counter

from marker.config import ROOT
from marker.textrules import COMMON, WORD, neighbours

FILE = ROOT / "web" / "odd_pairs.json"
COMMONEST = 40  # only the commonest words are paired: rarer ones say too little by not meeting
ALSO_A_NAME = "will"  # "Will is my friend"
RARE = 0.03  # a pair is odd if it stands side by side less than this often, compared with chance


def odd_pairs(texts: list[str]) -> dict[str, list[str]]:
    """word -> the words that hardly ever follow it, both in alphabetical order."""
    one, two = Counter(), Counter()
    for text in texts:
        words = [word.lower().replace("’", "'") for word in WORD.findall(text)]
        one.update(words)
        two.update(neighbours(text))
    total = sum(one.values())
    paired = sorted(set([word for word, _ in one.most_common() if word in COMMON][:COMMONEST]) - {ALSO_A_NAME})
    odd = {first: [second for second in paired
                   # The same word twice ("the the") is a common slip, so it says nothing about word order.
                   if first != second and two[first, second] < RARE * one[first] * one[second] / total]
           for first in paired}
    return {first: seconds for first, seconds in odd.items() if seconds}


def build() -> dict[str, list[str]]:
    from marker.data import load_language, load_overall

    return odd_pairs([essay.text for essay in [*load_overall(), *load_language()] if essay.split == "fit"])


def main() -> None:
    found = build()
    lines = ",\n".join(f"{json.dumps(first)}: {json.dumps(seconds)}" for first, seconds in found.items())
    FILE.write_text("{\n" + lines + "\n}\n", encoding="utf-8", newline="\n")
    print(f"{sum(map(len, found.values()))} odd pairs, {len(found)} first words")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
