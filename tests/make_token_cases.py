"""Writes what Python's tokenizer gives, for tests/js/tokens.test.mjs to hold the browser's tokenizer to.

    python -m tests.make_token_cases

The 20 odd texts are our own, so they go into tests/fixtures/ with their ids. The 200 fit essays come from the datasets,
so they go to var/, which git ignores.
"""
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

from marker.config import ROOT, SEED, SIZE, VAR
from marker.data import load_language, load_overall
from marker.model import clean_text

ODD_FILE = Path(__file__).resolve().parent / "fixtures" / "odd_texts.json"
FIT_FILE = VAR / "token_cases.json"

_SUBJECTS = ("our school", "the city library", "my family", "a new timetable", "the local park", "every student",
             "the head teacher", "public transport", "a quiet classroom", "the sports club")
_VERBS = ("should change", "could improve", "often shapes", "rarely helps", "clearly affects", "may protect")
_OBJECTS = ("the way we learn", "how people travel", "what children eat", "the time we sleep", "our free evenings",
            "the air we breathe", "the friends we make", "the money we spend")
_REASONS = ("because habits form early", "although it costs more", "when winter arrives", "if nobody objects",
            "since the last survey", "while the exams are near", "unless the council refuses")


def long_essay(words: int = 3000) -> str:
    """Varied sentences of our own, long enough that the model reads only the start."""
    rng, sentences, count = random.Random(SEED), [], 0
    while count < words:
        parts = [rng.choice(group) for group in (_SUBJECTS, _VERBS, _OBJECTS, _REASONS)]
        sentence = " ".join(parts) + "."
        sentences.append(sentence[0].upper() + sentence[1:])
        count += len(sentence.split())
    return " ".join(sentences)


ODD_TEXTS = {
    "curly quotes": "“Schools should start later,” she said. It’s the students’ ‘best’ hour that’s lost.",
    "straight quotes": "\"Schools should start later,\" she said. It's the students' 'best' hour that's lost.",
    "Chinese": "我認為學校應該在九時開始上課，因為學生需要更多睡眠。",
    "Chinese inside English": "My grandmother calls this 早睡早起, which means sleeping early and rising early.",
    "emoji": "I love reading 📚 and so does my brother 👨‍👩‍👧 😀👍🏽 🇭🇰!",
    "Windows line ends": "The first paragraph ends here.\r\n\r\nThe second paragraph starts here.\r\n",
    "old Mac line ends": "The first line.\rThe second line.\r\rThe fourth line.",
    "tabs": "Name:\tSam\tClass:\t5B\n\tThis paragraph is indented with a tab.",
    "non-breaking spaces": "It costs 10\u00a0000 dollars\u2007a year,\u202fwhich is too much.\u00a0\u00a0Really.",
    "an empty line": "One idea.\n\nAnother idea after an empty line.\n\n\n\nA third after three.",
    "3,000 words": long_essay(),
    "many spaces": "   Spaces   before,    between     and after.      ",
    "accents": "The café served a naïve crème brûlée to Zoë; cafe\u0301 is the same word typed in two pieces.",
    "dashes and dots": "Yes — well – perhaps… no-one knows; a 9-year-old certainly doesn't...",
    "invisible characters": "zero\u200bwidth, soft\u00adhyphen, a\ufeff mark and an ideographic\u3000space.",
    "addresses and numbers": "See https://example.org/a?b=1&c=2, mail a.b@example.org, pay £3,450.75 (12.5%) by 2026-12-23.",
    "capitals": "STOP SHOUTING AT ME. THIS IS NOT FAIR, AND EVERYONE KNOWS IT!!!",
    "full-width letters": "Ｆｕｌｌ－ｗｉｄｔｈ　ｔｅｘｔ　１２３！",
    "words the tokenizer uses itself": "The box said [CLS] and [SEP], then [MASK], [PAD], [UNK] and <s> </s>.",
    "other writing": "Ελληνικά, Русский, العربية, हिन्दी, 한국어 and ไทย sit beside English here.",
}


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(VAR / "models" / f"ettin-{SIZE}", local_files_only=True)

    def case(name: str, text: str) -> dict:
        # Every id, with no cut: the cut is checked where essays are marked (tests/browser/parity.mjs).
        return {"name": name, "text": text, "ids": tokenizer(clean_text(text), verbose=False)["input_ids"]}

    cases = [case(name, text) for name, text in ODD_TEXTS.items()]
    lines = ",\n".join(json.dumps(one, ensure_ascii=False) for one in cases)
    ODD_FILE.write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")

    fit = []
    for source, essays in (("asap", load_overall()), ("ellipse", load_language())):
        texts = {essay.id: essay.text for essay in essays if essay.split == "fit"}
        fit += [case(f"{source}:{i}", texts[i]) for i in random.Random(SEED).sample(sorted(texts), 100)]
    FIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIT_FILE.write_text(json.dumps(fit), encoding="utf-8")
    print(f"{len(cases)} odd texts, {len(fit)} fit essays")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
