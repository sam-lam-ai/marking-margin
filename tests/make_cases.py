"""Writes the shared cases that hold web/stats.js, web/decode.js and web/refuse.js to the Python code.

    python -m tests.make_cases

tests/fixtures/ then holds the inputs with the answers Python gives. Run it after changing marker/stats.py,
marker/decode.py, marker/textrules.py or the texts it reads; a test fails while the files are out of date.
"""
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from marker.config import SEED
from marker.decode import Settings, average_mark, band, decide, language_scores
from marker.stats import boot, qwk, same, smd, within
from marker.textrules import COMMON, RULES, count_words, odd_order, refusal

FIXTURES = Path(__file__).resolve().parent / "fixtures"
STATS_FILE = FIXTURES / "stats_cases.json"
DECODE_FILE = FIXTURES / "decode_cases.json"
REFUSAL_FILE = FIXTURES / "refusal_cases.json"

CUTS = (1.5, 2.5, 3.5, 4.5, 5.5)
BANDS = (2.25, 3.25, 3.75)
PLAIN_STRETCH = ((0.0, 1.0),) * 6


def _rounded(value):
    # Twelve decimals are far finer than the 1e-9 the tests ask for, and don't depend on the computer's last digit.
    return None if value is None else round(value, 12)


def _noisy(rng: random.Random, marks: list, step, low, high) -> list:
    return [min(high, max(low, mark + step * rng.choice((-2, -1, 0, 0, 0, 1, 2)))) for mark in marks]


def stats_cases() -> dict:
    rng = random.Random(SEED)

    def case(name, a, b, step=1, sd=None):
        expected = {"qwk": qwk(a, b), "smd": smd(a, b, sd), "same": same(a, b), "within": within(a, b, step)}
        return {"name": name, "a": a, "b": b, "step": step, "sd": sd,
                "expected": {key: _rounded(value) for key, value in expected.items()}}

    cases = [
        case("one apart throughout", [1, 2, 3, 4], [2, 3, 4, 5]),
        case("reversed", [1, 2, 3], [3, 2, 1]),
        case("identical", [1, 4, 6, 2], [1, 4, 6, 2]),
        case("no spread, same value", [3, 3, 3], [3, 3, 3]),
        case("no spread, different values", [3, 3, 3], [4, 4, 4]),
        case("no spread in the human marks", [3, 3, 3], [2, 3, 4]),
        case("no spread in the AI marks", [2, 3, 4], [3, 3, 3]),
        case("no spread, decimals", [0.1, 0.1, 0.1], [0.1, 0.1, 0.1], 0.1),
        case("one essay, same mark", [4], [4]),
        case("one essay, different marks", [4], [2]),
        case("decimals just a step apart", [0.4, 0.7, 1.0], [0.3, 0.8, 1.0], 0.1),
        case("given standard deviation", [1, 2, 3], [2, 3, 4], sd=2.0),
        case("given standard deviation of 0", [1, 2, 3], [2, 3, 4], sd=0.0),
    ]
    for n in (2, 3, 5, 7, 12, 30, 50, 100):
        for name, values, step, within_step in (
            ("marks 1 to 6", range(1, 7), 1, 1),
            ("half steps", [x / 2 for x in range(2, 11)], 0.5, 0.5),
            ("marks 0 to 20", range(21), 1, 1),
            ("marks 0 to 100", range(101), 3, 5),
            ("decimals", [x / 10 for x in range(10, 51)], 0.1, 0.1),
        ):
            a = [rng.choice(list(values)) for _ in range(n)]
            b = _noisy(rng, a, step, min(values), max(values))
            cases.append(case(f"{name}, {n} essays", a, b, within_step, sd=1.3 if n == 7 else None))

    samples = []
    for n, step, values in ((40, 1, range(1, 7)), (80, 1, range(1, 7)), (200, 1, range(1, 7)),
                            (150, 0.5, [x / 2 for x in range(2, 11)]), (120, 2, range(21))):
        a = [rng.choice(list(values)) for _ in range(n)]
        b = _noisy(rng, a, step, min(values), max(values))
        samples.append({"name": f"{n} essays, marks {min(values):g} to {max(values):g}", "a": a, "b": b,
                        "expected": [_rounded(end) for end in boot(qwk, a, b)]})
    return {"cases": cases, "boot": samples}


def decode_cases() -> dict:
    rng = random.Random(SEED)

    def case(name, p, level=0.75, line=0.5, cut=False, raw=(3.0,) * 6, cuts=CUTS, stretch=PLAIN_STRETCH, bands=BANDS):
        settings = Settings(cuts, level, line, stretch, bands)
        decision = decide(p, settings, cut)
        scores = language_scores(raw, stretch)
        return {"name": name, "p": list(p), "settings": asdict(settings), "cut": cut, "raw": list(raw),
                "expected": {"average": _rounded(average_mark(p)), "mark": decision.mark, "low": decision.low,
                             "high": decision.high, "confidence": _rounded(decision.confidence),
                             "handOver": decision.hand_over, "languages": list(scores),
                             "bands": [band(score, bands) for score in scores]}}

    usual = (0.02, 0.10, 0.50, 0.30, 0.07, 0.01)
    # Halves, quarters and eighths are exact in binary, so these sit exactly on their borders.
    cases = [case(f"level {level}", usual, level=level) for level in (0.0, 0.5, 0.75, 0.88, 0.97, 1.0)]
    cases += [
        case("equal neighbours", (0, 0.25, 0.5, 0.25, 0, 0), level=0.7),
        case("all neighbours equal", (0.125, 0.125, 0.5, 0.125, 0.125, 0), level=0.8),
        case("total exactly at the level", (0, 0.25, 0.5, 0.25, 0, 0), level=0.75),
        case("average exactly on a cut-off", (0, 0, 0.5, 0.5, 0, 0)),
        case("average on the lowest cut-off", (0.5, 0.5, 0, 0, 0, 0)),
        case("average on the highest cut-off", (0, 0, 0, 0, 0.5, 0.5)),
        case("confidence exactly on the line", (0.25, 0.5, 0.25, 0, 0, 0), line=0.5),
        case("confidence just under the line", (0.25, 0.5, 0.25, 0, 0, 0), line=0.5000001),
        case("surely 1", (1, 0, 0, 0, 0, 0), level=0.9),
        case("surely 6", (0, 0, 0, 0, 0, 1), level=0.9),
        case("shown 1, grows upwards", (0.6, 0.3, 0.1, 0, 0, 0), level=0.99),
        case("shown 6, grows downwards", (0, 0, 0, 0.1, 0.3, 0.6), level=0.99),
        case("shown mark is not the likeliest", (0.45, 0, 0, 0, 0.1, 0.45), line=0.3),
        case("cut essay", (0, 0, 1, 0, 0, 0), cut=True),
        case("cut and unsure", usual, line=0.9, cut=True),
        case("half-step ties", usual, raw=(2.25, 2.75, 3.25, 3.75, 4.25, 4.75)),
        case("outside 1 to 5", usual, raw=(-1.0, 0.2, 1.0, 5.0, 5.3, 9.0)),
        case("either side of the band borders", usual, raw=(2.0, 2.5, 3.0, 3.5, 4.0, 5.0)),
        case("scores exactly on band borders", usual, raw=(1.5, 2.0, 2.5, 3.0, 4.0, 4.5), bands=(2.0, 3.0, 4.0)),
        case("stretched", usual, raw=(2.1, 2.6, 3.0, 3.4, 3.9, 4.4), stretch=((-0.75, 1.25),) * 6),
        case("a different stretch for each score", usual, raw=(3.0,) * 6,
             stretch=tuple((n / 4, 1 - n / 20) for n in range(6))),
        case("tuned cut-offs", usual, cuts=(1.8, 2.7, 3.33, 4.1, 5.0)),
    ]
    for n in range(40):
        sharpness = rng.choice((1, 2, 5))
        weights = [rng.random() ** sharpness for _ in range(6)]
        p = [float(x) for x in np.array(weights, dtype=np.float32) / np.float32(sum(weights))]
        cases.append(case(f"random {n}", p, level=rng.random(), line=rng.random(), cut=n % 7 == 0,
                          raw=tuple(rng.uniform(0, 6) for _ in range(6)),
                          cuts=tuple(mark + rng.uniform(0.2, 0.8) for mark in range(1, 6)),
                          stretch=tuple((rng.uniform(-1, 1), rng.uniform(0.7, 1.4)) for _ in range(6))))
    return {"cases": cases}


def odd_sample() -> str:
    """The 400-word sample as a visitor might paste it: curly quotes, emoji, Windows line ends, non-breaking spaces."""
    text = (FIXTURES / "essay_400.txt").read_text(encoding="utf-8")
    text = text.replace("The first reason is sleep itself.", "The “first” reason is sleep itself. 😴")
    text = text.replace("the body clock", "a teenager’s body clock").replace("\n", "\r\n")
    return text.replace(" the ", " the\u00a0")


def edge_cases() -> list[tuple[str, str, str | None]]:
    """Texts that sit on a limit of a rule, each with the answer it must get: name, text, answer."""
    common = sorted(COMMON)
    rare = [f"zq{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(100)]  # words that are not among the common ones

    def mixed(known):
        return " ".join(common[:known] + rare[:100 - known])

    def cycle(words):  # 55 different words over and over give exactly 55 different runs of five
        return " ".join((common[:55] * 2)[:words])

    def padded(letters):  # the 200 common words, then one long word that brings the letters up to the number asked for
        text = " ".join(common)
        return text + " " + "a" * (letters - sum(c.isalpha() for c in text))

    every_symbol = "{}[]<>=_;" * 2  # beside 950 letters from A to Z and 50 others, so that all letters are counted
    others = padded(950) + " " + "我" * 50 + " "

    nine_tenths = " ".join((common * 2)[:300])
    nine_tenths += "a" * (-sum(c.isalpha() for c in nine_tenths) % 9)
    nine_tenths += " " + "我" * (sum(c.isalpha() for c in nine_tenths) // 9)
    straight = ("I don't think it's right that we can't say what he's done or why she'd go when they're not in and "
                "you've been out so I'd ask who's here if there's time and we'll see that it's what they've said when "
                "he won't come")

    return [
        ("common words exactly on the limit", mixed(25), None),
        ("common words one under the limit", mixed(24), "not_english"),
        ("symbols exactly on the limit", others + every_symbol[:17], None),
        ("symbols one over the limit", others + every_symbol, "not_english"),
        ("two symbols in a row count twice", padded(1000) + " == __" * 4 + " ==", "not_english"),
        ("a longer row counts once", padded(1000) + " ___ _____ === =====" * 4 + " ___", None),
        ("letters exactly on the limit", nine_tenths, None),
        ("runs exactly on the limit", cycle(104), None),
        ("runs just under the limit", cycle(105), "repeated"),
        ("two copies with different apostrophes", straight + "\n\n" + straight.replace("'", "’"), "repeated"),
        ("letters beyond the basic plane", " ".join(common[:120]) + " " + "𠮷" * 150, "not_english"),
    ]


def order_cases() -> list[tuple[str, str, bool]]:
    """Texts on either side of the word-order rule: name, text, whether the words are out of order. Only the last is refused."""
    rare = [f"zq{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(100)]

    def odd(pairs, words, pair="the of"):  # "the zqaa the zqab ..." has no odd pair; each `pair` put in adds one
        groups = [pair] * pairs + [f"the {rare[n]}" for n in range((words - 2 * pairs) // 2)]
        spaced = [part for n, group in enumerate(groups) for part in (group, rare[99 - n])]
        return " ".join(" ".join(spaced).split()[:words])

    return [
        ("one odd pair", odd(1, 60), False),
        ("two odd pairs in few words", odd(2, 60), True),
        ("another odd pair", odd(2, 60, "they is"), True),
        ("odd pairs just over the limit", odd(2, 66), True),
        ("odd pairs just under the limit", odd(2, 67), False),
        ("odd pairs exactly on the limit", odd(3, 100), False),
        ("the same word twice is a slip", odd(3, 60, "the the"), False),
        ("a number separates two words", odd(3, 60, "the 16 to 24"), False),
        ("a stop separates two words", odd(3, 60, "A.I. is"), False),
        ("a comma separates two words", odd(3, 60, "the, of"), False),
        ("labels pair with nothing", odd(3, 60, "Plan A is World War I and cup A or"), False),
        ("a line end does not separate", odd(2, 60, "the\r\nof"), True),
        ("a non-breaking space does not separate", odd(2, 60, "the\u00a0of"), True),
        ("no words at all", "123 456 !!!", False),
    ]


def refusal_cases() -> dict:
    def case(name, text):
        return {"name": name, "text": text, "words": count_words(text), "expected": refusal(text, RULES),
                "odd": odd_order(text, RULES)}

    def read(name):
        return json.loads((FIXTURES / name).read_text(encoding="utf-8"))

    cases = [case(f"{item['kind']} {n}", item["text"]) for n, item in enumerate(read("bad_inputs.json"))]
    cases += [case(f"ordinary {n}", text) for n, text in enumerate(read("ordinary_texts.json"))]
    cases.append(case("sample with odd characters", odd_sample()))
    cases += [case(name, text) for name, text, _ in edge_cases() + order_cases()]
    return {"rules": RULES, "cases": cases}


def render(data: dict) -> bytes:
    """One case to a line, so that a change shows up as a readable difference."""
    groups = [f'"{name}": [\n' + ",\n".join(json.dumps(item, allow_nan=False) for item in items) + "\n]"
              if isinstance(items, list) else f'"{name}": {json.dumps(items, allow_nan=False)}'
              for name, items in data.items()]
    return ("{\n" + ",\n".join(groups) + "\n}\n").encode("utf-8")


if __name__ == "__main__":
    for path, data in ((STATS_FILE, stats_cases()), (DECODE_FILE, decode_cases()), (REFUSAL_FILE, refusal_cases())):
        path.write_bytes(render(data))
        print(path.name, {name: len(items) for name, items in data.items() if isinstance(items, list)})
