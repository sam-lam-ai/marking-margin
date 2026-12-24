"""The results block of the README, written from the results files so that no figure is typed by hand.

    python -m eval.report      prints the block that goes between <!-- results:start --> and <!-- results:end -->
"""
import json
from datetime import datetime

from marker.config import RESULTS, ROOT

FILES = ("targets", "new_topics", "overall", "comparison", "school", "fairness", "final.lock")
# The bars that are upper limits; 7a is a limit on the size of the difference, whichever way it goes.
AT_MOST = ("5", "7a", "7b")
NAMES = {
    "1": "Agreement with the human marks, topics it trained on",
    "2": "Six language scores: agreement with one rater, minus the two raters' with each other (lowest of six)",
    "3": "Agreement with the human marks, new topics",
    "4": "Agreement minus the better version of the 8B model, same essays (interval above 0)",
    "5": "Average difference from the human marks, student group furthest off",
    "6a": "Ranges that hold the human mark, new topics",
    "6b": "Gain in identical marks without the least sure 30%, new topics",
    "7a": "Agreement of the browser file minus the full model",
    "7b": "Time to mark a 400-word essay in Chrome",
}


def load() -> dict:
    found = {name: json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")) for name in FILES}
    quoted = json.loads((ROOT / "web" / "quoted.json").read_text(encoding="utf-8"))
    return {**found, "quoted": quoted}


def show(value: float, places: int, bar: float | None = None, met: bool | None = None, at_most: bool = False) -> str:
    """The figure to `places` decimals, with more of them when rounding would hide what it says: a small figure that
    would read as zero, or a missed bar that would look met. web/charts.js does the same for the page.
    """
    while places < 4 and value and not round(value, places):
        places += 1
    if bar is not None:
        def looks_met():
            rounded = round(value, places)
            return abs(rounded) <= bar if at_most else rounded >= bar

        while places < 6 and looks_met() != met:
            places += 1
    return f"{round(value, places) or 0:.{places}f}"


def _row(row: dict) -> str:
    """One of the nine targets as a line of the table."""
    key, value, bar = row["id"], row["value"], row["bar"]
    at_most = key in AT_MOST
    if key in ("6a", "6b"):
        unit = "%" if key == "6a" else " points"
        sign = "+" if key == "6b" else ""
        shown = sign + show(value * 100, 0, bar * 100, row["met"]) + unit
        low, high = show(row["low"] * 100, 0), show(row["high"] * 100, 0)
        interval = f" ({low}% to {high}%)" if key == "6a" else f" ({low} to {high})"
        wanted = f"{sign}{bar * 100:.0f}{unit} or more"
    elif key == "7b":
        shown, interval = show(value, 1, bar, row["met"], True) + " s", ""
        wanted = f"{bar:.1f} s or less"
    else:
        places = 2
        sign = "+" if key in ("2", "4") and value > 0 else ""
        shown = sign + show(value, places, bar, row["met"], at_most)
        interval = f" ({show(row['low'], places)} to {show(row['high'], places)})"
        wanted = {"2": "0 or more", "4": "above 0", "5": "0.10 or less, either way",
                  "7a": "within 0.01"}.get(key, f"{bar:.2f} or more")
    extra = f"; counting words alone: {row['word_count']:.2f}" if "word_count" in row else ""
    extra += f"; {row['of'].split(': ')[-1].lower()}" if "of" in row else ""
    verdict = "met" if row["met"] else "**missed**"
    return f"| {key} | {NAMES[key]} | {wanted} | {shown}{interval}{extra} | {verdict} |"


def _plain_mean(by_topic: dict) -> float:
    return sum(topic["qwk"]["value"] for topic in by_topic.values()) / len(by_topic)


def _against_their_bars(means: list[float], bars: list[float]) -> str:
    below = sum(mean < bar for mean, bar in zip(means, bars))
    return ("neither below its bar", "one of them below its bar", "both below their bars")[below]


def _block(found: dict) -> str:
    rows, overall, new = found["targets"], found["overall"], found["new_topics"]
    same_600 = found["comparison"]["on_the_same_essays"]
    better = found["comparison"]["better"]
    published = found["quoted"]["published_larger_models"]
    school = [row for row in found["school"]["curve"] if row["topic"] == "all"]
    most = max(school, key=lambda row: row["n"])
    day = datetime.fromisoformat(found["final.lock"]["date"])
    met = sum(row["met"] for row in rows)
    winner = found["quoted"]["competition_winner"]
    means = [_plain_mean(overall["by_topic"]), _plain_mean(new["by_topic"])]
    bars = [row["bar"] for row in rows if row["id"] in ("1", "3")]
    lines = [
        f"The test was run once, on {day.day} {day:%B %Y}. The marker met {met} of the {len(rows)} targets "
        "that were set before training began. Agreement is quadratic weighted kappa: 1 is perfect, 0 is chance. "
        "Brackets are 95% intervals.",
        "",
        "| # | Target | Bar | Result | |",
        "|---|---|---|---|---|",
        *map(_row, rows),
        "",
        f"Targets 1 and 3 count all essays together. As plain means of the five topics they would be {means[0]:.2f} and "
        f"{means[1]:.2f}, {_against_their_bars(means, bars)}. This was written down before the run.",
        "",
        "| Compared with | Essays | Theirs | This marker |",
        "|---|---|---|---|",
        f"| Counting words alone, new topics | {new['n']:,} | {found['comparison']['word_count_on_new_topics']['value']:.2f} "
        f"| {new['qwk']['value']:.2f} |",
        f"| Qwen3-VL 8B with the marking guide, six marked examples and tuned mark borders, new topics | {found['comparison']['essays']:,} "
        f"| {same_600[better]['value']:.2f} | {same_600['new_topics']['value']:.2f} |",
        f"| Published models of {published['parameters_millions_at_least']} million parameters or more, topics trained "
        f"on ({published['source']}) | {published['test_essays']:,}; here {overall['n']:,} "
        f"| {published['qwk_low']:.3f} to {published['qwk_high']:.3f} | {overall['qwk']['value']:.3f} |",
        f"| Winners of the {winner['year']} Kaggle competition, topics trained on (private leaderboard) "
        f"| about {winner['share_of_test_essays']:.0%} of the {published['test_essays']:,} "
        f"| {winner['qwk']:.3f} | {overall['qwk']['value']:.3f} |",
        "",
        "The paper does not say how its overall figure is worked out, so its line is not a like-for-like comparison.",
        "",
        f"On exam essays by high-school students in Beijing, with {most['n']} essays marked by teachers first, this "
        f"marker reached {most['qwk']:.2f} and counting words alone {most['words_qwk']:.2f}.",
    ]
    return "\n".join(lines)


def readme_block() -> str:
    """The text between <!-- results:start --> and <!-- results:end --> in the README."""
    return _block(load())


if __name__ == "__main__":
    print(readme_block())
