"""The nine published targets (spec 9.6). The keys of all results files are described in eval/results/README.md.

`targets(results)` takes the contents of the other results files and gives one row for each target:
id, name, bar, value, low, high, met. Bars are compared with unrounded figures. Targets 2 and 5 also say `of` which
skill or group the value is.
"""

# Room for binary arithmetic only: 0.70 - 0.65 comes out a hair under 0.05. A real shortfall is far larger.
_SLACK = 1e-9


def _row(id: str, name: str, bar: float, figure: dict, met: bool | None = None, **extra) -> dict:
    """A figure that must reach the bar, unless `met` says otherwise. A figure that could not be worked out fails."""
    value = figure["value"]
    if met is None:
        met = value is not None and value >= bar - _SLACK
    return {"id": id, "name": name, "bar": bar, "value": value, "low": figure["low"], "high": figure["high"],
            "met": bool(met), **extra}


def _within(figure: dict, bar: float) -> bool:
    return figure["value"] is not None and abs(figure["value"]) <= bar + _SLACK


def _smd_figure(row: dict) -> dict:
    return {"value": row["smd"], "low": row["smd_low"], "high": row["smd_high"]}


def _target_2(language: dict) -> dict:
    margins = {name: skill["margin"] for name, skill in language["skills"].items()}
    known = [name for name, m in margins.items() if m["value"] is not None]
    worst = min(known, key=lambda name: margins[name]["value"]) if known else next(iter(margins))
    met = len(known) == len(margins) and margins[worst]["value"] >= -_SLACK
    return _row("2", "Six language scores: agreement with a single rater minus the raters' agreement, worst score",
                0.0, margins[worst], met, of=worst)


def _target_5(fairness: dict) -> dict:
    judged = {f"{row['group']}: {row['value']}": _smd_figure(row)
              for row in fairness["overall"]["site_model"] if not row.get("too_small")}
    known = [name for name, figure in judged.items() if figure["value"] is not None]
    worst = max(known, key=lambda name: abs(judged[name]["value"])) if known else None
    figure = judged[worst] if worst else {"value": None, "low": None, "high": None}
    met = bool(judged) and all(_within(f, 0.10) for f in judged.values())
    return _row("5", "Fair: average difference of the group furthest from the raters", 0.10, figure, met, of=worst)


def targets(results: dict) -> list[dict]:
    overall, new, comparison = results["overall"], results["new_topics"], results["comparison"]
    over_8b, eight_bit = comparison["difference_from_better"], overall["full_model"]["eight_bit_minus_full"]
    seconds = results["speed"]["median_s"]
    speed = {"value": seconds, "low": None, "high": None}
    return [
        _row("1", "Overall mark: agreement with the human marks", 0.78, overall["qwk"]),
        _target_2(results["language"]),
        _row("3", "New topics: agreement with the human marks", 0.70, new["qwk"],
             word_count=comparison["word_count_on_new_topics"]["value"]),
        _row("4", "Better than the 8B model: difference in agreement, interval above 0", 0.0, over_8b,
             over_8b["low"] is not None and over_8b["low"] > 0),
        _target_5(results["fairness"]),
        _row("6a", "Ranges that hold the human mark, new topics", 0.88, new["ranges_held"]),
        _row("6b", "Gain in identical marks without the least sure 30%, new topics", 0.05, new["same_gain"]),
        _row("7a", "Browser file minus full model: difference in agreement, within 0.01", 0.01, eight_bit,
             _within(eight_bit, 0.01)),
        _row("7b", "Seconds to mark a 400-word essay in Chrome", 5.0, speed, seconds <= 5.0 + _SLACK),
    ]
