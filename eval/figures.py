"""What the measures share: a figure with its interval, the rules applied to each essay, and the page's decisions."""
import numpy as np
import pandas as pd

from marker.decode import Settings, decide
from marker.stats import boot, paired_boot, qwk
from marker.textrules import odd_order, refusal

NO_FIGURE = {"value": None, "low": None, "high": None}


def figure(fn, *columns) -> dict:
    """A figure and its 95% interval: {"value", "low", "high"}."""
    value = fn(*columns) if len(columns[0]) else None
    if value is None:
        return dict(NO_FIGURE)
    low, high = boot(fn, *columns)
    return {"value": float(value), "low": low, "high": high}


def difference(human, one, two) -> dict:
    """qwk of the first marker minus qwk of the second, on the same essays."""
    value, low, high = paired_boot(qwk, human, one, two)
    return {"value": value, "low": low, "high": high}


def mean(values) -> float:
    return float(np.mean(values))


def settings_for(site: dict, own: dict) -> Settings:
    """`own` overrides what differs for a new-topic model; the bands are the site's."""
    used = {**site, **own}
    return Settings(tuple(used["cuts"]), used["level"], used["handover_line"],
                    tuple(map(tuple, used["stretch"])), tuple(used["bands"]))


def decisions(p: np.ndarray, settings, teacher: np.ndarray) -> pd.DataFrame:
    """What the page would show for each essay. `teacher` marks those that go to the teacher whatever the model says:
    cut, or with odd word order. Their confidence counts as 0, so that they rank as the least sure.
    """
    made = [decide(row, settings, bool(flag)) for row, flag in zip(p, teacher)]
    return pd.DataFrame({"mark": [d.mark for d in made], "low": [d.low for d in made], "high": [d.high for d in made],
                         "confidence": [0.0 if flag else d.confidence for d, flag in zip(made, teacher)],
                         "hand_over": [d.hand_over for d in made]})


def text_flags(table: pd.DataFrame, cut, rules: dict) -> pd.DataFrame:
    """Per essay: would the page refuse it, was it cut, is its word order odd (which plays no part when refused)."""
    refused = np.array([refusal(text, rules) is not None for text in table["text"]], dtype=bool)
    odd = np.array([not no and odd_order(text, rules) for no, text in zip(refused, table["text"])], dtype=bool)
    cut = np.asarray(cut) == 1
    return pd.DataFrame({"refused": refused, "cut": cut, "odd": odd, "teacher": cut | odd})


def counts(job, name: str, flags: pd.DataFrame) -> dict:
    return {**job.opened[name]["counts"], "would_be_refused": int(flags.refused.sum()), "cut": int(flags.cut.sum()),
            "odd_order": int(flags.odd.sum())}


def aligned(job, file: str, table: pd.DataFrame) -> pd.DataFrame:
    """The saved rows in the order of the essays."""
    return job.read(file).set_index("id").loc[table["id"]].reset_index()
