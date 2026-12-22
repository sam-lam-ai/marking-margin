"""The word-count marker: a yardstick that sees nothing but an essay's length.

It shows how much of any agreement with human marks is really length. `python -m marker.wordcount` prints its dev scores.
"""
import json

import numpy as np

from marker.calibrate import cross_fit, tune_cuts
from marker.config import TEST_TOPICS
from marker.data import Essay, load_overall
from marker.runs import halves
from marker.stats import qwk
from marker.textrules import count_words


class WordCountMarker:
    """average mark = a + b * log(words). The cut-offs that turn it into a mark come from tune_cuts."""

    def fit(self, words, marks) -> "WordCountMarker":
        self.b, self.a = (float(v) for v in np.polyfit(np.log(words), marks, 1))
        return self

    def average(self, words) -> np.ndarray:
        return self.a + self.b * np.log(words)


def _words_and_marks(essays: list[Essay]) -> tuple[np.ndarray, np.ndarray]:
    return np.array([count_words(e.text) for e in essays]), np.array([e.mark for e in essays])


def _newer(essays: list[Essay], split: str) -> list[Essay]:
    # Sorted by id, as in dev_score, so that the dev halves are the same ones.
    return sorted((e for e in essays if e.kind == "newer" and e.split == split), key=lambda e: e.id)


def _marking(cuts):
    return lambda averages: 1 + np.searchsorted(cuts, averages, side="right")


def known_topics(essays: list[Essay]) -> dict:
    """Dev score when the topics were seen: line from the newer fit essays, cut-offs cross-fitted on dev.

    Also the line and the cut-offs from all of dev, which the final run uses.
    """
    marker = WordCountMarker().fit(*_words_and_marks(_newer(essays, "fit")))
    dev = _newer(essays, "dev")
    words, human = _words_and_marks(dev)
    averages, topics = marker.average(words), np.array([e.topic for e in dev])
    first = halves([(e.topic, e.mark) for e in dev])
    shown, score = cross_fit(lambda v, h: _marking(tune_cuts(v, h)), averages, human, first)
    return {"qwk": score, "by_topic": {t: qwk(human[topics == t], shown[topics == t]) for t in sorted(set(topics))},
            "a": marker.a, "b": marker.b, "cuts": tune_cuts(averages, human)}


def left_out_marks(essays: list[Essay], topics) -> dict[str, int]:
    """The mark of every newer essay on each topic, from a marker that never saw that topic.

    Line and cut-offs come from the newer essays on the other topics: fit essays for the line, dev for the cut-offs.
    """
    marks = {}
    for topic in topics:
        fit = [e for e in _newer(essays, "fit") if e.topic != topic]
        dev = [e for e in _newer(essays, "dev") if e.topic != topic]
        marker = WordCountMarker().fit(*_words_and_marks(fit))
        words, human = _words_and_marks(dev)
        mark = _marking(tune_cuts(marker.average(words), human))
        judged = [e for e in essays if e.kind == "newer" and e.topic == topic]
        marks |= dict(zip((e.id for e in judged), mark(marker.average(_words_and_marks(judged)[0])).tolist()))
    return marks


def main() -> None:
    essays = load_overall()
    marks = left_out_marks(essays, TEST_TOPICS)
    newer = [e for e in essays if e.id in marks]

    def agreement(chosen: list[Essay]) -> float:
        return qwk([e.mark for e in chosen], [marks[e.id] for e in chosen])

    left_out = {"essays": len(newer), "qwk": agreement(newer),
                "by_topic": {t: agreement([e for e in newer if e.topic == t]) for t in sorted(TEST_TOPICS)}}
    print(json.dumps({"known_topics": known_topics(essays), "left_out_topics": left_out}, indent=2))


if __name__ == "__main__":
    main()
