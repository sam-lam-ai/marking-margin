"""How far two human raters agree on the six language scores, on ELLIPSE's training essays.

`python -m eval.raters` writes eval/results/raters_train.json. The figures show how high the agreement of any marker
with these raters can be expected to get.
"""
import json

import numpy as np

from marker.config import RESULTS, SKILLS
from marker.data import training_ratings
from marker.stats import qwk


def _pair(ratings: dict[str, list[tuple[float, ...]]]) -> tuple[np.ndarray, np.ndarray]:
    """The first and the second rater's scores, one row for each essay and one column for each skill."""
    scores = np.array([given[:2] for given in ratings.values()], dtype=float)
    return scores[:, 0], scores[:, 1]


def rater_agreement(ratings: dict[str, list[tuple[float, ...]]]) -> dict[str, float]:
    """qwk between the first two raters, for each skill."""
    first, second = _pair(ratings)
    return {skill: qwk(first[:, k], second[:, k]) for k, skill in enumerate(SKILLS)}


def rating_differences(ratings: dict[str, list[tuple[float, ...]]]) -> dict[str, dict[str, float]]:
    """The share of essays on which the two raters gave the same score, scores one apart, or scores further apart.

    Raters who settle their differences leave few or none further than one apart.
    """
    first, second = _pair(ratings)
    apart = np.abs(first - second)
    return {skill: {"same": float(np.mean(apart[:, k] == 0)),
                    "one_apart": float(np.mean((apart[:, k] > 0) & (apart[:, k] <= 1))),
                    "further": float(np.mean(apart[:, k] > 1))}
            for k, skill in enumerate(SKILLS)}


def main() -> None:
    left_out = {}
    ratings = training_ratings(left_out)
    result = {"essays": len(ratings), "left_out": left_out, "agreement": rater_agreement(ratings),
              "differences": rating_differences(ratings)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2) + "\n"
    (RESULTS / "raters_train.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print("scores used:", sorted({score for given in ratings.values() for scores in given for score in scores}))


if __name__ == "__main__":
    main()
