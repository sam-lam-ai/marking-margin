"""Made-up essays and stand-in markers for the tests of the final run. Nothing here reads a real essay or locked file.

Each text has a hidden quality that its human mark and every marker's answer lean on, so that the measures have
something to measure. The markers see only the text.
"""
import hashlib
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from eval import stages
from marker import llm, stats
from marker.config import TEST_TOPICS
from marker.data import Essay, LanguageEssay
from marker.llm import LlmMark

LABELS = {"english_learner": ("Yes", "No"), "low_income": ("a", "b"), "disability": ("c", "d"),
          "gender": ("F", "M"), "ethnicity": ("e", "f", "g")}
LANGUAGE_LABELS = ("low_income", "gender", "ethnicity")


def _rng(*parts: str) -> np.random.Generator:
    return np.random.default_rng(list(hashlib.sha256("|".join(parts).encode()).digest()[:8]))


def quality(text: str) -> float:
    """1 to 6, carried by the length of the text: between 60 and 159 words."""
    return 1 + 5 * min(1.0, max(0.0, (len(text.split()) - 60) / 99))


def text(seed: str, words: int | None = None) -> str:
    """Made-up words among common English ones, so that the refusal rules let it through."""
    rng = random.Random(seed)
    words = words or rng.randrange(60, 160)
    made_up = lambda: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6))
    return " ".join(made_up() if n % 2 else rng.choice(("the", "and", "of", "to", "in", "is")) for n in range(words))


def mark_of(essay: str, noise: float = 0.7) -> int:
    return int(np.clip(round(quality(essay) + _rng("human", essay).normal(0, noise)), 1, 6))


def groups_of(n: int, keys=tuple(LABELS)) -> dict:
    return {key: LABELS[key][(n // (position + 1)) % len(LABELS[key])] for position, key in enumerate(keys)}


def probabilities(essay: str, marker: str) -> np.ndarray:
    centre = quality(essay) + _rng(marker, essay).normal(0, 0.6)
    weights = np.exp(-((np.arange(1, 7) - centre) ** 2) / 0.8)
    return weights / weights.sum()


def outputs(texts, marker: str):
    """What a small model says: mark probabilities, raw language values, and whether the essay was cut."""
    n = len(texts)
    raw = [quality(t) * 0.7 + _rng(marker, "language", t).normal(0, 0.5, 6) for t in texts]
    cut = [_rng("cut", t).random() < 0.04 for t in texts]
    return (np.array([probabilities(t, marker) for t in texts]).reshape(n, 6), np.array(raw).reshape(n, 6),
            np.array(cut, dtype=bool))


def llm_mark(essay: str) -> LlmMark:
    """The written mark and the probabilities disagree on purpose, so that the two versions of the 8B model differ."""
    written = int(np.clip(round(quality(essay) + _rng("8b", essay).normal(0, 1.8)), 1, 6))
    return LlmMark(written, tuple(probabilities(essay, "8b")))


TRAINING = [Essay(f"t{n}", t, TEST_TOPICS[n % 5], "newer", mark_of(t), groups_of(n), "dev" if n % 3 == 0 else "fit")
            for n, t in ((n, text(f"train{n}")) for n in range(300))]
# Training spells the topics "Prompt n", the test table "prompt n ": they are the same topics.
TRAINING_LANGUAGE = [LanguageEssay(f"tl{n}", text(f"trainl{n}"), f"Prompt {n % 5}", (3.0,) * 6,
                                   groups_of(n, LANGUAGE_LABELS), "fit", n % 5) for n in range(40)]


def _scores(essay: str, noise: float, who: str) -> tuple[float, ...]:
    values = quality(essay) * 0.7 + _rng(who, essay).normal(0, noise, 6)
    return tuple(float(v) for v in np.clip(np.round(2 * values) / 2, 1, 5))


def tables() -> dict:
    asap = pd.DataFrame([{"id": f"a{n}", "text": t, "topic": TEST_TOPICS[n % 5], "mark": mark_of(t),
                          "groups": groups_of(n)} for n, t in ((n, text(f"asap{n}")) for n in range(500))])
    asap.loc[7, "text"] = TRAINING[1].text  # a copy of a fit essay
    asap.loc[8, "text"] = TRAINING[3].text  # a copy of a dev essay
    language = pd.DataFrame([{"id": f"l{n}", "text": t, "topic": f"prompt {n % 6} ",  # 5: in no fold
                              "scores": _scores(t, 0.4, "average"), "groups": groups_of(n, LANGUAGE_LABELS)}
                             for n, t in ((n, text(f"lang{n}")) for n in range(120))])
    csee = pd.DataFrame([{"id": f"c{n}", "text": text(f"csee{n}"), "topic": str(n % 2), "teacher": float(n % 21)}
                         for n in range(100)])
    return {"asap": asap, "language": language, "csee": csee}


def ratings(ids, left_out=None) -> dict:
    """Two raters for every essay but l4."""
    texts = tables()["language"].set_index("id")["text"]
    return {i: [_scores(texts[i], 0.6, "one"), _scores(texts[i], 0.6, "two")] for i in ids if i != "l4"}


def source(make_tables=tables, give_ratings=ratings) -> stages.Source:
    return stages.Source(make_tables, give_ratings, learned_from=("fit", "dev"), llm_size=200)


def stand_ins(monkeypatch) -> list[str]:
    """Replace the training essays and every marker; the returned list receives the name of each marker asked."""
    calls = []
    monkeypatch.setattr(stages, "load_overall", lambda extra=False: TRAINING)
    monkeypatch.setattr(stages, "load_language", lambda: TRAINING_LANGUAGE)
    monkeypatch.setattr(stages, "_mark_site", lambda texts: (calls.append("site"), outputs(texts, "site"))[1])
    monkeypatch.setattr(stages, "_mark_run", lambda run, texts: (calls.append(run), outputs(texts, run))[1])

    def mark_llm(texts, prompt, path):
        calls.append("llm")
        return {i: llm_mark(t) for i, t in texts.items()}

    monkeypatch.setattr(stages, "_mark_llm", mark_llm)
    monkeypatch.setattr(stages, "check_llm", lambda: None)
    monkeypatch.setattr(llm, "server_info", lambda: {"ollama_version": "made up"})
    monkeypatch.setattr(stages, "check_card", lambda gib: None)
    for fn in (stats.boot, stats.paired_boot):  # few resamples: no test here is about an interval, and it is quicker
        monkeypatch.setattr(fn, "__defaults__", (20, 7))
    return calls


@pytest.fixture
def job(monkeypatch, tmp_path):
    calls = stand_ins(monkeypatch)
    return SimpleNamespace(job=stages.Job(tmp_path / "marks", source()), calls=calls, folder=tmp_path / "marks")
