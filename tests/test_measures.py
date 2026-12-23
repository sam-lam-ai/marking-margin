"""The measures of the final run against a second working with scikit-learn and plain numpy, and two rules against a
leak. Made-up essays and stand-in markers.
"""
import json
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from eval import figures, final_run, measures, stages
from marker.config import ROOT, SKILLS, TEST_TOPICS
from marker.textrules import RULES, odd_order, refusal
from tests import make_cases
from tests.madeup import TRAINING_LANGUAGE, ratings, source, stand_ins, tables

P = [f"p{mark}" for mark in range(1, 7)]


def settings(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One run over the made-up essays: the saved marks and the results."""
    with pytest.MonkeyPatch.context() as patch:
        stand_ins(patch)
        job = stages.Job(tmp_path_factory.mktemp("marks"), source())
        stages.run(job)
        yield job, measures.build(job)


# The second working.

def kappa(a, b, step: float = 1) -> float:
    a, b = (np.rint(np.asarray(x, dtype=float) / step).astype(int) for x in (a, b))
    return cohen_kappa_score(a, b, labels=list(range(0, int(6 / step) + 1)), weights="quadratic")


def shown(p, cuts) -> np.ndarray:
    average = (p * np.arange(1, 7)).sum(axis=1)
    return 1 + (average[:, None] >= np.array(cuts)).sum(axis=1)


def ranges(p, marks, level):
    low, high = marks.copy(), marks.copy()
    for i, row in enumerate(p):
        total = row[marks[i] - 1]
        while total < level and (low[i] > 1 or high[i] < 6):
            below = row[low[i] - 2] if low[i] > 1 else -1
            above = row[high[i]] if high[i] < 6 else -1
            if below >= above:
                low[i], total = low[i] - 1, total + below
            else:
                high[i], total = high[i] + 1, total + above
    return low, high


class Second:
    """The ASAP 2.0 essays, marked again from the saved files."""

    def __init__(self, job):
        self.site = settings("web/settings.json")
        self.topics = settings("eval/newtopic_settings.json")["topics"]
        self.ids = job.opened["asap"]["ids"]
        table = tables()["asap"].set_index("id").loc[self.ids]
        read = lambda file: pd.read_csv(job.folder / file).set_index("id")
        marks = read("site-asap.csv").loc[self.ids]
        self.human, self.topic = table["mark"].to_numpy(), table["topic"].to_numpy()
        self.groups = list(table["groups"])
        rules = self.site["rules"]
        self.teacher = np.array([bool(cut) or (refusal(t, rules) is None and odd_order(t, rules))
                                 for t, cut in zip(table["text"], marks["cut"])])
        self.mark = shown(marks[P].to_numpy(), self.site["cuts"])
        self.full = shown(read("full-asap.csv").loc[self.ids, P].to_numpy(), self.site["cuts"])

        every = pd.concat([read(f"newtopic-{own['run']}.csv") for own in self.topics.values()])
        p = every[every["set"] == "asap"].loc[self.ids, P].to_numpy()
        self.new, self.low, self.high = (np.zeros(len(self.ids), dtype=int) for _ in range(3))
        self.over = np.zeros(len(self.ids), dtype=bool)
        for topic, own in self.topics.items():
            k = self.topic == topic
            self.new[k] = shown(p[k], own["cuts"])
            self.low[k], self.high[k] = ranges(p[k], self.new[k], own["level"])
            self.over[k] = p[k, self.new[k] - 1] < own["handover_line"]
        self.over |= self.teacher
        confidence = np.where(self.teacher, 0.0, p[np.arange(len(p)), self.new - 1])
        self.order = np.argsort(confidence, kind="stable")
        self.llm = read("llm.csv")

    def smd(self, member) -> float:
        return (self.mark[member].mean() - self.human[member].mean()) / self.human.std()

    def target_2(self, job) -> float:
        ids = [i for i in job.opened["language"]["ids"] if i != "l4"]
        raw = pd.read_csv(job.folder / "site-language.csv").set_index("id").loc[ids]
        given = ratings(ids)
        margins = []
        for k, skill in enumerate(SKILLS):
            a, b = self.site["stretch"][k]
            ai = np.clip(np.floor(2 * (a + b * raw[f"raw_{skill}"].to_numpy()) + 0.5) / 2, 1, 5)
            one, two = (np.array([given[i][rater][k] for i in ids]) for rater in (0, 1))
            margins.append((kappa(one, ai, 0.5) + kappa(two, ai, 0.5)) / 2 - kappa(one, two, 0.5))
        return min(margins)

    def target_4(self) -> float:
        llm = settings("eval/llm_settings.json")
        at = [self.ids.index(i) for i in self.llm.index]
        adjusted = shown(self.llm[P].to_numpy(), llm["second"]["cuts"])
        better = max((self.llm["mark"].to_numpy(), adjusted), key=lambda m: kappa(self.human[at], m))
        return kappa(self.human[at], self.new[at]) - kappa(self.human[at], better)

    def target_5(self) -> float:
        found = []
        for key in self.groups[0]:
            values = np.array([g.get(key) for g in self.groups])
            found += [self.smd(values == v) for v in set(values) if (values == v).sum() >= 200]
        assert len(found) >= 4
        return max(found, key=abs)

    def kept(self) -> np.ndarray:
        return self.order[int(len(self.order) * 0.3 + 0.5):]


def test_the_nine_targets(run):
    job, results = run
    second = Second(job)
    speed = [e for e in settings("eval/results/browser_speed.json")["trained"] if e["headed"]]
    kept = second.kept()
    expected = {
        "1": kappa(second.human, second.mark), "2": second.target_2(job), "3": kappa(second.human, second.new),
        "4": second.target_4(), "5": second.target_5(),
        "6a": np.mean((second.low <= second.human) & (second.human <= second.high)),
        "6b": np.mean(second.human[kept] == second.new[kept]) - np.mean(second.human == second.new),
        "7a": kappa(second.human, second.mark) - kappa(second.human, second.full), "7b": speed[0]["median_s"]}
    found = {row["id"]: row["value"] for row in results["targets"]}
    assert found == pytest.approx(expected, abs=1e-9)
    assert not math.isclose(found["7a"], 0.0)  # the made-up full model differs, so the two files are told apart


def test_figures_by_topic_group_and_share_handed_over(run):
    job, results = run
    second = Second(job)
    for topic in TEST_TOPICS:
        member = second.topic == topic
        assert results["overall"]["by_topic"][topic]["smd"]["value"] == pytest.approx(second.smd(member))
    last = results["new_topics"]["handover_curve"][-1]
    kept = second.order[int(len(second.order) * 0.5 + 0.5):]
    assert last["same"] == pytest.approx(np.mean(second.human[kept] == second.new[kept]))
    rows = [r for r in results["fairness"]["overall"]["new_topic_marks"] if not r.get("too_small")]
    for row in rows:
        member = np.array([g.get(row["group"]) == row["value"] for g in second.groups])
        assert row["handed_over"] == pytest.approx(second.over[member].mean())
        held = (second.low <= second.human) & (second.human <= second.high)
        assert row["ranges_held"] == pytest.approx(held[member].mean())


def test_left_out_language_scores_use_each_models_own_stretch(run):
    job, results = run
    ids, given = job.opened["language"]["ids"], tables()["language"].set_index("id")["scores"]
    for k, skill in enumerate(SKILLS):
        ai = {}
        for own in settings("eval/newtopic_settings.json")["topics"].values():
            part = pd.read_csv(job.folder / f"newtopic-{own['run']}.csv")
            part, (a, b) = part[part["set"] == "language"], own["stretch"][k]
            ai |= dict(zip(part.id, np.clip(np.floor(2 * (a + b * part[f"raw_{skill}"]) + 0.5) / 2, 1, 5)))
        expected = kappa([given[i][k] for i in ids], [ai[i] for i in ids], 0.5)
        assert results["language"]["skills"][skill]["left_out_with_average_score"]["value"] == pytest.approx(expected)


def test_the_word_count_beside_target_3_is_the_one_for_new_topics(run):
    job, results = run
    words = pd.read_csv(job.folder / "words.csv").set_index("id").loc[job.opened["asap"]["ids"]]
    human = tables()["asap"].set_index("id").loc[words.index, "mark"]
    assert not (words["known"] == words["left_out"]).all()
    assert results["targets"][2]["word_count"] == pytest.approx(kappa(human, words["left_out"]))


def test_an_essay_with_odd_word_order_goes_to_the_teacher():
    odd = next(text for _, text, expected in make_cases.order_cases() if expected)
    flags = figures.text_flags(pd.DataFrame({"text": [odd]}), [0], RULES)
    assert list(flags.odd) == [True] and list(flags.teacher) == [True]


def test_the_error_by_length_has_no_sign():
    """Marks too high and too low by one are errors of 1, not of 0."""
    rows = measures._by_length(np.arange(10), np.full(10, 3.0), np.array([2.0, 4.0] * 5))
    assert [row["average_error"] for row in rows] == [1.0] * 5


# No leak.

def shuffled() -> dict:
    made, rng = tables(), np.random.default_rng(1)
    for name, column in (("asap", "mark"), ("language", "scores"), ("csee", "teacher")):
        made[name][column] = made[name][column].to_numpy()[rng.permutation(len(made[name]))]
    return made


def test_no_saved_mark_depends_on_the_test_marks(run, monkeypatch, tmp_path):
    job, _ = run
    stand_ins(monkeypatch)
    other = stages.Job(tmp_path, source(shuffled))
    stages.run(other)
    files = sorted(p.name for p in job.folder.iterdir()
                   if p.name.startswith(("site-", "full-", "newtopic-", "words")))
    assert len(files) == 11
    for name in files:
        assert (other.folder / name).read_bytes() == (job.folder / name).read_bytes(), name


def test_the_run_leaves_out_copies_of_fit_and_dev_essays():
    assert set(final_run.final_source().learned_from) == {"fit", "dev"}


def test_each_language_essay_goes_to_the_model_without_its_fold(run):
    job, _ = run
    fold_of = {e.topic.lower(): e.fold for e in TRAINING_LANGUAGE}
    topic_of = tables()["language"].set_index("id")["topic"].str.strip()
    for own in settings("eval/newtopic_settings.json")["topics"].values():
        saved = pd.read_csv(job.folder / f"newtopic-{own['run']}.csv")
        ids = [i for i in saved.id[saved["set"] == "language"] if topic_of[i] in fold_of]
        assert ids and {fold_of[topic_of[i]] for i in ids} == {own["fold"]}
