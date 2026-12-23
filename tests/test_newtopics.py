"""The five new-topic models and the settings made from their marks, all on made-up marks."""
import csv
import json
import sys
import threading
import types
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from marker import newtopics, runs
from marker.config import MARKS, MAX_TOKENS, SKILLS, TEST_TOPICS
from marker.data import Essay, LanguageEssay
from marker.newtopics import LookLimit, live_settings, look, own_cuts, topic_settings
from marker.runs import Recipe
from marker.textrules import RULES

SITE = Recipe(square=0.0)
CUTS = {topic: (1.5, 2.5, 3.5, 4.5, 5.5) for topic in TEST_TOPICS}
P = [f"p{mark}" for mark in MARKS]
# Each model leans its own way, so only its own cut-offs turn its average marks back into the human marks.
LEANS = dict(zip(TEST_TOPICS, (0.0, 0.3, -0.3, 0.6, -0.6)))


def table(ids, topics, marks, probabilities, cut=0) -> pd.DataFrame:
    return pd.DataFrame({"id": ids, "topic": topics, "mark": marks,
                         **{name: np.asarray(probabilities)[:, k] for k, name in enumerate(P)}, "cut": cut})


def sure(mark: int, confidence: float) -> list[float]:
    """Probabilities whose average is `mark`, with `confidence` on it."""
    p = [0.0] * 6
    p[mark - 1] = confidence
    p[mark - 2] = p[mark] = (1 - confidence) / 2
    return p


def topic_table(topic: str, confidence: float, essays: int = 10, human: int = 3, cut=0) -> pd.DataFrame:
    return table([f"{topic}{i}" for i in range(essays)], topic, human, [sure(3, confidence)] * essays, cut)


def random_table(topic: str, seed: int, essays: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    human = rng.integers(1, 7, essays)
    centres, sharpness = human + rng.normal(0, 0.8, essays), rng.uniform(0.3, 3, essays)
    logits = -(np.arange(1, 7) - centres[:, None]) ** 2 * sharpness[:, None]
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return table([f"{topic}{i}" for i in range(essays)], topic, human, p)


def all_topics(seed: int = 0) -> pd.DataFrame:
    return pd.concat([random_table(t, seed + k) for k, t in enumerate(TEST_TOPICS)], ignore_index=True)


def leaning(mark: int, lean: float) -> list[float]:
    """Probabilities whose average is mark + lean."""
    average, p = mark + lean, [0.0] * 6
    low = int(average)
    p[low - 1] = 1 - (average - low)
    p[low] += average - low
    return p


def newer_essays() -> list[Essay]:
    return [Essay(f"{k}-{i}", "text", topic, "newer", 2 + i % 4, {"gender": "FM"[i % 2]}, "dev" if i < 8 else "fit")
            for k, topic in enumerate(TEST_TOPICS) for i in range(12)]


def language_essays() -> list[LanguageEssay]:
    return [LanguageEssay(f"l{i}", "text", f"language topic {i % 5}", (1.0 + i % 9 / 2,) * 6, {}, "dev", i % 5)
            for i in range(45)]


def write_run(name: str, lean: float, fold: int | None, described: dict) -> None:
    """A finished run's files. Its language marks are exactly right, but garbage on the fold it never saw."""
    folder = runs.RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    essays = newer_essays()
    table([e.id for e in essays], [e.topic for e in essays], [e.mark for e in essays],
          [leaning(e.mark, lean + 0.3 * (e.topic == described.get("leave_topic"))) for e in essays]
          ).to_csv(folder / "dev_overall.csv", index=False)
    language = language_essays()
    raw = {f"raw_{s}": [9.0 - e.scores[0] * 3 if e.fold == fold else e.scores[0] for e in language] for s in SKILLS}
    pd.DataFrame({"id": [e.id for e in language], "topic": [e.topic for e in language], **raw,
                  **{f"human_{s}": [e.scores[0] for e in language] for s in SKILLS}}
                 ).to_csv(folder / "dev_language.csv", index=False)
    (folder / "recipe.json").write_text(json.dumps(described), encoding="utf-8")


@pytest.fixture(autouse=True)
def folders(monkeypatch, tmp_path):
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runs, "RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(newtopics, "MARKS_DIR", tmp_path / "newtopics")
    monkeypatch.setattr(newtopics, "LOOKS_CSV", tmp_path / "looks.csv")
    monkeypatch.setattr(newtopics, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr(newtopics, "TOPIC_SETTINGS", tmp_path / "newtopic_settings.json")
    monkeypatch.setattr(newtopics, "load_overall", lambda: [*newer_essays(), Essay(
        "old", "text", TEST_TOPICS[0], "older", 3, {}, "fit")])
    monkeypatch.setattr(newtopics, "load_language", language_essays)


@pytest.fixture
def trained(monkeypatch) -> list[tuple]:
    """A stand-in for marker.train, which needs torch: it notes what it was asked to train."""
    calls = []

    def train(name, recipe, leave_topic=None, leave_fold=None):
        calls.append((name, recipe, leave_topic, leave_fold))
        write_run(name, LEANS[leave_topic], leave_fold,
                  {**asdict(recipe), "leave_topic": leave_topic, "leave_fold": leave_fold})

    def mark_essays(name, essays):
        lean = LEANS[next(topic for called, _, topic, _ in calls if called == name)]
        return table([e.id for e in essays], [e.topic for e in essays], [e.mark for e in essays],
                     [leaning(e.mark, lean) for e in essays])

    monkeypatch.setitem(sys.modules, "marker.train", types.SimpleNamespace(train=train, mark_essays=mark_essays))
    return calls


def logged() -> list[dict]:
    with newtopics.LOOKS_CSV.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_own_cuts_leave_the_topic_out():
    marks = all_topics()
    (runs.RUNS / "m").mkdir(parents=True)
    marks.to_csv(runs.RUNS / "m" / "dev_overall.csv", index=False)
    with_topic, without = own_cuts("m"), own_cuts("m", TEST_TOPICS[0])
    marks.loc[marks.topic == TEST_TOPICS[0], "mark"] = 6
    marks.to_csv(runs.RUNS / "m" / "dev_overall.csv", index=False)
    assert own_cuts("m", TEST_TOPICS[0]) == without and own_cuts("m") != with_topic


def test_topic_settings_ignore_the_judged_topic():
    marks = all_topics()
    before = topic_settings(marks, CUTS, TEST_TOPICS[2])
    assert before["cuts"] == CUTS[TEST_TOPICS[2]]
    judged = marks.topic == TEST_TOPICS[2]
    changed = marks.copy()
    changed.loc[judged, P] = 1 / 6
    changed.loc[judged, "mark"] = 6
    changed.loc[judged, "cut"] = 1
    assert topic_settings(changed, CUTS, TEST_TOPICS[2]) == before
    assert topic_settings(marks[~judged], CUTS, TEST_TOPICS[2]) == before
    assert topic_settings(changed, CUTS, TEST_TOPICS[3]) != topic_settings(marks, CUTS, TEST_TOPICS[3])


def test_equal_weight_for_each_topic():
    """One topic has 900 sure and right essays, three have 10 less sure essays each, whose human mark is 2."""
    big, *small, judged = TEST_TOPICS
    marks = pd.concat([topic_table(big, 0.9, essays=900),
                       *(topic_table(t, c, human=2) for t, c in zip(small, (0.4, 0.5, 0.6))),
                       topic_table(judged, 0.2)], ignore_index=True)
    found = topic_settings(marks, CUTS, judged)
    # Counted essay by essay, the big topic would set both: a line of 0.9 and a level of 0.
    assert found["handover_line"] == 0.6 and found["handed_over"] == pytest.approx(0.5)
    assert found["level"] == pytest.approx(0.6)  # the lower neighbour joins first, so mark 2 needs only the confidence


def test_cut_essays_count_as_the_least_sure():
    cut = [1, 1, 1] + [0] * 7
    marks = pd.concat([topic_table(t, 0.8, human=[2] * 3 + [3] * 7, cut=cut) for t in TEST_TOPICS], ignore_index=True)
    found = topic_settings(marks, CUTS, TEST_TOPICS[0])
    assert found["handover_line"] == 0.8 and found["handed_over"] == pytest.approx(0.3)
    assert found["level"] == pytest.approx(0.8)  # only the cut essays need it, so it shows that they count


def test_live_settings_use_all_five_topics():
    write_run("r06", 0.0, None, {})
    marks = all_topics()
    base = live_settings("r06", marks, CUTS)
    assert base["cuts"] == list(own_cuts("r06")) and base["max_tokens"] == MAX_TOKENS
    for topic in TEST_TOPICS:
        changed = marks.copy()
        changed.loc[changed.topic == topic, P] = 1 / 6
        other = live_settings("r06", changed, CUTS)
        assert (other["level"], other["handover_line"]) != (base["level"], base["handover_line"]), topic


def test_a_look_judges_each_topic_with_the_model_that_never_saw_it(trained):
    report = look(1, SITE)
    assert [(name, topic, fold) for name, _, topic, fold in trained] == [
        (f"nt1-{slug}", topic, fold) for fold, (slug, topic) in
        enumerate(zip(("cars", "faces", "venus", "mars", "cowboy"), TEST_TOPICS))]
    assert all(recipe == SITE for _, recipe, _, _ in trained)
    marks = pd.read_csv(newtopics.MARKS_DIR / "look1.csv")
    assert list(marks) == ["id", "topic", "mark", *P, "cut"]
    assert sorted(marks.id) == sorted(e.id for e in newer_essays())  # fit and dev, and no older essay
    assert report.overall == 1.0 and report.by_topic == dict.fromkeys(TEST_TOPICS, 1.0)

    [line] = logged()
    assert list(line) == ["number", "date", "recipe", "overall", *TEST_TOPICS]
    assert (line["number"], json.loads(line["recipe"])) == ("1", {"square": 0.0})
    trained.clear()
    assert look(1, Recipe(square=0)) == report and len(logged()) == 1 and not trained
    with pytest.raises(ValueError):
        look(1, Recipe())


def test_a_teacher_leaves_out_what_its_student_leaves_out(trained):
    look(2, Recipe(square=0.0, teacher="big"))
    assert [recipe.teacher for _, recipe, _, _ in trained] == [
        "big-cars", "big-faces", "big-venus", "big-mars", "big-cowboy"]
    assert json.loads(logged()[0]["recipe"]) == {"square": 0.0, "teacher": "big"}


def test_third_look_is_refused(trained):
    look(1, SITE)
    look(2, Recipe(square=0.0, extra=True))
    trained.clear()
    for number in (3, 0):
        with pytest.raises(LookLimit):
            look(number, SITE)
    assert not trained and len(logged()) == 2


def test_a_second_look_started_at_the_same_time_waits(trained):
    second = threading.Thread(target=look, args=(1, SITE), daemon=True)
    with runs.locked(newtopics.MARKS_DIR / "looks.lock"):
        second.start()
        second.join(0.5)
        assert second.is_alive() and not trained
    second.join(30)
    assert len(logged()) == 1


def test_settings_file_has_every_key(trained, capsys):
    look(1, SITE)
    write_run("r06", 0.0, None, {**asdict(SITE), "leave_topic": None, "leave_fold": None})
    newtopics.main(["settings", "1", "r06"])

    live = read(newtopics.SETTINGS)
    assert set(live) == {"model", "max_tokens", "cuts", "level", "handover_line", "stretch", "bands", "rules"}
    assert live["model"] == {"file": "", "bytes": 0, "sha256": ""}
    assert live["rules"] == RULES and set(RULES) == {"letters", "min_words", "common", "symbols", "odd_pairs", "distinct"}
    assert len(live["cuts"]) == 5 and len(live["stretch"]) == 6 and live["bands"] == [2.25, 3.25, 3.75]

    made = read(newtopics.TOPIC_SETTINGS)
    assert (made["recipe"], made["look"], made["site_run"]) == ({"square": 0.0}, 1, "r06")
    assert list(made["topics"]) == list(TEST_TOPICS)
    assert made["live"]["level"] == live["level"] and made["live"]["handover_line"] == live["handover_line"]
    assert 0 < made["live"]["handed_over"] <= 1
    for fold, (topic, entry) in enumerate(made["topics"].items()):
        assert entry["cuts"] == list(own_cuts(entry["run"], topic)) != list(own_cuts(entry["run"]))
        assert set(entry) == {"run", "fold", "cuts", "level", "handover_line", "handed_over", "stretch"}
        assert entry["fold"] == fold and entry["run"].startswith("nt1-")
        for a, b in entry["stretch"]:  # set without the fold's essays, whose raw marks are garbage
            assert (a, b) == (pytest.approx(0, abs=1e-9), pytest.approx(1))

    # Writing the settings again must not lose the model that was filled in later.
    model = {"file": "model.onnx", "bytes": 3, "sha256": "abc"}
    newtopics.SETTINGS.write_text(json.dumps({**live, "model": model}), encoding="utf-8")
    newtopics.main(["settings", "1", "r06"])
    assert read(newtopics.SETTINGS)["model"] == model


@pytest.mark.parametrize("wrong", [dict(square=0.5), dict(leave_topic=TEST_TOPICS[0])])
def test_settings_refuse_a_site_run_that_is_not_the_look_s_recipe(trained, wrong):
    look(1, SITE)
    write_run("r99", 0.0, None, {**asdict(SITE), "leave_topic": None, "leave_fold": None, **wrong})
    with pytest.raises(ValueError, match="r99"):
        newtopics.write_settings(1, "r99")
    assert not newtopics.SETTINGS.exists()


def test_groups_command(trained, capsys):
    look(1, SITE)
    capsys.readouterr()
    newtopics.main(["groups", "1"])
    rows = json.loads(capsys.readouterr().out)
    assert rows == [{"group": "gender", "value": value, "n": 30, "too_small": True} for value in "FM"]


def test_group_labels_follow_the_ids(trained, monkeypatch):
    look(1, SITE)
    monkeypatch.setattr(newtopics, "group_rows", lambda human, ai, labels: labels)
    groups = {e.id: e.groups for e in newer_essays()}
    assert newtopics._groups(1) == [groups[i] for i in pd.read_csv(newtopics.MARKS_DIR / "look1.csv").id]


def test_groups_shows_nothing_for_a_look_that_is_not_in_the_log(trained, capsys):
    look(1, SITE)
    newtopics.LOOKS_CSV.unlink()  # as after a stop between writing the marks and writing the line
    capsys.readouterr()
    with pytest.raises(ValueError, match="look 1"):
        newtopics.main(["groups", "1"])
    assert not capsys.readouterr().out


def test_a_run_made_another_way_stops_the_look_before_any_training(trained):
    write_run("nt1-cowboy", 0.0, 4, {**asdict(Recipe()), "leave_topic": TEST_TOPICS[4], "leave_fold": 4})
    with pytest.raises(ValueError, match="nt1-cowboy"):
        look(1, SITE)
    assert not trained and not newtopics.LOOKS_CSV.exists()


def test_a_second_look_needs_another_recipe(trained):
    look(1, SITE)
    trained.clear()
    with pytest.raises(ValueError, match="look 1"):
        look(2, Recipe(square=0))
    assert not trained and len(logged()) == 1


def test_an_empty_log_of_looks_still_gets_its_header(trained):
    newtopics.LOOKS_CSV.write_text("", encoding="utf-8")  # a stop while the first line was being written
    look(1, SITE)
    assert [line["number"] for line in logged()] == ["1"]
