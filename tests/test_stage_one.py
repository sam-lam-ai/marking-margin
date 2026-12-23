"""What stops the final run, and the guards around saved marks and written results. Made-up essays only."""
import contextlib
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from eval import checks, final_run, freeze, stages
from eval.freeze import StopRun
from marker import llm
from marker.config import TEST_TOPICS
from marker.download import RemoteFile
from tests.madeup import TRAINING, TRAINING_LANGUAGE, job, ratings, source, tables  # noqa: F401  (job is a fixture)


def changed(name, column, rows, value) -> dict:
    """The made-up tables with another value in some rows."""
    made = tables()
    for row in rows:
        if column == "label":
            key, new = value
            groups = dict(made[name].at[row, "groups"])
            groups.pop(key) if new is None else groups.update({key: new})
            made[name].at[row, "groups"] = groups
        else:
            made[name].at[row, column] = value
    return made


def stops(job, made, give_ratings=ratings) -> str:
    """Stage 1 must stop: nothing marked, nothing saved. Returns the message."""
    job.job.source = source(lambda: made, give_ratings)
    with pytest.raises(StopRun) as stopped:
        stages.run(job.job)
    assert job.calls == [] and not (job.folder / "open.json").exists()
    message = str(stopped.value)
    assert message.endswith(f"To go on: {checks.NEXT}.") and "--after-crash" in message
    return message


@pytest.mark.parametrize("name, key, value", [("asap", "english_learner", "yes"), ("asap", "ethnicity", "1"),
                                              ("language", "gender", "female")])
def test_a_label_value_that_training_lacks_stops_the_run(job, name, key, value):
    message = stops(job, changed(name, "label", range(3), (key, value)))
    assert f"{key} has the value '{value}' on 3 essays" in message


def test_a_label_missing_on_more_than_a_tenth_stops_the_run(job):
    message = stops(job, changed("asap", "label", range(100, 151), ("english_learner", None)))
    assert "english_learner is missing on 51 essays" in message


def test_essays_without_a_label_are_counted(job):
    job.job.source = source(lambda: changed("asap", "label", range(100, 140), ("disability", None)))
    stages.run(job.job)
    assert job.job.opened["asap"]["counts"]["without_label"] == {
        "english_learner": 0, "low_income": 0, "disability": 40, "gender": 0, "ethnicity": 0}


@pytest.mark.parametrize("name, column, value", [
    ("asap", "text", "  "), ("asap", "mark", 7), ("language", "scores", (0.0,) + (3.0,) * 5),
    ("language", "scores", (5.5,) + (3.0,) * 5), ("csee", "teacher", 21.0)])
def test_more_than_one_in_a_hundred_left_out_stops_the_run(job, name, column, value):
    made = tables()
    rows = range(20, 21 + len(made[name]) // 100)  # one more than 1% of the set
    for row in rows:
        made[name].at[row, column] = value
    assert f"{name}: {len(rows)} of {len(made[name])} essays" in stops(job, made)


def test_one_language_essay_without_a_usable_score_is_counted(job):
    job.job.source = source(lambda: changed("language", "scores", [20], (0.0,) + (3.0,) * 5))
    stages.run(job.job)
    assert job.job.opened["language"]["counts"]["no_mark"] == 1


def test_missing_ratings_on_more_than_one_in_twenty_stop_the_run(job):
    few = lambda ids, left_out=None: {i: r for i, r in ratings(ids).items() if int(i[1:]) >= 8}
    assert "language: 8 essays lack two complete ratings" in stops(job, tables(), few)


def test_topics_in_other_capitals_go_to_the_model_that_left_them_out(job):
    stages.run(job.job)  # training says "Prompt 1", the test table "prompt 1 "
    assert job.job.opened["language"]["counts"]["topic_in_no_fold"] == 20
    topics = stages.topic_settings()["topics"]
    for topic, own in topics.items():
        saved = job.job.read(f"newtopic-{own['run']}.csv")
        given = {int(i[1:]) % 6 for i in saved.id[saved["set"] == "language"]}
        # Folds are numbered like the made-up topics; topic 5 is in no fold and goes to the first model.
        assert given == {own["fold"]} | ({5} if topic == TEST_TOPICS[0] else set())


def test_an_unknown_topic_says_what_to_do(job):
    assert "'Another' (1 essays)" in stops(job, changed("asap", "topic", [0], "Another"))


def test_an_id_twice_stops_the_run_also_when_one_of_the_two_is_unusable(job):
    made = tables()
    made["asap"].loc[20, ["id", "text"]] = ["a21", "  "]
    assert "asap: 1 ids appear twice" in stops(job, made)


def copies(rows) -> dict:
    """The made-up tables with copies of training essays in `rows`; rows 7 and 8 are copies already."""
    made = tables()
    for n, row in enumerate(rows):
        made["asap"].loc[row, "text"] = TRAINING[6 + 3 * n].text
    return made


def test_more_than_one_in_a_hundred_near_copies_stops_the_run(job):
    assert "asap: 6 of 500 essays are near-copies" in stops(job, copies(range(20, 24)))


def test_one_in_a_hundred_near_copies_goes_on(job):
    job.job.source = source(lambda: copies(range(20, 23)))
    stages.run(job.job)
    assert job.job.opened["asap"]["counts"]["near_copies"] == 5


def test_copies_of_language_training_essays_are_left_out(job):
    job.job.source = source(lambda: changed("language", "text", [7], TRAINING_LANGUAGE[1].text))
    stages.run(job.job)
    assert job.job.opened["language"]["counts"]["near_copies"] == 1
    assert "l7" not in job.job.opened["language"]["ids"]


def test_a_language_essay_without_a_topic_goes_to_the_first_model(job):
    job.job.source = source(lambda: changed("language", "topic", [3], float("nan")))
    stages.run(job.job)
    first = job.job.read("newtopic-nt1-cars.csv")
    assert job.job.opened["language"]["counts"]["topic_in_no_fold"] == 21
    assert "l3" in set(first.id[first["set"] == "language"])


# The 8B model's marks name the Ollama that made them.

def test_the_lock_names_every_ollama_version_that_marked(job, monkeypatch):
    monkeypatch.setattr(final_run, "PACKAGES", ())  # the packages for marking are not there in CI
    versions = iter(["1.0", "2.0"])
    monkeypatch.setattr(llm, "server_info", lambda: {"ollama_version": next(versions)})
    stages.run(job.job)
    (job.folder / "llm.csv").unlink()
    stages.run(job.job)
    stages.run(job.job)  # everything is done: nothing is marked and no version is noted
    assert final_run.lock_content(job.job, {})["ollama_version"]["run"] == ["1.0", "2.0"]


# Saved stages belong to the code that made them.

def test_marks_of_another_version_are_not_resumed(job):
    stages.run(job.job)
    opened = job.job.opened
    opened["stamp"] = "another"
    (job.folder / "open.json").write_text(json.dumps(opened), encoding="utf-8")
    job.calls.clear()
    (job.folder / "site-asap.csv").unlink()
    with pytest.raises(StopRun, match="another version"):
        stages.run(job.job)
    assert job.calls == []


@pytest.mark.parametrize("name, counts", [("marker/decode.py", True), ("eval/stages.py", True),
                                          ("eval/checks.py", True),
                                          ("eval/essay_choice.py", True),
                                          ("eval/final_run.py", True), ("web/settings.json", True),
                                          ("eval/newtopic_settings.json", True), ("eval/llm_settings.json", True),
                                          ("marker/prompts/rubric.md", True), ("eval/school.py", False),
                                          ("eval/measures.py", False), ("eval/targets.py", False)])
def test_the_stamp_covers_what_the_marks_are_made_from(monkeypatch, tmp_path, name, counts):
    monkeypatch.setattr(stages, "ROOT", tmp_path)
    for file in ("marker/decode.py", "eval/stages.py", "eval/essay_choice.py", "eval/checks.py", "eval/final_run.py",
                 "web/settings.json", "eval/newtopic_settings.json", "eval/llm_settings.json",
                 "marker/prompts/rubric.md", "eval/school.py", "eval/measures.py", "eval/targets.py"):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text("one", encoding="utf-8")
    before = stages.stamp()
    (tmp_path / name).write_text("two", encoding="utf-8")
    assert (stages.stamp() != before) is counts


# Writing the results.

@pytest.fixture
def making(monkeypatch, tmp_path):
    """final_run.make with the stages and measures replaced."""
    results = {name.removesuffix(".json"): {} for name in freeze.RESULT_FILES}
    results["targets"] = [{"id": "1", "value": 0.8}, {"id": "2", "value": 0.1}]
    monkeypatch.setattr(stages, "run", lambda job: None)
    monkeypatch.setattr(final_run.measures, "build", lambda job: results)
    monkeypatch.setattr(final_run, "note_start", lambda marks, files: {"commit": "abc"})
    monkeypatch.setattr(final_run, "lock_content", lambda job, started: started)
    return results, tmp_path / "results", SimpleNamespace(folder=tmp_path / "marks")


def test_nothing_is_written_when_a_target_has_no_value(making):
    results, folder, job = making
    results["targets"][1]["value"] = None
    with pytest.raises(StopRun, match="target 2:"):
        final_run.make(job, folder, {})
    assert not folder.exists() and not job.folder.exists()


def test_the_hashes_are_compared_again_before_writing(making):
    _, folder, job = making

    def changed_meanwhile():
        raise StopRun("changed since the freeze: marker/decode.py")

    with pytest.raises(StopRun, match="changed since"):
        final_run.make(job, folder, {}, recheck=changed_meanwhile)
    assert not folder.exists() and not job.folder.exists()
    final_run.make(job, folder, {})
    assert json.loads((folder / "final.lock.json").read_text(encoding="utf-8")) == {"commit": "abc"}


def test_the_note_that_results_were_written_comes_just_before_the_first_of_them(making, monkeypatch):
    results, folder, job = making
    written, write = [], stages.write_whole
    monkeypatch.setattr(stages, "write_whole", lambda path, how: (written.append(path.name), write(path, how)))
    results["overall"] = {"value": float("nan")}  # a fault that must stay repairable
    with pytest.raises(ValueError):
        final_run.make(job, folder, {})
    assert written == []
    results["overall"] = {}
    final_run.make(job, folder, {})
    assert written == [freeze.WRITTEN, *freeze.RESULT_FILES, freeze.LOCK]
    assert (job.folder / freeze.WRITTEN).is_file()


def test_the_start_is_noted_before_a_file_is_opened(monkeypatch, tmp_path):
    seen = {}

    def run(job):  # the first thing that opens a test file
        seen.update(json.loads((job.folder / freeze.STARTED).read_text(encoding="utf-8")))
        raise KeyboardInterrupt

    monkeypatch.setattr(stages, "run", run)
    with pytest.raises(KeyboardInterrupt):
        final_run.make(SimpleNamespace(folder=tmp_path / "marks"), tmp_path / "results", {"some/raw.zip": "abc"})
    assert sorted(seen) == ["commit", "date", "files"] and seen["files"] == {"some/raw.zip": "abc"}
    assert len(seen["commit"]) == 40


def test_the_real_run_looks_at_the_hashes_again(monkeypatch):
    given = {}
    monkeypatch.setattr(freeze, "guard", lambda: None)
    monkeypatch.setattr(final_run, "preflight", lambda files: {})
    monkeypatch.setattr(final_run, "awake", contextlib.nullcontext)
    monkeypatch.setattr(final_run, "make", lambda job, folder, files, recheck=None: given.update(recheck=recheck))
    final_run._final()
    assert given["recheck"] is freeze.check_frozen


def test_a_raw_file_must_have_the_recorded_sha256(monkeypatch, tmp_path):
    model = hashlib.sha256(b"model").hexdigest()
    for name, content in (("data/raw/x.zip", b"essays"), ("var/export/marker.int8.onnx", b"model")):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(final_run, "ROOT", tmp_path)
    monkeypatch.setattr(freeze, "ROOT", tmp_path)
    monkeypatch.setattr(final_run, "FILES", {"x.zip": RemoteFile("", "data/raw/x.zip", None)})
    monkeypatch.setattr(final_run, "_on_battery", lambda: False)
    monkeypatch.setattr(stages, "site_settings", lambda: {"model": {"sha256": model}})
    monkeypatch.setattr(stages, "check_card", lambda gib: None)
    monkeypatch.setattr(stages, "check_llm", lambda: None)
    sums = tmp_path / "data" / "checksums.json"
    sums.write_text(json.dumps({"x.zip": "another"}), encoding="utf-8")
    with pytest.raises(StopRun, match="x.zip"):
        final_run.preflight(("x.zip",))
    sums.write_text(json.dumps({"x.zip": hashlib.sha256(b"essays").hexdigest()}), encoding="utf-8")
    assert final_run.preflight(("x.zip",)) == {"x.zip": hashlib.sha256(b"essays").hexdigest()}


def test_the_model_file_must_be_the_one_the_page_names(monkeypatch):
    monkeypatch.setattr(final_run, "FILES", {})
    monkeypatch.setattr(final_run, "_on_battery", lambda: False)
    monkeypatch.setattr(freeze, "sha256", lambda name: "another")
    with pytest.raises(StopRun, match="marker.int8.onnx"):
        final_run.preflight(())
