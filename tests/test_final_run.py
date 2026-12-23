"""The one-run guard, the freeze, and the stages with made-up essays and stand-in models. No locked file is read."""
import json
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from eval import figures, final_run, freeze, measures, stages
from eval.freeze import StopRun
from marker.config import TEST_TOPICS
from tests.madeup import job, ratings, source, tables  # noqa: F401  (job is a fixture)


# The guard.

def put(root, name: str, text: str = "x") -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text, encoding="utf-8")


def git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=root, check=True,
                   capture_output=True)


@pytest.fixture
def project(monkeypatch, tmp_path):
    """A frozen and committed project of placeholder files."""
    root = tmp_path / "project"
    put(root, "eval/newtopic_settings.json",
        json.dumps({"site_run": "r1", "topics": {topic: {"run": f"nt-{n}"} for n, topic in enumerate(TEST_TOPICS)}}))
    monkeypatch.setattr(freeze, "ROOT", root)
    monkeypatch.setattr(freeze, "FREEZE", root / "eval" / "freeze.json")
    for name in freeze.fixed_files():
        if not (root / name).exists():
            put(root, name)
    put(root, "marker/decode.py", "one = 1\n")
    put(root, "eval/measures.py", "two = 2\n")
    put(root, "docs/decisions.md", "# Decisions\n")
    put(root, ".gitignore", "var/\ndata/raw/\n")
    git(root, "init", "-q")
    freeze.freeze()
    git(root, "add", "-A")
    git(root, "commit", "-qm", "frozen")
    return root


def commit(root):
    git(root, "add", "-A")
    git(root, "commit", "-qm", "change")


def test_a_frozen_clean_project_passes(project):
    freeze.guard()


def test_second_run_is_refused(project):
    put(project, "eval/results/final.lock.json", "{}")
    commit(project)
    with pytest.raises(StopRun, match="already"):
        freeze.guard()


@pytest.mark.parametrize("name", ["marker/decode.py", "eval/newtopic_settings.json", "var/export/marker.int8.onnx",
                                  "var/runs/nt-4/model.pt"])
def test_changed_frozen_file_is_refused(project, name):
    put(project, name, (project / name).read_text(encoding="utf-8") + " ")
    if not name.startswith("var/"):
        commit(project)
    with pytest.raises(StopRun, match=re.escape(name)):
        freeze.guard()


def test_a_new_code_file_is_refused_until_it_is_frozen(project):
    put(project, "marker/new.py")
    commit(project)
    with pytest.raises(StopRun, match="marker/new.py"):
        freeze.guard()


def test_dirty_tree_is_refused(project):
    put(project, "notes.txt")
    with pytest.raises(StopRun, match="notes.txt"):
        freeze.guard()


def test_results_without_a_lock_do_not_block_a_resume(project):
    """A stop while the seven files were being written: the same command must be able to write them again."""
    put(project, "eval/results/overall.json", "{}")
    freeze.guard()


@pytest.mark.parametrize("name", ["var/final/started.json", "var/final/open.json", "var/final-old/started.json",
                                  "var/final/"])
def test_no_new_freeze_once_the_test_files_may_have_been_opened(project, name):
    if name.endswith("/"):
        (project / name).mkdir(parents=True)
    else:
        put(project, name, "{}")
    with pytest.raises(StopRun, match="--after-crash"):
        freeze.freeze()


def hashes(root) -> dict:
    return json.loads((root / "eval" / "freeze.json").read_text(encoding="utf-8"))


def test_refreeze_after_crash(project):
    before = hashes(project)
    put(project, "marker/decode.py", "one = 2\n")
    freeze.after_crash("a wrong column name")
    after = hashes(project)
    assert after["code"]["marker/decode.py"] != before["code"]["marker/decode.py"]
    assert after["fixed"] == before["fixed"]
    assert after["after_crash"][0]["reason"] == "a wrong column name"
    assert after["after_crash"][0]["files"] == ["marker/decode.py"]
    written = (project / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "a wrong column name" in written and "no results file existed" in written


@pytest.mark.parametrize("name", ["web/settings.json", "var/runs/r1/model.pt", "data/splits.csv"])
def test_refreeze_never_renews_a_model_or_setting(project, name):
    before = hashes(project)
    put(project, name, "changed")
    with pytest.raises(StopRun, match=re.escape(name)):
        freeze.after_crash("fix")
    assert hashes(project) == before


def test_refreeze_is_refused_once_a_results_file_exists(project):
    put(project, "eval/results/targets.json", "{}")
    with pytest.raises(StopRun, match="targets.json"):
        freeze.after_crash("fix")


@pytest.mark.parametrize("folder", ["var/final", "var/final-old"])
def test_refreeze_is_refused_after_results_were_written_once(project, folder):
    """Also when the results files have been deleted or renamed since."""
    put(project, f"{folder}/results_written", "")
    with pytest.raises(StopRun, match="written once"):
        freeze.after_crash("fix")


# The stages, with made-up essays.

def test_near_copies_are_left_out_and_counted(job):
    stages.run(job.job)
    opened = json.loads((job.folder / "open.json").read_text(encoding="utf-8"))
    counts = opened["asap"]["counts"]
    assert (counts["essays"], counts["near_copies"], counts["scored"]) == (500, 2, 498)
    assert not {"a7", "a8"} & set(opened["asap"]["ids"])
    assert "a7" not in set(pd.read_csv(job.folder / "site-asap.csv").id)


def test_unknown_topic_stops_before_anything_is_marked(job):
    wrong = tables()
    wrong["asap"].loc[[0, 1], "topic"] = "Another topic"
    job.job.source = source(lambda: wrong)
    with pytest.raises(StopRun) as stopped:
        stages.run(job.job)
    assert "'Another topic' (2 essays)" in str(stopped.value)
    assert job.calls == [] and not (job.folder / "open.json").exists()


def test_finished_stages_are_skipped(job):
    stages.run(job.job)
    done = list(job.calls)
    assert done.count("llm") == 1 and len([c for c in done if c.startswith("nt1-")]) == 5
    stages.run(job.job)
    assert job.calls == done
    # A file with a wrong number of rows doesn't count as finished.
    path = job.folder / "site-language.csv"
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    stages.run(job.job)
    assert job.calls == done + ["site"]


def test_a_run_stopped_in_stage_4_resumes_with_the_same_results(job, monkeypatch, tmp_path):
    whole = stages.Job(tmp_path / "whole", job.job.source)
    stages.run(whole)
    expected = measures.build(whole)

    stand_in = stages._mark_run

    def breaks(run, texts):
        if run == "nt1-venus":
            raise KeyboardInterrupt
        return stand_in(run, texts)

    monkeypatch.setattr(stages, "_mark_run", breaks)
    with pytest.raises(KeyboardInterrupt):
        stages.run(job.job)
    monkeypatch.setattr(stages, "_mark_run", stand_in)
    job.calls.clear()
    stages.run(job.job)
    assert "site" not in job.calls and "nt1-cars" not in job.calls and "nt1-venus" in job.calls
    assert measures.build(job.job) == expected


def test_early_stages_print_no_scores(job, capsys):
    stages.run(job.job)
    printed = capsys.readouterr()
    lines = (printed.out + printed.err).splitlines()
    assert lines
    allowed = r"[a-z0-9 \-]+: (already done|\d+ essays, \d+ s)|language: \d+ essays on a topic in no fold"
    for line in lines:
        assert re.fullmatch(allowed, line), line


def test_seven_results_files(job):
    stages.run(job.job)
    results = measures.build(job.job)
    assert list(results) == ["overall", "new_topics", "language", "fairness", "comparison", "school", "targets"]
    json.dumps(results, allow_nan=False)
    assert results["overall"]["counts"]["scored"] == 498
    assert results["language"]["counts"]["without_two_ratings"] == 1
    assert [p["share"] for p in results["new_topics"]["handover_curve"]] == [n / 20 for n in range(11)]
    assert results["comparison"]["essays"] == 200
    # "prompt 5" is in no fold, so its essays go to the first model.
    first = pd.read_csv(job.folder / "newtopic-nt1-cars.csv")
    assert {f"l{n}" for n in range(5, 120, 6)} <= set(first.id[first["set"] == "language"])
    # No essay text reaches a saved file or a result.
    saved = "".join(p.read_text(encoding="utf-8") for p in job.folder.iterdir()) + json.dumps(results)
    assert tables()["asap"].text[0][:40] not in saved


def test_an_essay_with_odd_word_order_counts_as_the_least_sure():
    settings = SimpleNamespace(cuts=(1.5, 2.5, 3.5, 4.5, 5.5), level=0.8, handover_line=0.5)
    sure = [0.0, 0.0, 0.99, 0.01, 0.0, 0.0]
    made = figures.decisions(np.array([sure, sure]), settings, np.array([False, True]))
    assert list(made.confidence) == [0.99, 0.0]
    assert list(made.hand_over) == [False, True]


def test_errors_are_reported_without_their_words(tmp_path, capsys):
    def fail():
        raise ValueError("could not convert 'an essay's words' to a number")

    with pytest.raises(SystemExit) as stopped:
        final_run.quietly(fail, tmp_path)
    assert "ValueError" in str(stopped.value) and "essay's words" not in str(stopped.value)
    assert "essay's words" in (tmp_path / "error.log").read_text(encoding="utf-8")


def test_columns_prints_names_and_nothing_else(monkeypatch, capsys):
    asked = []

    def read(key, password=None, **options):
        asked.append(options)
        return pd.DataFrame(columns=["essay_id", "full_text"])

    monkeypatch.setattr(final_run, "zip_csv", read)
    final_run.main(["--columns"])
    assert capsys.readouterr().out == "ASAP 2.0 test: essay_id, full_text\nELLIPSE test: essay_id, full_text\n"
    assert asked == [{"nrows": 0}, {"nrows": 0}]
