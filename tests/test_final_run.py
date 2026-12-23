"""The one-run guard, the freeze, and the stages with made-up essays and stand-in models. No locked file is read."""
import json
import random
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from eval import figures, final_run, freeze, measures, stages
from eval.freeze import StopRun
from marker.config import TEST_TOPICS
from marker.data import Essay, LanguageEssay
from marker.llm import LlmMark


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


def test_no_new_freeze_once_a_run_has_started(project):
    put(project, "var/final/open.json", "{}")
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
    assert "a wrong column name" in (project / "docs" / "decisions.md").read_text(encoding="utf-8")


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


# The stages, with made-up essays.

def text(seed: str, words: int = 60) -> str:
    """Made-up words among common English ones, so that the refusal rules let it through."""
    rng = random.Random(seed)
    made_up = lambda: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6))
    return " ".join(made_up() if n % 2 else rng.choice(("the", "and", "of", "to", "in", "is")) for n in range(words))


def probabilities(essay: str) -> np.ndarray:
    rng = np.random.default_rng(list(essay.encode()[:40]))
    return rng.dirichlet(np.ones(6))


def outputs(texts):
    return (np.array([probabilities(t) for t in texts]).reshape(len(texts), 6),
            np.array([np.random.default_rng(len(t)).uniform(1, 5, 6) for t in texts]).reshape(len(texts), 6),
            np.zeros(len(texts), dtype=bool))


TRAINING = [Essay(f"t{n}", text(f"train{n}", 40 + n % 50), TEST_TOPICS[n % 5], "newer", 1 + n % 6, {},
                  "dev" if n % 3 == 0 else "fit") for n in range(300)]
TRAINING_LANGUAGE = [LanguageEssay(f"tl{n}", text(f"trainl{n}"), f"prompt {n % 5}", (3.0,) * 6, {}, "fit", n % 5)
                     for n in range(20)]


def tables() -> dict:
    asap = pd.DataFrame([{"id": f"a{n}", "text": text(f"asap{n}", 55 + n % 60), "topic": TEST_TOPICS[n % 5],
                          "mark": 1 + n % 6, "groups": {"english_learner": "Yes" if n % 4 == 0 else "No"}}
                         for n in range(120)])
    asap.loc[7, "text"] = TRAINING[1].text  # a copy of a fit essay
    asap.loc[8, "text"] = TRAINING[3].text  # a copy of a dev essay
    language = pd.DataFrame([{"id": f"l{n}", "text": text(f"lang{n}"), "topic": f"prompt {n % 6}",  # 5: in no fold
                              "scores": tuple(1.0 + (n + k) % 5 for k in range(6)), "groups": {"gender": "F"}}
                             for n in range(30)])
    csee = pd.DataFrame([{"id": f"c{n}", "text": text(f"csee{n}"), "topic": str(n % 2), "teacher": float(n % 21)}
                         for n in range(100)])
    return {"asap": asap, "language": language, "csee": csee}


def ratings(ids, left_out=None):
    return {i: [tuple(1.0 + (n + k) % 5 for k in range(6)), tuple(1.0 + (n + k // 2) % 5 for k in range(6))]
            for n, i in enumerate(ids) if i != "l4"}


@pytest.fixture
def job(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(stages, "load_overall", lambda extra=False: TRAINING)
    monkeypatch.setattr(stages, "load_language", lambda: TRAINING_LANGUAGE)
    monkeypatch.setattr(stages, "_mark_site", lambda texts: (calls.append("site"), outputs(texts))[1])
    monkeypatch.setattr(stages, "_mark_run", lambda run, texts: (calls.append(run), outputs(texts))[1])

    def mark_llm(texts, prompt, path):
        calls.append("llm")
        return {i: LlmMark(3, tuple(probabilities(t))) for i, t in texts.items()}

    monkeypatch.setattr(stages, "_mark_llm", mark_llm)
    monkeypatch.setattr(stages, "_check_llm", lambda: None)
    monkeypatch.setattr(stages, "_check_card", lambda gib: None)
    source = stages.Source(tables=tables, ratings=ratings, learned_from=("fit", "dev"), llm_size=40)
    return SimpleNamespace(job=stages.Job(tmp_path / "marks", source), calls=calls, folder=tmp_path / "marks")


def test_near_copies_are_left_out_and_counted(job):
    stages.run(job.job)
    opened = json.loads((job.folder / "open.json").read_text(encoding="utf-8"))
    assert opened["asap"]["counts"] == {"essays": 120, "no_text": 0, "no_mark": 0, "near_copies": 2, "scored": 118}
    assert not {"a7", "a8"} & set(opened["asap"]["ids"])
    assert "a7" not in set(pd.read_csv(job.folder / "site-asap.csv").id)


def test_unknown_topic_stops_before_anything_is_marked(job):
    wrong = tables()
    wrong["asap"].loc[[0, 1], "topic"] = "Another topic"
    job.job.source = stages.Source(lambda: wrong, ratings, ("fit", "dev"), 40)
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
    for line in lines:
        assert re.fullmatch(r"[a-z0-9 \-]+: (already done|\d+ essays, \d+ s)", line), line


def test_seven_results_files(job):
    stages.run(job.job)
    results = measures.build(job.job)
    assert list(results) == ["overall", "new_topics", "language", "fairness", "comparison", "school", "targets"]
    json.dumps(results, allow_nan=False)
    assert results["overall"]["counts"]["scored"] == 118
    assert results["language"]["counts"]["without_two_ratings"] == 1
    assert [p["share"] for p in results["new_topics"]["handover_curve"]] == [n / 20 for n in range(11)]
    assert results["comparison"]["essays"] == 40
    # "prompt 5" is in no fold, so its essays go to the first model.
    first = pd.read_csv(job.folder / "newtopic-nt1-cars.csv")
    assert {f"l{n}" for n in range(5, 30, 6)} <= set(first.id[first["set"] == "language"])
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

    monkeypatch.setattr(final_run, "_zip_csv", read)
    final_run.main(["--columns"])
    assert capsys.readouterr().out == "ASAP 2.0 test: essay_id, full_text\nELLIPSE test: essay_id, full_text\n"
    assert asked == [{"nrows": 0}, {"nrows": 0}]
