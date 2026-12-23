import csv
import errno
import json
import os
import subprocess
import sys
import threading

import numpy as np
import pandas as pd
import pytest

from marker import runs
from marker.config import ROOT, RUN_LIMIT, SKILLS
from marker.runs import Recipe, RunLimit, dev_score, start_run


@pytest.fixture(autouse=True)
def folders(monkeypatch, tmp_path):
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runs, "RUNS_CSV", tmp_path / "runs.csv")


def logged() -> list[dict]:
    with runs.RUNS_CSV.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_a_run_is_logged_with_its_changed_values_only():
    start_run("r01", Recipe())
    start_run("r02", Recipe(lr=2e-5, extra=True), leave_topic='"A Cowboy, Who Rode"', leave_fold=0)
    first, second = logged()
    assert list(first) == ["number", "name", "started", "recipe", "leave_topic", "leave_fold"]
    assert (first["number"], first["name"], first["leave_topic"], first["leave_fold"]) == ("1", "r01", "", "")
    assert json.loads(first["recipe"]) == {}
    assert json.loads(second["recipe"]) == {"lr": 2e-5, "extra": True}
    assert (second["number"], second["leave_topic"], second["leave_fold"]) == ("2", '"A Cowboy, Who Rode"', "0")


def test_run_limit():
    for number in range(RUN_LIMIT):
        start_run(f"r{number}", Recipe())
    with pytest.raises(RunLimit):
        start_run("one-too-many", Recipe())
    assert len(logged()) == RUN_LIMIT
    start_run("r0", Recipe())  # a run already in the log may still be resumed


def test_same_name_does_not_count_twice():
    start_run("r01", Recipe(epochs=6), leave_fold=2)
    start_run("r01", Recipe(epochs=6), leave_fold=2)
    assert len(logged()) == 1


@pytest.mark.parametrize("change", [dict(recipe=Recipe(epochs=5)), dict(leave_topic="Venus"), dict(leave_fold=1)])
def test_same_name_with_another_recipe_is_refused(change):
    start_run("r01", Recipe())
    with pytest.raises(ValueError):
        start_run("r01", **{"recipe": Recipe(), **change})
    assert len(logged()) == 1


def test_a_misspelt_way_of_using_the_standards_is_refused():
    with pytest.raises(ValueError):
        Recipe(standards="older_then_new")


def write_dev_files(name: str, order_seed: int | None = None) -> None:
    rng = np.random.default_rng(1)
    n = 120
    topics = [("Venus", "Mars", "Cars")[i % 3] for i in range(n)]
    marks = rng.integers(1, 7, n)
    logits = -(np.arange(1, 7) - (marks + rng.normal(0, 0.8, n))[:, None]) ** 2
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    overall = pd.DataFrame({"id": [f"e{i:03d}" for i in range(n)], "topic": topics, "mark": marks,
                            **{f"p{k + 1}": p[:, k] for k in range(6)}, "cut": 0})
    human = rng.integers(2, 11, (n, len(SKILLS))) / 2
    raw = human + rng.normal(0, 0.7, human.shape)
    language = pd.DataFrame({"id": overall.id, "topic": topics,
                             **{f"raw_{skill}": raw[:, k] for k, skill in enumerate(SKILLS)},
                             **{f"human_{skill}": human[:, k] for k, skill in enumerate(SKILLS)}})
    if order_seed is not None:
        overall, language = (table.sample(frac=1, random_state=order_seed) for table in (overall, language))
    folder = runs.RUNS / name
    folder.mkdir(parents=True)
    overall.to_csv(folder / "dev_overall.csv", index=False)
    language.to_csv(folder / "dev_language.csv", index=False)


def test_dev_score_is_cross_fitted(monkeypatch):
    write_dev_files("r01")
    tuned_on, scored = [], []
    real_cuts, real_shown = runs.tune_cuts, runs.shown_mark

    def cuts(averages, human):
        tuned_on.append({round(float(a), 12) for a in averages})
        return real_cuts(averages, human)

    def shown(p, borders):
        scored.append((len(tuned_on) - 1, round(runs.average_mark(p), 12)))
        return real_shown(p, borders)

    monkeypatch.setattr(runs, "tune_cuts", cuts)
    monkeypatch.setattr(runs, "shown_mark", shown)
    score = dev_score("r01")

    assert len(tuned_on) == 2 and not tuned_on[0] & tuned_on[1]
    assert [len(half) for half in tuned_on] == [60, 60]
    assert len(scored) == 120 and len({average for _, average in scored}) == 120  # every essay is scored once
    assert not any(average in tuned_on[half] for half, average in scored)
    assert 0.5 < score.overall < 1
    assert sorted(score.by_topic) == ["Cars", "Mars", "Venus"]
    assert list(score.language) == list(SKILLS)
    assert all(0.3 < value < 1 for value in score.language.values())


def test_language_stretch_never_scores_the_half_it_was_set_on(monkeypatch):
    write_dev_files("r01")
    tuned_on, scored = [], []
    real_stretch, real_scores = runs.tune_stretch, runs.language_scores

    def stretch(raw, human):
        tuned_on.append({float(x) for x in raw})
        return real_stretch(raw, human)

    def scores(raw, values):
        scored.append((len(tuned_on), float(raw[0])))
        return real_scores(raw, values)

    monkeypatch.setattr(runs, "tune_stretch", stretch)
    monkeypatch.setattr(runs, "language_scores", scores)
    dev_score("r01")

    assert len(tuned_on) == 12 and len(scored) == 120
    for calls, first_raw in scored:  # the six stretches just made belong to the other half
        assert calls in (6, 12) and first_raw not in tuned_on[calls - 6]


def test_every_run_is_judged_on_the_same_halves():
    write_dev_files("r01")
    write_dev_files("r02", order_seed=3)
    assert dev_score("r01") == dev_score("r02")


def test_a_log_that_lost_a_run_is_noticed():
    start_run("r01", Recipe())
    (runs.RUNS / "r01").mkdir(parents=True)
    (runs.RUNS / "r01" / "recipe.json").write_text("{}", encoding="utf-8")
    runs.RUNS_CSV.write_text(",".join(runs.COLUMNS) + "\n", encoding="utf-8")  # what `git checkout` leaves
    with pytest.raises(ValueError, match="r01"):
        start_run("r02", Recipe())


def test_a_second_start_waits_for_the_first(tmp_path, capsys):
    """Two starts at the same instant must not both read the log before either has written its line."""
    second = threading.Thread(target=start_run, args=("r01", Recipe()), daemon=True)
    with runs.locked(tmp_path / "runs.lock"):
        second.start()
        second.join(0.5)
        assert second.is_alive() and not runs.RUNS_CSV.exists()
    second.join(10)
    assert capsys.readouterr().err.count("waiting") == 1  # said once, however long the wait
    assert [row["name"] for row in logged()] == ["r01"]


def test_a_killed_process_leaves_no_lock_behind(tmp_path):
    lock = tmp_path / "runs.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; from marker.runs import locked\n"
                               "with locked(sys.argv[1]):\n    print('held', flush=True); time.sleep(60)", str(lock)],
        cwd=ROOT, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "held"
    holder.kill()
    holder.wait()
    start_run("r01", Recipe())
    assert len(logged()) == 1


def test_a_whole_number_is_the_same_setting_as_its_decimal():
    start_run("r01", Recipe(square=0.0))  # as `--set square=0` writes it
    start_run("r01", Recipe(square=0))  # as Python code may
    assert len(logged()) == 1


@pytest.mark.skipif(os.name != "nt", reason="the Windows lock")
def test_a_fault_is_not_taken_for_a_held_lock(monkeypatch, tmp_path):
    import msvcrt

    faults = [OSError(errno.EINVAL, "a real fault")]  # a second call would succeed, so nothing can hang

    def locking(*args):
        if faults:
            raise faults.pop()

    monkeypatch.setattr(msvcrt, "locking", locking)
    with pytest.raises(OSError, match="a real fault"):
        with runs.locked(tmp_path / "a.lock"):
            pass
