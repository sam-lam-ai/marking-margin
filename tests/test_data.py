import io
import json
import random
import subprocess
from collections import Counter

import pandas as pd
import pytest

from marker import data
from marker.config import ROOT

TOPICS = ("Topic A", "Topic B", "Topic C", "Topic D", "Topic E")


def text(seed, count: int = 30) -> str:
    """A made-up essay: two different seeds share no words."""
    rng = random.Random(str(seed))
    return " ".join("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6)) for _ in range(count))


def marked(rows) -> pd.DataFrame:
    """rows of (id, text, topic, mark), in the columns the loaders give."""
    return pd.DataFrame([{"id": i, "text": t, "topic": topic, "mark": mark, "grade": "10", "groups": {"gender": "F"}}
                         for i, t, topic, mark in rows])


def language(rows) -> pd.DataFrame:
    return pd.DataFrame([{"id": i, "text": t, "topic": topic, "scores": (3.0,) * 6, "grade": "11", "groups": {}}
                         for i, t, topic in rows])


@pytest.fixture
def corpus(monkeypatch, tmp_path):
    """Small stand-ins for the three datasets, and a folder for what make_splits writes.

    5,000 newer essays with uneven topic and mark cells, 500 older essays on the same topics, two older essays on a
    topic of their own, one pair of near-copies among the newer, and two PERSUADE essays of its own. PERSUADE also has
    every older essay.
    """
    rng = random.Random(1)
    newer = [(f"n{n:04}", text(f"n{n}"), rng.choices(TOPICS, weights=(5, 4, 3, 2, 1))[0],
              rng.choices(range(1, 7), weights=(2, 5, 6, 4, 1, 1))[0]) for n in range(5000)]
    newer[1] = ("n0001", newer[0][1] + " extra", newer[1][2], newer[1][3])
    older = [("o-exact", text("same"), "Old topic", 3), ("o-near", text("near", 300), "Old topic", 4)]
    persuade = [("p-exact", text("same").upper() + "!", "Old topic", 3),
                ("p-near", text("near", 300).replace(" ", " new ", 3), "Old topic", 4),
                ("p-own", text("own"), "Other topic", 2),
                ("p-other", text("other"), "Other topic", 5)]
    ellipse = [(f"l{n:03}", text(f"l{n}"), f"prompt {n % 12}") for n in range(400)]
    ellipse[1] = ("l001", ellipse[0][1], ellipse[1][2])
    # Older essays on the newer topics too, so that only the kind can keep them out of dev.
    shared = [(f"o{n:04}", text(f"o{n}"), TOPICS[n % 5], 1 + n % 6) for n in range(500)]
    older += shared
    persuade += [(f"p{i[1:]}", t, topic, mark) for i, t, topic, mark in shared]
    monkeypatch.setattr(data, "_asap", lambda: marked(newer + older))
    monkeypatch.setattr(data, "_persuade", lambda: marked(persuade))
    monkeypatch.setattr(data, "_ellipse", lambda: language(ellipse))
    monkeypatch.setattr(data, "SPLITS", tmp_path / "splits.csv")
    monkeypatch.setattr(data, "REPORT", tmp_path / "data_report.json")
    return tmp_path


def splits(folder) -> pd.DataFrame:
    return pd.read_csv(folder / "splits.csv", dtype=str, keep_default_na=False)


def report(folder) -> dict:
    return json.loads((folder / "data_report.json").read_text(encoding="utf-8"))


def test_kind_from_persuade(corpus):
    data.make_splits()
    rows = splits(corpus)
    kind = dict(zip(rows.id, rows.kind))
    assert kind["o-exact"] == kind["o-near"] == "older"
    assert kind["n0002"] == "newer"
    assert sorted(rows.id[rows.kind == "extra"]) == ["p-other", "p-own"]
    assert not {"p-exact", "p-near"} & set(rows.id)
    assert report(corpus)["matches"] == {"exact": 501, "near_copy": 1}


def test_dev_is_newer_only_and_exactly_sized(corpus):
    data.make_splits()
    rows = splits(corpus)
    marked_rows = rows[rows.source != "ellipse"]
    dev = marked_rows[marked_rows.split == "dev"]
    assert len(dev) == 1000
    assert set(dev.kind) == {"newer"}
    assert rows.id.is_unique


def test_dev_keeps_topic_and_mark_shares(corpus):
    data.make_splits()
    essays = data._asap()
    cells = {i: (topic, mark) for i, topic, mark in zip(essays.id, essays.topic, essays.mark)}
    rows = splits(corpus)
    newer = rows[rows.kind == "newer"]
    total = Counter(cells[i] for i in newer.id)
    dev = Counter(cells[i] for i in newer.id[newer.split == "dev"])
    assert all(abs(dev[cell] - 1000 * count / len(newer)) < 1 for cell, count in total.items())


def test_near_copies_go_to_fit(corpus, monkeypatch):
    # With a dev set this large, a pair left to chance would land in dev.
    monkeypatch.setattr(data, "DEV_SIZE", 4900)
    monkeypatch.setattr(data, "LANGUAGE_DEV_SHARE", 0.95)
    data.make_splits()
    rows = splits(corpus)
    split = dict(zip(rows.id, rows.split))
    assert [split[i] for i in ("n0000", "n0001", "l000", "l001")] == ["fit"] * 4
    assert report(corpus)["near_copies"]["training_pairs"] == 1


def test_dev_stops_when_a_cell_has_too_few_essays_without_copies(corpus, monkeypatch):
    monkeypatch.setattr(data, "DEV_SIZE", 5000)
    with pytest.raises(ValueError, match="near-copy"):
        data.make_splits()
    assert not (corpus / "splits.csv").exists()


def test_language_dev_and_folds(corpus):
    data.make_splits()
    rows = splits(corpus)
    ellipse = rows[rows.source == "ellipse"]
    topic = dict(zip(data._ellipse().id, data._ellipse().topic))
    assert (ellipse.split == "dev").sum() == 40
    in_dev = Counter(topic[i] for i in ellipse.id[ellipse.split == "dev"])
    assert all(abs(in_dev[t] - count / 10) < 1 for t, count in Counter(topic.values()).items())
    assert set(ellipse.fold) == set("01234")
    assert set(rows.fold[rows.source != "ellipse"]) == {""}
    folds_of_topic = ellipse.groupby(ellipse.id.map(topic)).fold.nunique()
    assert set(folds_of_topic) == {1}
    sizes = ellipse.fold.value_counts()
    assert sizes.max() - sizes.min() <= 400 / 12


def test_splits_are_not_overwritten(corpus):
    data.make_splits()
    first = (corpus / "splits.csv").read_bytes()
    with pytest.raises(FileExistsError):
        data.make_splits()
    assert (corpus / "splits.csv").read_bytes() == first
    (corpus / "splits.csv").unlink()
    data.make_splits()
    assert (corpus / "splits.csv").read_bytes() == first


def test_loaders_follow_the_splits(corpus):
    data.make_splits()
    without, with_extra = data.load_overall(), data.load_overall(extra=True)
    assert len(without) == 5502
    assert {e.kind for e in without} == {"newer", "older"}
    assert sorted(e.id for e in with_extra if e.kind == "extra") == ["p-other", "p-own"]
    one = next(e for e in without if e.id == "o-exact")
    assert (one.topic, one.mark, one.groups, one.split) == ("Old topic", 3, {"gender": "F"}, "fit")
    assert one.text == text("same")
    first = data.load_language()[0]
    assert (first.id, first.scores, first.fold in range(5)) == ("l000", (3.0,) * 6, True)


def test_groups_keep_the_files_words_and_drop_missing_values():
    table = pd.DataFrame({"ell_status": [" Yes ", None], "gender": ["F", " "], "SES": [None, "x"]})
    columns = {"english_learner": "ell_status", "gender": "gender"}
    assert data._groups(table, columns) == [{"english_learner": "Yes", "gender": "F"}, {}]


@pytest.mark.parametrize("cut_off", [False, True])
def test_persuade_keeps_one_row_per_essay_and_notices_a_cut_off_file(monkeypatch, tmp_path, cut_off):
    header = ["essay_id_comp", "full_text", "holistic_essay_score", "prompt_name", "grade_level",
              *data.ASAP_GROUPS.values(), "essay_word_count"]
    row = lambda i: [i, "words", 3, "Topic", 8, "No", "No", "No", "F", "White", 1]
    train = tmp_path / "train.csv"
    lines = pd.DataFrame([row("a"), row("a"), row("b")], columns=header).to_csv(index=False, lineterminator="\n")
    train.write_text(lines.rstrip("\n")[:-2 if cut_off else None], encoding="utf-8", newline="\n")
    monkeypatch.setattr(data, "VAR", tmp_path)
    monkeypatch.setattr(data, "fetch", lambda key: train)
    monkeypatch.setattr(data, "_zip_csv", lambda key, password, **options: pd.DataFrame([row("c")], columns=header))
    if cut_off:
        with pytest.raises(ValueError, match="middle of a line"):
            data._persuade()
        assert not (tmp_path / "data" / "persuade.csv").exists()
    else:
        assert list(data._persuade().id) == ["a", "b", "c"]
        assert list(data._persuade().id) == ["a", "b", "c"]  # from the slim table


SIX = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]


@pytest.fixture
def raters_file(monkeypatch, tmp_path):
    """A stand-in for the raters' zip: two complete essays, one with a gap, one with a 0, and one held-out essay."""
    pyzipper = pytest.importorskip("pyzipper")
    good = ((1, 2, 3, 4, 5, 1), (2, 3, 4, 5, 1, 2))
    rows = {"train-1": good, "gap": (good[0], (None, 3, 4, 5, 1, 2)), "zero": ((1, 0, 3, 4, 5, 1), good[1]),
            "train-2": good, "held-out": good}
    table = pd.DataFrame([{"text_id_kaggle": i, "Text": "words",
                           **{f"{skill}_{rater}": score
                              for rater, scores in enumerate(given, 1) for skill, score in zip(SIX, scores)}}
                          for i, given in rows.items()])
    buffer = io.StringIO()
    table.to_csv(buffer, index=False)
    archive = tmp_path / "raw_ratings.zip"
    with pyzipper.AESZipFile(archive, "w", encryption=pyzipper.WZ_AES) as out:
        out.setpassword(b"ellipse_raw_data")
        out.writestr("ratings.csv", buffer.getvalue())
    training = ["train-1", "gap", "zero", "train-2", "not-in-the-file"]
    monkeypatch.setattr(data, "fetch", lambda key: archive)
    monkeypatch.setattr(data, "_ellipse", lambda: language([(i, "words", "prompt") for i in training]))


def test_training_ratings_keep_complete_training_essays_only(raters_file):
    two = [(1.0, 2.0, 3.0, 4.0, 5.0, 1.0), (2.0, 3.0, 4.0, 5.0, 1.0, 2.0)]
    assert data.training_ratings() == {"train-1": two, "train-2": two}


def test_essays_without_ratings_are_counted_in_the_report(raters_file, monkeypatch, tmp_path):
    monkeypatch.setattr(data, "REPORT", tmp_path / "data_report.json")
    data.REPORT.write_text('{"sources": {}}', encoding="utf-8")
    data.add_rating_counts()
    assert json.loads(data.REPORT.read_text(encoding="utf-8")) == {
        "sources": {}, "ratings": {"essays_with_two_complete_ratings": 2, "left_out": 3}}


def test_only_the_final_run_names_the_test_files():
    names = ("ASAP_2_Final_github_test", "ELLIPSE_Final_github_test")
    allowed = {"marker/download.py", "eval/final_run.py", "tests/test_data.py"}
    tracked = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split()
    assert "marker/download.py" in tracked
    naming = {f for f in tracked if any(n in (ROOT / f).read_text(encoding="utf-8") for n in names)}
    assert naming <= allowed
    # The short keys that fetch() takes are another way of naming them.
    keys = ("asap/test.zip", "ellipse/test.zip")
    assert {f for f in tracked if any(k in (ROOT / f).read_text(encoding="utf-8") for k in keys)} <= allowed


def test_a_missing_grade_is_counted_as_missing():
    table = pd.DataFrame({"grade": [8.0, None, 10.0, 8.0]})
    assert data._counts(table, ("grade",)) == {"essays": 4, "grade": {"10": 1, "8": 2, "missing": 1}}


def test_no_copy_of_a_language_dev_essay_is_trained_on(corpus, monkeypatch):
    # PERSUADE holds many of ELLIPSE's essays. Here it holds all of them.
    ellipse, persuade = data._ellipse(), data._persuade()
    twins = marked([(f"twin-{i}", t, "Other topic", 3) for i, t in zip(ellipse.id, ellipse.text)])
    monkeypatch.setattr(data, "_persuade", lambda: pd.concat([persuade, twins]))
    data.make_splits()
    rows = splits(corpus)
    language_rows = rows[rows.source == "ellipse"]
    dev = set(language_rows.id[language_rows.split == "dev"])
    kept = set(rows.id[rows.kind == "extra"])
    assert len(dev) == 40
    assert not {f"twin-{i}" for i in dev} & kept
    # l000 and l001 are one text, so the other twins of fit essays all stay.
    assert {f"twin-{i}" for i in set(language_rows.id) - dev} <= kept
    assert report(corpus)["left_out"]["persuade"]["copy_of_a_language_dev_essay"] == 40


def test_an_essay_in_both_asap_and_ellipse_stays_in_fit(corpus, monkeypatch):
    shared = data._asap().text[2]
    ellipse = data._ellipse()
    ellipse.loc[2, "text"] = shared
    monkeypatch.setattr(data, "_ellipse", lambda: ellipse)
    monkeypatch.setattr(data, "DEV_SIZE", 4900)
    monkeypatch.setattr(data, "LANGUAGE_DEV_SHARE", 0.95)
    data.make_splits()
    split = dict(zip(splits(corpus).id, splits(corpus).split))
    assert (split["n0002"], split["l002"]) == ("fit", "fit")
