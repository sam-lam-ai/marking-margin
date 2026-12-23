"""Stages 1 to 7 of the final run: choose the essays, then let every marker mark them and save what it says.

Each stage saves its file and a repeated command skips it. Nothing here works out a measure, and nothing printed holds a
mark: only counts and times. The files hold ids and numbers, never a text.

Stage 1 also saves a stamp of the code and settings that the marks are made from: after a change to any of them the
saved marks are not used again.

A stage's marks are a table with the columns id, p1..p6 (mark probabilities), raw_<skill> (before the stretch) and cut.
"""
import hashlib
import json
import math
import os
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from eval import checks
from eval.freeze import StopRun
from marker import llm
from marker.config import LLM_TEST, MARKS, ROOT, SKILLS, TEST_TOPICS, VAR
from marker.data import ASAP_GROUPS, ELLIPSE_GROUPS, Essay, draw_in_proportion, load_language, load_overall, same_topic
from marker.nearcopies import near_copies
from marker.textrules import count_words
from marker.wordcount import known_topics, left_out_marks

SETS = ("asap", "language", "csee")  # the two test sets, and the Chinese students' essays
P = [f"p{mark}" for mark in MARKS]
RAW_SCORES = [f"raw_{skill}" for skill in SKILLS]
MODEL_FILE = VAR / "export" / "marker.int8.onnx"
# What the saved marks are made from.
STAMPED = ("marker/*.py", "eval/stages.py", "eval/checks.py", "eval/final_run.py", "web/settings.json",
           "eval/newtopic_settings.json", "eval/llm_settings.json")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def site_settings() -> dict:
    return read_json(ROOT / "web" / "settings.json")


def topic_settings() -> dict:
    return read_json(ROOT / "eval" / "newtopic_settings.json")


def llm_settings() -> dict:
    return read_json(ROOT / "eval" / "llm_settings.json")


@dataclass(frozen=True)
class Source:
    """Where the essays come from: the locked files in the run, dev essays in the rehearsal."""

    tables: Callable[[], dict]  # set -> a table with id, text, topic, and mark, scores or teacher
    ratings: Callable[[set], dict]  # ids -> {id: [first rater's six scores, second rater's]}
    learned_from: tuple[str, ...]  # the splits that the marker learned from or was tuned on
    llm_size: int = LLM_TEST


def stamp() -> str:
    digest = hashlib.sha256()
    for path in sorted(p for pattern in STAMPED for p in ROOT.glob(pattern)):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


class Job:
    """One folder of saved marks, and the essays they are about."""

    def __init__(self, folder: Path, source: Source):
        self.folder, self.source = folder, source

    @cached_property
    def tables(self) -> dict:
        return self.source.tables()

    @property
    def opened(self) -> dict:
        return read_json(self.folder / "open.json")

    def essays(self, name: str) -> pd.DataFrame:
        """The essays of a set that stage 1 kept, in the order of their saved ids."""
        return self.tables[name].set_index("id").loc[self.opened[name]["ids"]].reset_index()

    def read(self, file: str) -> pd.DataFrame:
        return pd.read_csv(self.folder / file, dtype={"id": str}, encoding="utf-8")


def write_whole(path: Path, write: Callable[[Path], None]) -> None:
    """Under a temporary name first, so that a stop can't leave half a file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    write(partial)
    os.replace(partial, path)


def _stage(job: Job, file: str, rows: int, make: Callable[[], pd.DataFrame]) -> None:
    """Make `file` with `rows` rows, unless it is there already. A file with another number of rows is made again."""
    path, name = job.folder / file, Path(file).stem
    if path.is_file() and len(job.read(file)) == rows:
        print(f"{name}: already done", flush=True)
        return
    began = time.monotonic()
    table = make()
    if len(table) != rows:
        raise StopRun(f"{name}: {len(table)} rows were made, {rows} were expected")
    write_whole(path, lambda partial: table.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n"))
    print(f"{name}: {rows} essays, {time.monotonic() - began:.0f} s", flush=True)


# Stage 1: open the files and choose the essays.

def _no_fold_count(topics) -> int:
    known = {same_topic(essay.topic) for essay in load_language()}
    return sum(same_topic(topic) not in known for topic in topics)


def _training_texts(learned_from: tuple[str, ...]) -> dict[str, str]:
    """Every essay the recipe could have learned from or been tuned on."""
    extra = topic_settings()["recipe"].get("extra", False)
    texts = {f"asap:{e.id}": e.text for e in load_overall(extra) if e.split in learned_from}
    return texts | {f"ellipse:{e.id}": e.text for e in load_language() if e.split in learned_from}


def open_stage(job: Job) -> None:
    path = job.folder / "open.json"
    if path.is_file():
        print("open: already done", flush=True)
        return
    began, tables = time.monotonic(), job.tables
    kept = {name: checks.USABLE[name](tables[name]) for name in SETS}
    unknown = Counter(t for t in kept["asap"][0]["topic"] if t not in TEST_TOPICS)
    if unknown:
        listed = ", ".join(f"'{topic}' ({count} essays)" for topic, count in sorted(unknown.items(), key=str))
        raise StopRun(f"ASAP 2.0 has essays on a topic without a new-topic model: {listed}")
    for name in SETS:
        checks.left_out_limit(name, len(tables[name]), kept[name][1])
    labelled = {"asap": (ASAP_GROUPS, load_overall()), "language": (ELLIPSE_GROUPS, load_language())}
    without = {name: checks.labels(name, kept[name][0]["groups"], keys, [e.groups for e in essays])
               for name, (keys, essays) in labelled.items()}

    training, opened = _training_texts(job.source.learned_from), {"stamp": stamp()}
    for name in SETS:
        table, left_out = kept[name]
        twice = int(table["id"].duplicated().sum())
        if twice:
            raise StopRun(f"{name}: {twice} ids appear twice")
        copies = set()
        if name != "csee":  # never trained on, so it has no copies to leave out
            copies = {a for a, _, _ in near_copies(dict(zip(table["id"], table["text"])), training)}
        ids = sorted(set(table["id"]) - copies)
        counts = {"essays": len(tables[name]), **left_out, "near_copies": len(copies), "scored": len(ids)}
        if name in without:
            counts["without_label"] = without[name]
        opened[name] = {"ids": ids, "counts": counts}

    ids = opened["language"]["ids"]
    checks.ratings(ids, job.source.ratings(set(ids)))  # here, and not after an hour of marking
    topics = tables["language"].set_index("id").loc[ids, "topic"]
    opened["language"]["counts"]["topic_in_no_fold"] = no_fold = _no_fold_count(topics)
    write_whole(path, lambda partial: partial.write_text(json.dumps(opened), encoding="utf-8"))
    print(f"language: {no_fold} essays on a topic in no fold", flush=True)
    total = sum(len(opened[name]["ids"]) for name in SETS)
    print(f"open: {total} essays, {time.monotonic() - began:.0f} s", flush=True)


# Stages 2 to 4: the small models.

def _mark_site(texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 8-bit file, the one that visitors run."""
    from marker.infer import raw_many  # needs onnxruntime

    size = read_json(VAR / "runs" / topic_settings()["site_run"] / "recipe.json")["size"]
    marks = raw_many(MODEL_FILE, VAR / "models" / f"ettin-{size}", texts)
    return (np.array([m.probs for m in marks]), np.array([m.language for m in marks]),
            np.array([m.cut for m in marks]))


def _mark_run(run: str, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A trained model in full precision, on the graphics card."""
    from marker.train import mark_texts  # needs torch

    return mark_texts(run, texts)


def check_card(gib: float) -> None:
    """Stop unless a graphics card with this much free memory is there."""
    answer = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True)
    if answer.returncode or int(answer.stdout.split()[0]) < gib * 1000:
        raise StopRun(f"less than {gib} GB of graphics memory is free: something else is using the card. "
                      "Wait, then run the same command again.")


def _marks(table: pd.DataFrame, outputs: tuple) -> pd.DataFrame:
    probs, raw, cut = outputs
    return pd.DataFrame({"id": table["id"].to_numpy(), **dict(zip(P, np.asarray(probs).T)),
                         **dict(zip(RAW_SCORES, np.asarray(raw).T)), "cut": np.asarray(cut).astype(int)})


def site_stage(job: Job) -> None:
    for name in SETS:
        table = job.essays(name)
        _stage(job, f"site-{name}.csv", len(table), lambda: _marks(table, _mark_site(list(table["text"]))))


def full_stage(job: Job) -> None:
    run = topic_settings()["site_run"]
    for name in ("asap", "language"):
        table = job.essays(name)

        def make():
            check_card(4)
            return _marks(table, _mark_run(run, list(table["text"])))

        _stage(job, f"full-{name}.csv", len(table), make)


def new_topic_essays(job: Job) -> dict[str, dict[str, pd.DataFrame]]:
    """topic -> the essays of each test set that the model without that topic marks.

    ELLIPSE essays go to the model that left out their topic's fold. A topic that is in no fold goes to the first model.
    """
    topics = topic_settings()["topics"]
    by_fold = {settings["fold"]: topic for topic, settings in topics.items()}
    fold_of = {same_topic(essay.topic): essay.fold for essay in load_language()}
    asap, language = job.essays("asap"), job.essays("language")
    owner = language["topic"].map(same_topic).map(lambda t: by_fold[fold_of[t]] if t in fold_of else TEST_TOPICS[0])
    return {topic: {"asap": asap[asap["topic"] == topic], "language": language[owner == topic]}
            for topic in TEST_TOPICS}


def new_topic_stage(job: Job) -> None:
    """One file for each of the five models, so that a stop costs at most one of them."""
    runs = topic_settings()["topics"]
    for topic, sets in new_topic_essays(job).items():
        run = runs[topic]["run"]
        rows = sum(len(table) for table in sets.values())
        if not rows:
            continue

        def make():
            check_card(4)
            table = pd.concat([part.assign(set=name)[["set", "id", "text"]] for name, part in sets.items()])
            marks = _marks(table, _mark_run(run, list(table["text"])))
            marks.insert(0, "set", table["set"].to_numpy())
            return marks

        _stage(job, f"newtopic-{run}.csv", rows, make)


# Stage 5: the 8B model.

def check_llm() -> None:
    """The very model and the very example essays that were settled on dev."""
    settings = llm_settings()
    if llm.server_info()["digest"] != settings["digest"]:
        raise StopRun(f"Ollama's {llm.MODEL} is not the model recorded in eval/llm_settings.json (another digest)")
    if [e.id for e in llm.examples()] != settings["example_ids"]:
        raise StopRun("the 8B model's example essays are not the ones recorded in eval/llm_settings.json")


def _mark_llm(texts: dict[str, str], prompt: str, path: Path) -> dict:
    return llm.mark_all(texts, prompt, path)


def llm_stage(job: Job) -> None:
    """600 ASAP 2.0 test essays, drawn at random within topic and mark."""
    table = job.essays("asap")
    cells = {i: (topic, int(mark)) for i, topic, mark in zip(table["id"], table["topic"], table["mark"])}
    size = min(job.source.llm_size, len(cells))
    drawn = sorted(draw_in_proportion(cells, size, set(cells)))

    def make():
        check_llm()
        check_card(7)
        texts = dict(zip(table["id"], table["text"]))
        marks = _mark_llm({i: texts[i] for i in drawn}, llm_settings()["prompt"], job.folder / "llm.jsonl")
        rows = [{"id": i, "mark": marks[i].mark, **dict(zip(P, marks[i].probs or [math.nan] * len(P)))}
                for i in drawn]
        return pd.DataFrame(rows).astype({"mark": "Int64"})

    _stage(job, "llm.csv", size, make)


# Stage 6: the word-count marker.

def words_stage(job: Job) -> None:
    table = job.essays("asap")

    def make():
        training = load_overall()
        known = known_topics(training)
        words = np.array([count_words(text) for text in table["text"]])
        averages = known["a"] + known["b"] * np.log(np.maximum(words, 1))
        judged = [Essay(i, text, topic, "newer", int(mark), {}, "test")
                  for i, text, topic, mark in zip(table["id"], table["text"], table["topic"], table["mark"])]
        left_out = left_out_marks(training + judged, TEST_TOPICS)
        return pd.DataFrame({"id": table["id"], "known": 1 + np.searchsorted(known["cuts"], averages, side="right"),
                             "left_out": [left_out[i] for i in table["id"]]})

    _stage(job, "words.csv", len(table), make)


# Stage 7: the two human raters.

def raters_stage(job: Job) -> None:
    """One row for each language essay. The scores are empty without two complete ratings."""
    ids = job.opened["language"]["ids"]

    def make():
        ratings = job.source.ratings(set(ids))
        columns = [f"r{rater}_{skill}" for rater in (1, 2) for skill in SKILLS]
        empty = [math.nan] * len(columns)
        rows = [[i, *([*ratings[i][0], *ratings[i][1]] if i in ratings else empty)] for i in ids]
        return pd.DataFrame(rows, columns=["id", *columns])

    _stage(job, "raters.csv", len(ids), make)


def run(job: Job) -> None:
    if (job.folder / "open.json").is_file() and job.opened.get("stamp") != stamp():
        folder = job.folder.relative_to(ROOT) if job.folder.is_relative_to(ROOT) else job.folder
        raise StopRun("the saved marks were made by another version of the code or settings: move "
                      f"{folder.as_posix()} away and run the same command again")
    for stage in (open_stage, site_stage, full_stage, new_topic_stage, llm_stage, words_stage, raters_stage):
        stage(job)
