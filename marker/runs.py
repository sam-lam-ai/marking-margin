"""What a training run is, the log that limits how many there may be, and how a run does on dev.

Nothing here needs torch, so it also runs where only the test packages are installed.
"""
import csv
import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from marker.calibrate import tune_cuts, tune_stretch
from marker.config import MARKS, ROOT, RUN_LIMIT, SEED, SIZE, SKILLS, VAR
from marker.decode import average_mark, language_scores, shown_mark
from marker.stats import qwk

RUNS = VAR / "runs"  # one folder for each run
RUNS_CSV = ROOT / "docs" / "runs.csv"
COLUMNS = ("number", "name", "started", "recipe", "leave_topic", "leave_fold")


@dataclass(frozen=True)
class Recipe:
    size: str = SIZE
    epochs: int = 4
    lr: float = 3e-5  # the encoder's learning rate
    head_lr: float = 3e-4  # the output layers' learning rate
    batch: int = 16  # overall essays in a step
    seed: int = SEED
    standards: Literal["two_outputs", "older_then_newer"] = "two_outputs"
    square: float = 0.5  # weight of the squared error of the average mark
    extra: bool = False  # also train on the PERSUADE essays that are not in ASAP
    teacher: str | None = None  # the name of a finished run

    def __post_init__(self):
        if self.standards not in ("two_outputs", "older_then_newer"):
            raise ValueError(f"unknown standards: {self.standards!r}")

    def changed(self) -> dict:
        """The settings that differ from the defaults, as the logs write them."""
        return {key: value for key, value in asdict(self).items() if value != getattr(Recipe, key)}


class RunLimit(Exception):
    pass


def _say_waiting(path: Path) -> None:
    print(f"waiting: another process holds {path.name}", file=sys.stderr, flush=True)


@contextmanager
def locked(path):
    """Only one process at a time gets past here; the others wait.

    The lock belongs to the operating system, which lets go by itself when a process dies, so none is ever left behind.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:  # closing it lets go of the lock
        if os.name == "nt":
            import msvcrt

            file.seek(0)
            waiting = False
            while True:
                try:
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:  # another process holds it; any other error is a fault and is raised
                    if not waiting:
                        _say_waiting(path)
                        waiting = True
                    time.sleep(0.1)
            try:
                yield
            finally:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                _say_waiting(path)
                fcntl.flock(file, fcntl.LOCK_EX)
            yield


def start_run(name: str, recipe: Recipe, leave_topic: str | None = None, leave_fold: int | None = None) -> None:
    """Add a run to the log. A name that is already there adds nothing, but must come with the same recipe."""
    changed = recipe.changed()
    described = {"recipe": json.dumps(changed), "leave_topic": leave_topic or "",
                 "leave_fold": "" if leave_fold is None else str(leave_fold)}
    with locked(RUNS.parent / "runs.lock"):
        rows = []
        if RUNS_CSV.exists():
            with RUNS_CSV.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        for row in rows:
            if row["name"] == name:
                # The recipe is compared as values, not as text: 0 and 0.0 are the same setting.
                logged = {**row, "recipe": json.loads(row["recipe"])}
                if any(logged[key] != value for key, value in {**described, "recipe": changed}.items()):
                    raise ValueError(f"run {name!r} is in the log with another recipe: give this one a new name")
                return
        lost = {path.parent.name for path in RUNS.glob("*/recipe.json")} - {row["name"] for row in rows} - {name}
        if lost:
            raise ValueError(f"{RUNS_CSV.name} has lost the lines of {sorted(lost)}: put them back first")
        if len(rows) >= RUN_LIMIT:
            raise RunLimit(f"all {RUN_LIMIT} training runs are used")
        RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
        new_file = not RUNS_CSV.exists() or not RUNS_CSV.stat().st_size
        with RUNS_CSV.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
            if new_file:
                writer.writeheader()
            writer.writerow({"number": len(rows) + 1, "name": name,
                             "started": datetime.now().astimezone().isoformat(timespec="minutes"), **described})


# The dev score.

@dataclass(frozen=True)
class DevScore:
    overall: float  # qwk of the shown marks
    by_topic: dict[str, float]
    language: dict[str, float]  # qwk of the half-step scores, for each skill


def halves(cells: list) -> np.ndarray:
    """True for the essays of the first half. The essays of each cell are dealt out to the two halves in turn."""
    rng = np.random.default_rng(SEED)
    first, turn = np.zeros(len(cells), dtype=bool), 0
    for cell in sorted(set(cells)):
        for i in rng.permutation([i for i, c in enumerate(cells) if c == cell]):
            first[i] = turn % 2 == 0
            turn += 1
    return first


def dev_file(name: str, file: str) -> pd.DataFrame:
    # Sorted by id, so that the halves depend on the essays and not on the order of the rows.
    table = pd.read_csv(RUNS / name / file, dtype={"id": str, "topic": str}, encoding="utf-8")
    return table.sort_values("id", ignore_index=True)


def dev_score(name: str) -> DevScore:
    """Cross-fitted: cut-offs and stretch set on one half of dev are scored on the other half, and the other way round.

    So no essay is scored with a setting that it helped to choose.
    """
    marks = dev_file(name, "dev_overall.csv")
    p = marks[[f"p{mark}" for mark in MARKS]].to_numpy()
    averages = np.array([average_mark(row) for row in p])
    human, topics = marks["mark"].to_numpy(), marks["topic"].to_numpy()
    first = halves(list(zip(topics, human)))
    shown, overall = np.zeros(len(marks), dtype=int), []
    for tune, judge in ((first, ~first), (~first, first)):
        cuts = tune_cuts(averages[tune], human[tune])
        shown[judge] = [shown_mark(row, cuts) for row in p[judge]]
        overall.append(qwk(human[judge], shown[judge]))
    by_topic = {topic: qwk(human[topics == topic], shown[topics == topic]) for topic in sorted(set(topics))}

    table = dev_file(name, "dev_language.csv")
    raw = table[[f"raw_{skill}" for skill in SKILLS]].to_numpy()
    human = table[[f"human_{skill}" for skill in SKILLS]].to_numpy()
    first = halves(list(table["topic"]))
    language = {skill: [] for skill in SKILLS}
    for tune, judge in ((first, ~first), (~first, first)):
        stretch = [tune_stretch(raw[tune, k], human[tune, k]) for k in range(len(SKILLS))]
        scores = np.array([language_scores(row, stretch) for row in raw[judge]])
        for k, skill in enumerate(SKILLS):
            language[skill].append(qwk(human[judge, k], scores[:, k]))

    return DevScore(float(np.mean(overall)), by_topic, {skill: float(np.mean(v)) for skill, v in language.items()})
