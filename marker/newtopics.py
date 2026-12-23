"""New topics: five more models, each blind to one topic, and the live page's settings made from their marks.

    python -m marker.newtopics look 1 --set square=0    # train the five and show how they do on their topics
    python -m marker.newtopics groups 1                 # the same marks, group of students by group
    python -m marker.newtopics settings 1 r06           # write web/settings.json and eval/newtopic_settings.json

Model i never saw TEST_TOPICS[i] or ELLIPSE fold i. Topic i is judged with model i's cut-offs, made without the dev
essays on topic i, and with a level and line from the other four topics' marks. The models that gave those marks did
train on topic i.
"""
import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime

import numpy as np
import pandas as pd

from eval.groups import group_rows
from marker import runs
from marker.calibrate import handover_line, needed_level, range_level, topic_weights, tune_cuts, tune_stretch
from marker.config import LOOK_LIMIT, MARKS, MAX_TOKENS, ROOT, SKILLS, TEST_TOPICS, VAR
from marker.data import load_language, load_overall
from marker.decode import average_mark, shown_mark
from marker.runs import Recipe
from marker.stats import qwk
from marker.textrules import RULES

SLUGS = dict(zip(TEST_TOPICS, ("cars", "faces", "venus", "mars", "cowboy")))  # short names for the runs
MARKS_DIR = VAR / "newtopics"
LOOKS_CSV = ROOT / "docs" / "looks.csv"
SETTINGS = ROOT / "web" / "settings.json"
TOPIC_SETTINGS = ROOT / "eval" / "newtopic_settings.json"
BANDS = (2.25, 3.25, 3.75)
P = [f"p{mark}" for mark in MARKS]


@dataclass(frozen=True)
class LookReport:
    overall: float  # qwk of all the new-topic marks together
    by_topic: dict[str, float]


class LookLimit(Exception):
    pass


def run_name(number: int, topic: str) -> str:
    return f"nt{number}-{SLUGS[topic]}"


# Looking.

def _looks() -> dict[int, dict]:
    """The looks already taken: number -> its line in the log."""
    if not LOOKS_CSV.exists():
        return {}
    with LOOKS_CSV.open(encoding="utf-8", newline="") as file:
        return {int(row["number"]): row for row in csv.DictReader(file)}


def _line_of(number: int) -> dict:
    line = _looks().get(number)
    if not line:
        raise ValueError(f"look {number} has not been taken")
    return line


def _marks_file(number: int):
    return MARKS_DIR / f"look{number}.csv"


def _read_marks(number: int) -> pd.DataFrame:
    return pd.read_csv(_marks_file(number), dtype={"id": str, "topic": str}, encoding="utf-8")


def own_cuts(run: str, leave_topic: str | None = None) -> tuple[float, ...]:
    """Cut-offs from the run's own dev marks, without the essays on `leave_topic`."""
    table = runs.dev_file(run, "dev_overall.csv")
    table = table[table.topic != leave_topic]
    return tune_cuts([average_mark(p) for p in table[P].to_numpy()], table["mark"])


def _cuts(number: int) -> dict[str, tuple[float, ...]]:
    """For each topic, the cut-offs of the model that left it out."""
    return {topic: own_cuts(run_name(number, topic), topic) for topic in TEST_TOPICS}


def _shown(marks: pd.DataFrame, cuts: dict[str, tuple]) -> np.ndarray:
    """Each essay's shown mark, made with the cut-offs of the model that marked it."""
    return np.array([shown_mark(p, cuts[topic]) for p, topic in zip(marks[P].to_numpy(), marks["topic"])])


def _five_runs(number: int, recipe: Recipe):
    """The name, recipe, left-out topic and fold of each of the five models."""
    for fold, topic in enumerate(TEST_TOPICS):
        # A teacher must not have seen what its student leaves out, so each model has a teacher of its own.
        teacher = recipe.teacher and f"{recipe.teacher}-{SLUGS[topic]}"
        yield run_name(number, topic), replace(recipe, teacher=teacher), topic, fold


def _check_runs(number: int, recipe: Recipe) -> None:
    """Stop before any training, not after four runs, if one of the five was made in another way."""
    for name, own, topic, fold in _five_runs(number, recipe):
        path = runs.RUNS / name / "recipe.json"
        wanted = {**asdict(own), "leave_topic": topic, "leave_fold": fold}
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != wanted:
            raise ValueError(f"run {name!r} was made with another recipe, topic or fold")


def _train_and_mark(number: int, recipe: Recipe) -> pd.DataFrame:
    """Train the five models (finished ones are kept) and mark each topic with the model that never saw it."""
    from marker.train import mark_essays, train  # only this needs torch

    essays = [essay for essay in load_overall() if essay.kind == "newer"]
    tables = []
    for name, own, topic, fold in _five_runs(number, recipe):
        train(name, own, topic, fold)
        tables.append(mark_essays(name, [essay for essay in essays if essay.topic == topic]))
    return pd.concat(tables, ignore_index=True)


def look(number: int, recipe: Recipe) -> LookReport:
    """Look at new-topic results, at most LOOK_LIMIT times.

    Asked again with the same number and recipe, it goes on where it stopped or reports the same figures.
    """
    if not 1 <= number <= LOOK_LIMIT:
        raise LookLimit(f"there are {LOOK_LIMIT} looks, not a look {number}")
    with runs.locked(MARKS_DIR / "looks.lock"):
        looks = _looks()
        line = looks.get(number)
        if line and json.loads(line["recipe"]) != recipe.changed():
            raise ValueError(f"look {number} was taken with another recipe: {line['recipe']}")
        for other, taken in looks.items():
            if other != number and json.loads(taken["recipe"]) == recipe.changed():
                raise ValueError(f"look {other} already has this recipe: a second look at it would show nothing new")
        path = _marks_file(number)
        if not line or not path.exists():
            _check_runs(number, recipe)
            marks = _train_and_mark(number, recipe)
            partial = path.with_suffix(".part")
            marks.to_csv(partial, index=False, encoding="utf-8", lineterminator="\n")
            os.replace(partial, path)
        if not line:
            _log_look(number, recipe)
        line = _looks()[number]
    return LookReport(float(line["overall"]), {topic: float(line[topic]) for topic in TEST_TOPICS})


def _log_look(number: int, recipe: Recipe) -> None:
    marks = _read_marks(number)
    shown, human, topics = _shown(marks, _cuts(number)), marks["mark"].to_numpy(), marks["topic"].to_numpy()
    figures = [qwk(human, shown), *(qwk(human[topics == t], shown[topics == t]) for t in TEST_TOPICS)]
    new_file = not LOOKS_CSV.exists() or not LOOKS_CSV.stat().st_size
    LOOKS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with LOOKS_CSV.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if new_file:
            writer.writerow(["number", "date", "recipe", "overall", *TEST_TOPICS])
        today = datetime.now().astimezone().date().isoformat()
        writer.writerow([number, today, json.dumps(recipe.changed()), *figures])


# Settings.

def _level_and_line(marks: pd.DataFrame, cuts: dict[str, tuple]) -> dict:
    """The range level and the hand-over line that suit these marks, every topic having the same say.

    A cut essay is always handed over, so it counts as the least sure one: its confidence is taken as 0.
    """
    p, shown = marks[P].to_numpy(), _shown(marks, cuts)
    needed = [needed_level(row, int(mark), int(human)) for row, mark, human in zip(p, shown, marks["mark"])]
    cut = marks["cut"].to_numpy() == 1
    confidence = np.where(cut, 0.0, p[np.arange(len(p)), shown - 1])
    weights = topic_weights(marks["topic"])
    line = handover_line(confidence, weights)
    handed_over = weights[cut | (confidence < line)].sum() / weights.sum()  # the share that really goes over
    return {"level": range_level(needed, weights), "handover_line": line, "handed_over": float(handed_over)}


def topic_settings(marks: pd.DataFrame, cuts: dict[str, tuple], topic: str) -> dict:
    """What judges one new topic: its model's cut-offs, and a level and line from the other four topics."""
    return {"cuts": cuts[topic], **_level_and_line(marks[marks["topic"] != topic], cuts)}


def _stretch(language: pd.DataFrame) -> list[list[float]]:
    return [list(tune_stretch(language[f"raw_{skill}"], language[f"human_{skill}"])) for skill in SKILLS]


def live_settings(site_run: str, marks: pd.DataFrame, cuts: dict[str, tuple]) -> dict:
    """What web/settings.json holds. The model's file is filled in when it is exported."""
    found = _level_and_line(marks, cuts)
    return {"model": {"file": "", "bytes": 0, "sha256": ""}, "max_tokens": MAX_TOKENS,
            "cuts": list(own_cuts(site_run)), "level": found["level"], "handover_line": found["handover_line"],
            "stretch": _stretch(runs.dev_file(site_run, "dev_language.csv")), "bands": list(BANDS),
            "rules": dict(RULES)}


def _write_json(path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_settings(number: int, site_run: str) -> None:
    """Write the live page's settings and the five new-topic models' settings, from the marks of one look."""
    recipe = json.loads(_line_of(number)["recipe"])
    described = json.loads((runs.RUNS / site_run / "recipe.json").read_text(encoding="utf-8"))
    if described != {**asdict(Recipe(**recipe)), "leave_topic": None, "leave_fold": None}:
        raise ValueError(f"run {site_run!r} is not the recipe of look {number} trained on all topics")

    marks, cuts, language = _read_marks(number), _cuts(number), load_language()
    topics = {}
    for fold, topic in enumerate(TEST_TOPICS):
        run = run_name(number, topic)
        seen = {essay.id for essay in language if essay.fold != fold}  # the model's stretch leaves its fold out
        dev = runs.dev_file(run, "dev_language.csv")
        topics[topic] = {"run": run, "fold": fold, **topic_settings(marks, cuts, topic),
                         "stretch": _stretch(dev[dev["id"].isin(seen)])}

    live = live_settings(site_run, marks, cuts)
    if SETTINGS.exists():
        live["model"] = json.loads(SETTINGS.read_text(encoding="utf-8"))["model"]
    _write_json(SETTINGS, live)
    _write_json(TOPIC_SETTINGS, {"recipe": recipe, "look": number, "site_run": site_run, "topics": topics,
                                 "live": _level_and_line(marks, cuts)})


def _groups(number: int) -> list[dict]:
    _line_of(number)  # no figure may be seen for a look that the log doesn't show
    marks = _read_marks(number)
    labels = {essay.id: essay.groups for essay in load_overall()}
    return group_rows(marks["mark"], _shown(marks, _cuts(number)), [labels[i] for i in marks["id"]])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="New-topic models and the settings made from them.")
    commands = parser.add_subparsers(dest="command", required=True)
    looking = commands.add_parser("look", help="train the five models and show their new-topic figures")
    looking.add_argument("number", type=int)
    looking.add_argument("--set", nargs="+", action="extend", default=[], metavar="FIELD=VALUE")
    commands.add_parser("groups", help="a look's marks, group by group").add_argument("number", type=int)
    writing = commands.add_parser("settings", help="write both settings files")
    writing.add_argument("number", type=int)
    writing.add_argument("site_run")
    args = parser.parse_args(argv)

    if args.command == "look":
        from marker.train import read_settings  # needs torch

        print(json.dumps(asdict(look(args.number, Recipe(**read_settings(args.set)))), indent=2))
    elif args.command == "groups":
        print(json.dumps(_groups(args.number), indent=2, ensure_ascii=False))
    else:
        write_settings(args.number, args.site_run)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
