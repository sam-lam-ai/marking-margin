"""Stage 8 of the final run: every measure, worked out from the saved marks. The keys are described in
eval/results/README.md.

`build(job)` gives the content of the seven results files and writes nothing, so that all of them are worked out before
any of them can be seen.
"""
import numpy as np
import pandas as pd

from eval import stages
from eval.figures import aligned, counts, decisions, difference, figure, mean, settings_for, text_flags
from eval.freeze import StopRun
from eval.groups import group_rows
from eval.targets import targets
from eval.yardsticks import comparison, school
from marker.config import HANDOVER_SHARE, RESULTS, SKILLS, TEST_TOPICS
from marker.decode import language_scores
from marker.stats import qwk, same, smd, within
from marker.textrules import count_words


# Agreement with the human marks.

def _agreement(human: np.ndarray, ai: np.ndarray, sd: float) -> dict:
    """`sd` is the standard deviation of all human marks in the test set, also for a part of it."""
    if not len(human):
        return {"n": 0}
    return {"n": len(human), "qwk": figure(qwk, human, ai), "same": same(human, ai),
            "within_one": within(human, ai, 1), "smd": figure(lambda h, a: smd(h, a, sd=sd), human, ai)}


def _by_topic(human, ai, topics) -> dict:
    sd = float(human.std())
    return {topic: _agreement(human[topics == topic], ai[topics == topic], sd) for topic in TEST_TOPICS}


def _by_length(words, human, ai) -> list[dict]:
    """The average error in each fifth of the essays, shortest first."""
    fifths = np.array_split(np.argsort(words, kind="stable"), 5)
    return [{"n": len(part), "shortest": int(words[part].min()), "longest": int(words[part].max()),
             "average_error": mean(np.abs(ai[part] - human[part]))} for part in fifths if len(part)]


def _held(human, low, high) -> np.ndarray:
    return (low <= human) & (human <= high)


def _kept(confidence: np.ndarray, share: float) -> np.ndarray:
    """The essays that are left when the least sure `share` goes to the teacher."""
    order = np.argsort(confidence, kind="stable")
    return order[int(len(order) * share + 0.5):]


def _same_gain(human, mark, confidence) -> float:
    kept = _kept(confidence, HANDOVER_SHARE)
    return same(human[kept], mark[kept]) - same(human, mark)


def _curve(human, mark, confidence) -> list[dict]:
    rows = []
    for step in range(11):
        kept = _kept(confidence, step / 20)
        rows.append({"share": step / 20, "essays": len(kept), "same": same(human[kept], mark[kept]),
                     "within_one": within(human[kept], mark[kept], 1), "qwk": qwk(human[kept], mark[kept])})
    return rows


# Fairness.

def _with_hand_over(rows: list[dict], made: pd.DataFrame, held: np.ndarray, groups) -> list[dict]:
    """Add to each group's row how often the ranges hold and how often the essay goes to the teacher."""
    for row in rows:
        if row.get("too_small"):
            continue
        member = np.array([labels.get(row["group"]) == row["value"] for labels in groups])
        for name, values in (("ranges_held", held), ("handed_over", made["hand_over"].to_numpy())):
            found = figure(mean, values[member].astype(float))
            row |= {name: found["value"], f"{name}_low": found["low"], f"{name}_high": found["high"]}
    return rows


# The ASAP 2.0 test set: overall.json, new_topics.json and what comparison.json and fairness.json need of it.

def _asap(job, site: dict, topics: dict) -> dict:
    table = job.essays("asap")
    marks = aligned(job, "site-asap.csv", table)
    flags = text_flags(table, marks["cut"], site["rules"])
    human = table["mark"].to_numpy(dtype=float)
    made = decisions(marks[stages.P].to_numpy(), settings_for(site, {}), flags.teacher.to_numpy())

    every = pd.concat([job.read(f"newtopic-{topic['run']}.csv") for topic in topics.values()
                       if (job.folder / f"newtopic-{topic['run']}.csv").is_file()])
    every = every[every["set"] == "asap"].set_index("id").loc[table["id"]]
    parts = []
    for topic, own in topics.items():
        member = (table["topic"] == topic).to_numpy()
        part = decisions(every[stages.P].to_numpy()[member], settings_for(site, own), flags.teacher.to_numpy()[member])
        parts.append(part.set_index(np.flatnonzero(member)))
    new = pd.concat(parts).sort_index()

    words = np.array([count_words(text) for text in table["text"]])
    return {"table": table, "flags": flags, "human": human, "site": made, "new": new, "words": words,
            "p_new": every[stages.P].to_numpy()}


def _asap_counts(job, asap: dict) -> dict:
    learners = [g.get("english_learner") == "Yes" for g in asap["table"]["groups"]]
    return {**counts(job, "asap", asap["flags"]),
            "would_be_refused_english_learners": int((asap["flags"].refused & np.array(learners)).sum())}


def _overall(job, asap: dict, site: dict) -> dict:
    human, mark = asap["human"], asap["site"]["mark"].to_numpy()
    full = aligned(job, "full-asap.csv", asap["table"])
    full = decisions(full[stages.P].to_numpy(), settings_for(site, {}), asap["flags"].teacher.to_numpy())
    full = full["mark"].to_numpy()
    return {"counts": _asap_counts(job, asap), **_agreement(human, mark, float(human.std())),
            "by_topic": _by_topic(human, mark, asap["table"]["topic"].to_numpy()),
            "by_length": _by_length(asap["words"], human, mark),
            "full_model": {"qwk": qwk(human, full), "eight_bit_minus_full": difference(human, mark, full),
                           "essays_with_another_mark": int((mark != full).sum())}}


def _new_topics(job, asap: dict, site: dict) -> dict:
    human, new, topics = asap["human"], asap["new"], asap["table"]["topic"].to_numpy()
    mark, confidence = new["mark"].to_numpy(), new["confidence"].to_numpy()
    low, high = new["low"].to_numpy(), new["high"].to_numpy()
    held, width = _held(human, low, high), high - low + 1  # the width is the number of marks in the range
    by_topic = _by_topic(human, mark, topics)
    for topic, row in by_topic.items():
        member = topics == topic
        if member.any():
            row |= {"ranges_held": mean(held[member]), "range_width": mean(width[member])}
    below_live = asap["flags"].teacher.to_numpy() | (confidence < site["handover_line"])
    return {"counts": _asap_counts(job, asap), **_agreement(human, mark, float(human.std())), "by_topic": by_topic,
            "by_length": _by_length(asap["words"], human, mark),
            "ranges_held": figure(mean, held.astype(float)), "range_width": mean(width),
            "handed_over": mean(new["hand_over"]), "share_below_live_line": mean(below_live),
            "same_gain": figure(_same_gain, human, mark, confidence),
            "handover_curve": _curve(human, mark, confidence)}


# The ELLIPSE test set: language.json and the six skills by group.

def _language(job, site: dict, topics: dict) -> tuple[dict, dict]:
    table = job.essays("language")
    marks = aligned(job, "site-language.csv", table)
    flags = text_flags(table, marks["cut"], site["rules"])
    model = np.array([language_scores(row, site["stretch"]) for row in marks[stages.RAW_SCORES].to_numpy()])

    scored = []
    for own in topics.values():
        path = job.folder / f"newtopic-{own['run']}.csv"
        if path.is_file():
            part = job.read(path.name)
            part = part[part["set"] == "language"]
            rows = [language_scores(row, own["stretch"]) for row in part[stages.RAW_SCORES].to_numpy()]
            scored.append(pd.DataFrame(rows, index=part["id"], columns=list(SKILLS)))
    left_out = pd.concat(scored).loc[table["id"]].to_numpy()

    averaged = np.array(table["scores"].tolist(), dtype=float)
    ratings = aligned(job, "raters.csv", table)
    first, second = (ratings[[f"r{n}_{skill}" for skill in SKILLS]].to_numpy() for n in (1, 2))
    rated = ~np.isnan(first).any(axis=1)

    def single(one, two, ai):
        a, b = qwk(one, ai), qwk(two, ai)
        return None if a is None or b is None else (a + b) / 2

    def margin(one, two, ai):
        a, b = single(one, two, ai), qwk(one, two)
        return None if a is None or b is None else a - b

    skills, by_group = {}, {}
    for k, skill in enumerate(SKILLS):
        one, two, ai = first[rated, k], second[rated, k], model[rated, k]
        skills[skill] = {
            "with_rater_1": qwk(one, ai), "with_rater_2": qwk(two, ai),
            "with_single_raters": figure(single, one, two, ai), "raters": figure(qwk, one, two),
            "margin": figure(margin, one, two, ai), "with_average_score": figure(qwk, averaged[:, k], model[:, k]),
            "left_out_with_single_raters": figure(single, one, two, left_out[rated, k]),
            "left_out_with_average_score": figure(qwk, averaged[:, k], left_out[:, k])}
        by_group[skill] = group_rows(averaged[:, k], model[:, k], list(table["groups"]))
    numbers = {**counts(job, "language", flags), "with_two_ratings": int(rated.sum()),
              "without_two_ratings": int((~rated).sum())}
    return {"counts": numbers, "skills": skills}, by_group


def _speed(site: dict) -> dict:
    """The trained file's time in Chrome with a visible window, for target 7b."""
    measured = stages.read_json(RESULTS / "browser_speed.json")["trained"]
    [found] = [entry for entry in measured if entry["headed"]]
    if found["model_sha256"] != site["model"]["sha256"]:
        raise StopRun("browser_speed.json was measured on another model file than web/settings.json names")
    return found


def build(job) -> dict:
    site, topics = stages.site_settings(), stages.topic_settings()["topics"]
    speed = _speed(site)
    asap = _asap(job, site, topics)
    groups = list(asap["table"]["groups"])
    human, new = asap["human"], asap["new"]
    new_rows = group_rows(human, new["mark"], groups)
    held = _held(human, new["low"].to_numpy(), new["high"].to_numpy())
    language, language_groups = _language(job, site, topics)
    results = {
        "overall": _overall(job, asap, site),
        "new_topics": _new_topics(job, asap, site),
        "language": language,
        "fairness": {"overall": {"site_model": group_rows(human, asap["site"]["mark"], groups),
                                 "new_topic_marks": _with_hand_over(new_rows, new, held, groups)},
                     "language": language_groups},
        "comparison": comparison(job, asap),
        "school": school(job, site),
    }
    results["targets"] = targets({**results, "speed": speed})
    return results
