"""Stage 1 of the final run: which essays are marked, and the reasons to stop before anything is.

`choose` reads and writes no file. eval/stages.py opens the files and saves what it returns.
"""
from collections import Counter

from eval import checks
from marker.config import TEST_TOPICS
from marker.data import ASAP_GROUPS, ELLIPSE_GROUPS, Essay, LanguageEssay, same_topic
from marker.nearcopies import near_copies

SETS = ("asap", "language", "csee")  # the two test sets, and the Chinese students' essays


def _training_texts(learned_from: tuple[str, ...], recipe: list[Essay],
                    language: list[LanguageEssay]) -> dict[str, str]:
    """Every essay the recipe could have learned from or been tuned on."""
    texts = {f"asap:{e.id}": e.text for e in recipe if e.split in learned_from}
    return texts | {f"ellipse:{e.id}": e.text for e in language if e.split in learned_from}


def _no_fold_count(topics, language: list[LanguageEssay]) -> int:
    known = {same_topic(essay.topic) for essay in language}
    return sum(same_topic(topic) not in known for topic in topics)


def choose(tables: dict, ratings, learned_from: tuple[str, ...], marked: list[Essay], recipe: list[Essay],
           language: list[LanguageEssay]) -> dict:
    """set -> the ids to mark and the counts of what was left out.

    `marked` are the training essays whose group labels the test files must keep to, `recipe` those the marker may have
    learned from, and `ratings` gives the two raters' scores for a set of ids.
    """
    kept = {name: checks.USABLE[name](tables[name]) for name in SETS}
    unknown = Counter(t for t in kept["asap"][0]["topic"] if t not in TEST_TOPICS)
    if unknown:
        listed = ", ".join(f"'{topic}' ({count} essays)" for topic, count in sorted(unknown.items(), key=str))
        raise checks.stop(f"ASAP 2.0 has essays on a topic without a new-topic model: {listed}")
    for name in SETS:
        checks.left_out_limit(name, len(tables[name]), kept[name][1])
    labelled = {"asap": (ASAP_GROUPS, marked), "language": (ELLIPSE_GROUPS, language)}
    without = {name: checks.labels(name, kept[name][0]["groups"], keys, [e.groups for e in essays])
               for name, (keys, essays) in labelled.items()}

    training, chosen = _training_texts(learned_from, recipe, language), {}
    for name in SETS:
        table, left_out = kept[name]
        twice = int(tables[name]["id"].duplicated().sum())  # also among the unusable: the marks are joined on ids
        if twice:
            raise checks.stop(f"{name}: {twice} ids appear twice")
        copies = set()
        if name != "csee":  # never trained on, so it has no copies to leave out
            copies = {a for a, _, _ in near_copies(dict(zip(table["id"], table["text"])), training)}
            checks.near_copy_limit(name, len(tables[name]), len(copies))
        ids = sorted(set(table["id"]) - copies)
        counts = {"essays": len(tables[name]), **left_out, "near_copies": len(copies), "scored": len(ids)}
        if name in without:
            counts["without_label"] = without[name]
        chosen[name] = {"ids": ids, "counts": counts}

    ids = chosen["language"]["ids"]
    checks.ratings(ids, ratings(set(ids)))  # here, and not after an hour of marking
    topics = tables["language"].set_index("id").loc[ids, "topic"]
    chosen["language"]["counts"]["topic_in_no_fold"] = _no_fold_count(topics, language)
    return chosen
