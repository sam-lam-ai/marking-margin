"""The essay datasets: loading them, telling older essays from newer ones, and the locked splits.

`python -m marker.data` writes data/splits.csv (ids only, once) and data/data_report.json.
The two test sets are not read here. They are opened only by the final run.
"""
import json
import os
import random
import zipfile
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from marker.config import DEV_SIZE, MARKS, ROOT, SEED, SIZE, SKILLS, VAR
from marker.download import fetch
from marker.nearcopies import near_copies, normalise

SPLITS = ROOT / "data" / "splits.csv"
REPORT = ROOT / "data" / "data_report.json"
FOLDS = 5
LANGUAGE_DEV_SHARE = 0.10
LAST_COLUMN = "essay_word_count"  # the last column of PERSUADE's files
# Group key: the column that holds it.
ASAP_GROUPS = {"english_learner": "ell_status", "low_income": "economically_disadvantaged",
               "disability": "student_disability_status", "gender": "gender", "ethnicity": "race_ethnicity"}
ELLIPSE_GROUPS = {"low_income": "SES", "gender": "gender", "ethnicity": "race_ethnicity"}


@dataclass(frozen=True)
class Essay:
    id: str
    text: str
    topic: str
    kind: Literal["newer", "older", "extra"]
    mark: int
    groups: dict[str, str]
    split: Literal["fit", "dev"]


@dataclass(frozen=True)
class LanguageEssay:
    id: str
    text: str
    topic: str
    scores: tuple[float, ...]  # in the order of config.SKILLS
    groups: dict[str, str]
    split: Literal["fit", "dev"]
    fold: int


# Reading the files. Each table has the columns id, text, topic, grade, groups, and mark or scores.

def _groups(table: pd.DataFrame, columns: dict[str, str]) -> list[dict[str, str]]:
    """The file's own words for each essay's groups. A missing value leaves the key out."""
    rows = zip(*(table[column] for column in columns.values()))
    return [{key: str(value).strip() for key, value in zip(columns, row) if pd.notna(value) and str(value).strip()}
            for row in rows]


def marked_table(table: pd.DataFrame, id_column: str, mark_column: str, grade_column: str,
            group_columns: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({"id": table[id_column], "text": table["full_text"], "topic": table["prompt_name"],
                         "mark": pd.to_numeric(table[mark_column], errors="coerce"),
                         "grade": table[grade_column], "groups": _groups(table, group_columns)})


def zip_csv(key: str, password: bytes | None = None, **options) -> pd.DataFrame:
    """The one CSV file inside a downloaded zip, read in memory."""
    if password is None:
        opened = zipfile.ZipFile(fetch(key))
    else:
        import pyzipper  # only the encrypted zips need it, so the other loaders work without it

        opened = pyzipper.AESZipFile(fetch(key))
        opened.setpassword(password)
    with opened as archive:
        [name] = [n for n in archive.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
        with archive.open(name) as member:
            return pd.read_csv(member, **options)


def _asap() -> pd.DataFrame:
    """ASAP 2.0's training split."""
    return marked_table(zip_csv("asap/train.zip", dtype={"essay_id": str}), "essay_id", "score", "grade_level",
                   ASAP_GROUPS)


def _persuade() -> pd.DataFrame:
    """Every PERSUADE 2.0 essay, from its training file and its test zip.

    The files hold one row for each part of an essay, so the first read takes a while. A slim table with one row for
    each essay is kept under var/.
    """
    cache = VAR / "data" / "persuade.csv"
    if not cache.is_file():
        columns = ["essay_id_comp", "full_text", "holistic_essay_score", "prompt_name", "grade_level",
                   *ASAP_GROUPS.values()]
        options = {"usecols": [*columns, LAST_COLUMN], "dtype": {"essay_id_comp": str}}
        train = fetch("persuade/train.csv")
        slim = []
        for chunk in pd.read_csv(train, chunksize=20_000, **options):
            slim.append(chunk.drop_duplicates("essay_id_comp"))
        # The address announces no size, so make sure the file did not stop in the middle of its last line.
        if pd.isna(chunk[LAST_COLUMN].iloc[-1]):
            raise ValueError(f"{train.name} ends in the middle of a line: delete it and download it again")
        test = zip_csv("persuade/test.zip", b"persuade_test", **options)
        essays = pd.concat([*slim, test])[columns]
        essays = essays.drop_duplicates("essay_id_comp")
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_suffix(".part")
        essays.to_csv(partial, index=False, encoding="utf-8")
        os.replace(partial, cache)
    table = pd.read_csv(cache, dtype={"essay_id_comp": str}, encoding="utf-8")
    return marked_table(table, "essay_id_comp", "holistic_essay_score", "grade_level", ASAP_GROUPS)


def _ellipse() -> pd.DataFrame:
    """ELLIPSE's training file."""
    return language_table(pd.read_csv(fetch("ellipse/train.csv"), dtype={"text_id_kaggle": str}, encoding="utf-8"))


def language_table(table: pd.DataFrame) -> pd.DataFrame:
    """A table in the columns of ELLIPSE's files."""
    return pd.DataFrame({"id": table["text_id_kaggle"], "text": table["full_text"], "topic": table["prompt"],
                         "scores": list(zip(*(table[skill.capitalize()].astype(float) for skill in SKILLS))),
                         "grade": table["grade"], "groups": _groups(table, ELLIPSE_GROUPS)})


def same_topic(topic: str) -> str:
    """A topic's name, without the capitals and outer spaces that files may differ in.

    A blank one is read as a number (NaN); it becomes "nan", a topic that no training essay has.
    """
    return str(topic).strip().lower()


# Splitting.

def usable(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """The essays that can be used, and how many were left out for each reason."""
    no_text = table["text"].fillna("").str.strip() == ""
    if "mark" in table:
        bad_mark = ~table["mark"].isin(MARKS) & ~no_text
    else:
        bad_mark = table["scores"].map(lambda scores: any(pd.isna(s) for s in scores)) & ~no_text
    return table[~no_text & ~bad_mark], {"no_text": int(no_text.sum()), "no_mark": int(bad_mark.sum())}


def draw_in_proportion(cells: dict[str, object], size: int, eligible: set[str]) -> set[str]:
    """`size` ids for dev: each cell gives its share of all essays (largest remainders), drawn from its eligible ones."""
    counts = Counter(cells.values())
    quota = {cell: size * count // len(cells) for cell, count in counts.items()}
    by_remainder = sorted(counts, key=lambda cell: (-(size * counts[cell] % len(cells)), cell))
    for cell in by_remainder[:size - sum(quota.values())]:
        quota[cell] += 1

    pools = {cell: [] for cell in counts}
    for essay_id in sorted(eligible):
        pools[cells[essay_id]].append(essay_id)
    rng, dev = random.Random(SEED), set()
    for cell in sorted(counts):
        if len(pools[cell]) < quota[cell]:
            raise ValueError(f"{cell}: {len(pools[cell])} essays without a near-copy, but dev needs {quota[cell]}")
        dev.update(rng.sample(pools[cell], quota[cell]))
    return dev


def _topic_folds(topics: list[str]) -> dict[str, int]:
    """A fold for each topic: the largest topics first, each into the fold with the fewest essays so far."""
    counts = Counter(topics)
    sizes, folds = [0] * FOLDS, {}
    for topic in sorted(counts, key=lambda t: (-counts[t], t)):
        folds[topic] = sizes.index(min(sizes))
        sizes[folds[topic]] += counts[topic]
    return folds


def _match(asap: dict[str, str], persuade: dict[str, str]) -> tuple[set[str], set[str], set[str]]:
    """ASAP ids matched exactly, ASAP ids matched only as near-copies, and the PERSUADE ids that match any."""
    asap_plain = {i: normalise(t) for i, t in asap.items()}
    persuade_plain = {i: normalise(t) for i, t in persuade.items()}
    in_persuade, in_asap = set(persuade_plain.values()), set(asap_plain.values())
    exact = {i for i, t in asap_plain.items() if t in in_persuade}
    pairs = near_copies(asap, persuade)
    near = {a for a, _, _ in pairs} - exact
    matched = {i for i, t in persuade_plain.items() if t in in_asap} | {p for _, p, _ in pairs}
    return exact, near, matched


def _counts(table: pd.DataFrame, columns: tuple[str, ...]) -> dict:
    def values(column: str) -> list[str]:
        # A column with gaps is read as decimals: grade 8 must not turn into "8.0".
        return ["missing" if pd.isna(v) else str(int(v) if isinstance(v, float) else v) for v in table[column]]

    return {"essays": len(table), **{column: dict(sorted(Counter(values(column)).items())) for column in columns}}


def make_splits() -> None:
    """Label every essay, draw dev and the folds, and write data/splits.csv (once) and data/data_report.json."""
    if SPLITS.exists():
        raise FileExistsError(f"{SPLITS.name} exists. The splits are locked: every result rests on them.")
    asap, asap_left_out = usable(_asap())
    persuade, persuade_left_out = usable(_persuade())
    ellipse, ellipse_left_out = usable(_ellipse())

    exact, near, matched = _match(dict(zip(asap.id, asap.text)), dict(zip(persuade.id, persuade.text)))
    asap = asap.assign(kind=["older" if i in exact | near else "newer" for i in asap.id])
    extra = persuade[~persuade.id.isin(matched)].assign(kind="extra")

    # ELLIPSE holds many of PERSUADE's essays, so copies are also looked for between the two training corpora.
    # The two sources' ids are kept apart by a prefix.
    training = {f"asap:{i}": t for i, t in zip(asap.id, asap.text)}
    training |= {f"persuade:{i}": t for i, t in zip(extra.id, extra.text)}
    language_texts = dict(zip(ellipse.id, ellipse.text))
    across = near_copies(language_texts, training)
    in_asap = [(a, b.removeprefix("asap:")) for a, b, _ in across if b.startswith("asap:")]

    language_pairs = near_copies(language_texts)
    language_copied = {name for a, b, _ in language_pairs for name in (a, b)} | {a for a, _ in in_asap}
    topics = dict(zip(ellipse.id, ellipse.topic))
    language_dev = draw_in_proportion(topics, round(LANGUAGE_DEV_SHARE * len(topics)), set(topics) - language_copied)

    # A PERSUADE essay that is also an ELLIPSE dev essay must not be trained on.
    twins = {b.removeprefix("persuade:") for a, b, _ in across if a in language_dev and b.startswith("persuade:")}
    extra = extra[~extra.id.isin(twins)]
    persuade_left_out["copy_of_a_language_dev_essay"] = len(twins)
    for i in twins:
        del training[f"persuade:{i}"]

    pairs = near_copies(training)
    copied = {name for a, b, _ in pairs for name in (a, b)}
    newer = asap[asap.kind == "newer"]
    cells = {i: (topic, int(mark)) for i, topic, mark in zip(newer.id, newer.topic, newer["mark"])}
    held_in_fit = {i for i in cells if f"asap:{i}" in copied} | ({b for _, b in in_asap} & set(cells))
    dev = draw_in_proportion(cells, DEV_SIZE, set(cells) - held_in_fit)

    folds = _topic_folds(list(topics.values()))
    fold = {i: folds[topic] for i, topic in topics.items()}

    rows = [("asap", i, kind, "dev" if i in dev else "fit", "") for i, kind in zip(asap.id, asap.kind)]
    rows += [("persuade", i, "extra", "fit", "") for i in extra.id]
    rows += [("ellipse", i, "", "dev" if i in language_dev else "fit", fold[i]) for i in ellipse.id]
    table = pd.DataFrame(sorted(rows), columns=["source", "id", "kind", "split", "fold"])
    if table.duplicated(["source", "id"]).any():
        raise ValueError("an essay id appears twice in one source")

    marked_columns = ("topic", "grade", "mark")
    in_dev = newer[newer.id.isin(dev)]
    ellipse = ellipse.assign(split=["dev" if i in language_dev else "fit" for i in ellipse.id],
                             fold=[fold[i] for i in ellipse.id])
    report = {
        "sources": {"asap": len(asap), "persuade": len(persuade), "ellipse": len(ellipse)},
        "newer": _counts(newer.assign(mark=newer["mark"].astype(int)), marked_columns),
        "older": _counts(asap[asap.kind == "older"].assign(mark=lambda t: t["mark"].astype(int)), marked_columns),
        "extra": _counts(extra.assign(mark=extra["mark"].astype(int)), marked_columns),
        "matches": {"exact": len(exact), "near_copy": len(near)},
        "near_copies": {
            "training_pairs": len(pairs),
            "training_essays_with_a_copy": len(copied),
            "newer_kept_out_of_dev": len(held_in_fit),
            "ellipse_pairs": len(language_pairs),
            "ellipse_pairs_in_different_folds": sum(fold[a] != fold[b] for a, b, _ in language_pairs),
            "ellipse_essays_also_in_asap": len({a for a, _ in in_asap}),
            "ellipse_essays_also_in_persuade": len({a for a, b, _ in across if b.startswith("persuade:")}),
        },
        "dev": {"essays": len(in_dev),
                "topic_and_mark": {topic: {str(mark): sum(c == (topic, mark) for c in (cells[i] for i in in_dev.id))
                                           for mark in sorted({m for t, m in cells.values() if t == topic})}
                                   for topic in sorted(set(newer.topic))}},
        "ellipse": {"split": dict(sorted(Counter(ellipse.split).items())),
                    "fold": {str(k): v for k, v in sorted(Counter(ellipse.fold).items())},
                    "topics": len(folds)},
        "newer_groups": {key: dict(sorted(Counter(g.get(key, "missing") for g in newer.groups).items()))
                         for key in ASAP_GROUPS},
        "left_out": {"asap": asap_left_out, "persuade": persuade_left_out, "ellipse": ellipse_left_out},
    }
    SPLITS.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SPLITS, index=False, encoding="utf-8", lineterminator="\n")
    _write_report(report)


def _write_report(report: dict) -> None:
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# Loading what the splits say.

def read_splits(source: str) -> dict[str, tuple[str, str, str]]:
    """id -> (kind, split, fold) for one source."""
    table = pd.read_csv(SPLITS, dtype=str, keep_default_na=False, encoding="utf-8")
    table = table[table.source == source]
    return {i: (kind, split, fold) for i, kind, split, fold in zip(table.id, table.kind, table.split, table.fold)}


def load_overall(extra: bool = False) -> list[Essay]:
    """The marked essays of ASAP 2.0's training split and, with `extra`, the PERSUADE essays that are not in it."""
    essays = []
    for source, read in [("asap", _asap)] + ([("persuade", _persuade)] if extra else []):
        listed, table = read_splits(source), read()
        table = table[table.id.isin(listed)]
        if len(table) != len(listed):
            raise ValueError(f"{source}: {len(listed) - len(table)} essays in the splits are not in the data")
        essays += [Essay(i, text, topic, listed[i][0], int(mark), groups, listed[i][1])
                   for i, text, topic, mark, groups in
                   zip(table.id, table.text, table.topic, table["mark"], table.groups)]
    return essays


def load_language() -> list[LanguageEssay]:
    """The essays of ELLIPSE's training file, with their six language scores."""
    listed, table = read_splits("ellipse"), _ellipse()
    table = table[table.id.isin(listed)]
    if len(table) != len(listed):
        raise ValueError(f"ellipse: {len(listed) - len(table)} essays in the splits are not in the data")
    return [LanguageEssay(i, text, topic, scores, groups, listed[i][1], int(listed[i][2]))
            for i, text, topic, scores, groups in
            zip(table.id, table.text, table.topic, table.scores, table.groups)]


def training_ratings(left_out: dict | None = None) -> dict[str, list[tuple[float, ...]]]:
    """Both raters' six scores for the essays of ELLIPSE's training file.

    14 essays are left out because the raters' file has no row for them: their ids consist of digits only, which
    spreadsheet programs rewrite as numbers, the likely cause.
    """
    return ratings_for(set(_ellipse().id), left_out)


def ratings_for(ids: set[str], left_out: dict | None = None) -> dict[str, list[tuple[float, ...]]]:
    """Both raters' six scores for the essays in `ids`.

    A rating below 1, the bottom of the scale, means that no score was given. An essay is left out unless both raters
    scored all six skills. The raters' file also covers the test essays: the rows of essays that are not asked for are
    dropped as soon as they are read, and no text is read.

    `left_out`, if given, receives the number of essays left out for each of the two reasons.
    """
    raters = [[f"{skill.capitalize()}_{rater}" for skill in SKILLS] for rater in (1, 2)]
    table = zip_csv("ellipse/raw_ratings.zip", b"ellipse_raw_data", dtype={"text_id_kaggle": str},
                     usecols=["text_id_kaggle", *raters[0], *raters[1]])
    table = table[table.text_id_kaggle.isin(ids)]
    ratings = {}
    for row in table.to_dict("records"):
        given = [tuple(float(row[column]) for column in columns) for columns in raters]
        if all(score >= 1 for scores in given for score in scores):  # a missing score is not >= 1 either
            ratings[row["text_id_kaggle"]] = given
    if left_out is not None:
        left_out["no_row_in_the_raters_file"] = len(ids - set(table.text_id_kaggle))
        left_out["a_score_not_given"] = len(table) - len(ratings)
    return ratings


def add_rating_counts() -> None:
    """Add to the report how many ELLIPSE training essays have two complete ratings, and how many are left out."""
    kept = len(training_ratings())
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    report["ratings"] = {"essays_with_two_complete_ratings": kept, "left_out": len(_ellipse()) - kept}
    _write_report(report)


# Length in tokens, which decides how much of an essay the model reads (config.MAX_TOKENS).

def add_token_shares() -> None:
    """Add to the report the share of fit essays longer than 1,024 tokens (and, for comparison, than 1,536)."""
    from transformers import AutoTokenizer

    from marker.model import clean_text

    tokenizer = AutoTokenizer.from_pretrained(VAR / "models" / f"ettin-{SIZE}", local_files_only=True)

    def shares(texts: list[str]) -> dict:
        texts = [clean_text(text) for text in texts]  # as the model reads them
        lengths = [len(ids) for start in range(0, len(texts), 1000)
                   for ids in tokenizer(texts[start:start + 1000], verbose=False)["input_ids"]]
        return {"essays": len(lengths), **{f"share_above_{limit}": round(sum(n > limit for n in lengths) / len(lengths), 5)
                                           for limit in (1024, 1536)}}

    overall = load_overall(extra=True)
    fit = [e.text for e in overall if e.split == "fit" and e.kind != "extra"]
    fit += [e.text for e in load_language() if e.split == "fit"]
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    report["tokens"] = {"fit_asap_and_ellipse": shares(fit),
                        "extra": shares([e.text for e in overall if e.kind == "extra"])}
    _write_report(report)


if __name__ == "__main__":
    make_splits()
    add_token_shares()
    add_rating_counts()
