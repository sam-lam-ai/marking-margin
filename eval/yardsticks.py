"""comparison.json (the yardsticks on the ASAP 2.0 test set) and school.json (the Chinese students' essays)."""
import numpy as np
import pandas as pd

from eval import stages
from eval.figures import aligned, counts, difference, figure, text_flags
from eval.school import school_curve
from marker import llm
from marker.decode import average_mark
from marker.stats import qwk
from marker.textrules import count_words

# Weighted kappa between two human raters of ASAP 2.0, before they settled their differences, as published.
QUOTED_RATERS = {"older": 0.745, "newer": 0.659}


# comparison.json: the yardsticks.

def comparison(job, asap: dict) -> dict:
    human, table = asap["human"], asap["table"]
    words = aligned(job, "words.csv", table)
    known, left_out = words["known"].to_numpy(dtype=float), words["left_out"].to_numpy(dtype=float)

    saved = job.read("llm.csv")
    at = pd.Index(table["id"]).get_indexer(saved["id"])
    answers = [llm.LlmMark(None, ()) if pd.isna(row["mark"]) else
               llm.LlmMark(int(row["mark"]), tuple(row[p] for p in stages.P)) for row in saved.to_dict("records")]
    settings = stages.llm_settings()
    some = human[at]
    markers = {"llm_written": np.array(llm.written(answers, settings["missing"]), dtype=float),
               "llm_adjusted": np.array(llm.adjusted(answers, settings), dtype=float),
               "new_topics": asap["new"]["mark"].to_numpy(dtype=float)[at],
               "site": asap["site"]["mark"].to_numpy(dtype=float)[at],
               "word_count_new_topics": left_out[at], "word_count_known_topics": known[at]}
    figures = {name: figure(qwk, some, marks) for name, marks in markers.items()}
    better = max(("llm_adjusted", "llm_written"),
                 key=lambda name: -2 if figures[name]["value"] is None else figures[name]["value"])
    new = markers["new_topics"]
    differences = {f"new_topics_minus_{name}": difference(some, new, markers[name])
                   for name in ("llm_written", "llm_adjusted", "word_count_new_topics")}
    differences["site_minus_word_count_known_topics"] = difference(human, asap["site"]["mark"].to_numpy(), known)
    return {"essays": len(some), "llm_without_mark": sum(a.mark is None for a in answers),
            "on_the_same_essays": figures, "better": better, "differences": differences,
            "difference_from_better": differences[f"new_topics_minus_{better}"],
            "word_count_on_new_topics": figure(qwk, human, left_out),
            "word_count_on_known_topics": figure(qwk, human, known), "quoted_raters": QUOTED_RATERS}


# school.json: the Chinese students' essays. Totals only.

def _spearman(a, b) -> float | None:
    ranks = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if not all(np.ptp(r) for r in ranks):
        return None
    return float(np.corrcoef(*ranks)[0, 1])


def school(job, site: dict) -> dict:
    table = job.essays("csee")
    marks = aligned(job, "site-csee.csv", table)
    flags = text_flags(table, marks["cut"], site["rules"])
    average = np.array([average_mark(row) for row in marks[stages.P].to_numpy()])
    teacher, topic = table["teacher"].to_numpy(dtype=float), table["topic"].astype(str).to_numpy()
    ranks = {name: {"n": int((topic == name).sum()), **figure(_spearman, average[topic == name],
                                                             teacher[topic == name])}
             for name in sorted(set(topic.tolist()))}
    words = np.array([count_words(text) for text in table["text"]])
    return {"counts": counts(job, "csee", flags), "rank_correlation": ranks,
            "curve": school_curve(average, teacher, words, topic)}
