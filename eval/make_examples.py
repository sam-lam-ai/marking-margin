"""Writes web/examples.json: the eight essays that the mark page offers, drawn from dev by a fixed rule.

    python -m eval.make_examples

They are dev essays, so the site's model did not train on them; its cut-offs were tuned on dev. The draw takes the
marks that the run saved for dev (dev_overall.csv). No test file is read.
"""
import json
import random
import sys

import pandas as pd

from marker.config import MARKS, ROOT, SEED, VAR
from marker.data import load_overall
from marker.decode import Settings, decide
from marker.textrules import count_words, odd_order, refusal

RUN = "r06"  # the site's run
MODEL_MARKS = VAR / "runs" / RUN / "dev_overall.csv"
TEXTS = ROOT / "data" / "raw" / "asap" / "train.zip"
OUT = ROOT / "web" / "examples.json"
CREDIT = "ASAP 2.0 (github.com/scrosseye/ASAP_2.0), CC BY 4.0"
HOW_MANY, SHORTEST, LONGEST = 8, 150, 500


def choose(rows: list[dict]) -> list[dict]:
    """Eight rows of 150 to 500 words, shuffled with seed 7: the first two that are handed over, the first one that
    isn't and whose mark is wrong, then the first others. They keep the order of the shuffle.
    """
    pool = sorted((row for row in rows if SHORTEST <= row["words"] <= LONGEST), key=lambda row: row["id"])
    random.Random(SEED).shuffle(pool)
    chosen = [row for row in pool if row["hand_over"]][:2]
    chosen += [row for row in pool if not row["hand_over"] and row["mark"] != row["human"]][:1]
    chosen += [row for row in pool if row not in chosen][:HOW_MANY - len(chosen)]
    return sorted(chosen, key=pool.index)


def build() -> list[dict]:
    live = json.loads((ROOT / "web" / "settings.json").read_text(encoding="utf-8"))
    settings = Settings(tuple(live["cuts"]), live["level"], live["handover_line"],
                        tuple(map(tuple, live["stretch"])), tuple(live["bands"]))
    essays = {essay.id: essay for essay in load_overall() if essay.split == "dev"}
    rows = []
    for row in pd.read_csv(MODEL_MARKS, dtype={"id": str}, encoding="utf-8").to_dict("records"):
        essay = essays[row["id"]]
        # The page takes line ends of one kind from its text box, so the file holds them that way.
        text = essay.text.replace("\r\n", "\n").replace("\r", "\n")
        if refusal(text, live["rules"]):
            continue
        decision = decide([row[f"p{mark}"] for mark in MARKS], settings,
                          bool(row["cut"]) or odd_order(text, live["rules"]))
        rows.append({"id": essay.id, "text": text, "human": essay.mark, "words": count_words(text),
                     "mark": decision.mark, "hand_over": decision.hand_over})
    return [{"id": row["id"], "text": row["text"], "mark": row["human"], "credit": CREDIT} for row in choose(rows)]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    examples = build()
    OUT.write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(examples)} essays written to {OUT.name}")
