"""Does length raise the mark? Two dev essays of one topic are pasted together and marked as the page marks them.

    python -m eval.joined_essays

Teachers should know the answer, because students pad. The joined text is compared with the higher of the two marks that
the essays get alone. This was tried after the final run and changes neither the model nor a setting. No test file is
read; the results file holds counts only.
"""
import hashlib
import json
import random
import sys

from eval.figures import settings_for
from marker.config import ROOT, SEED, SIZE, VAR
from marker.data import load_overall
from marker.decode import decide
from marker.textrules import odd_order, refusal

MODEL = VAR / "export" / "marker.int8.onnx"
TOKENIZER = VAR / "models" / f"ettin-{SIZE}"
OUT = ROOT / "eval" / "results" / "joined_essays.json"
PAIRS = 150


def draw_pairs(essays, how_many: int, seed: int) -> list[tuple]:
    """Pairs of essays on one topic, no essay twice, one pair from each topic in turn until there are `how_many`."""
    draw = random.Random(seed)
    by_topic = {}
    for essay in sorted(essays, key=lambda one: one.id):
        by_topic.setdefault(essay.topic, []).append(essay)
    left = [by_topic[topic] for topic in sorted(by_topic)]
    for pool in left:
        draw.shuffle(pool)
    pairs = []
    while len(pairs) < how_many and any(len(pool) >= 2 for pool in left):
        for pool in left:
            if len(pool) >= 2 and len(pairs) < how_many:
                pairs.append((pool.pop(), pool.pop()))
    return pairs


def tally(found: list[dict]) -> dict:
    """The counts over the pairs. One that is refused has no mark, and a cut one was not read to its end."""
    refused = [pair for pair in found if pair["refused"]]
    cut = [pair for pair in found if pair["cut"] and not pair["refused"]]
    compared = [pair for pair in found if not pair["cut"] and not pair["refused"]]
    higher = [pair for pair in compared if pair["joined"] > max(pair["one"], pair["two"])]
    same = sum(pair["joined"] == max(pair["one"], pair["two"]) for pair in compared)
    return {
        "pairs_drawn": len(found), "left_out": {"cut": len(cut), "refused": len(refused)},
        "higher": len(higher), "same": same, "lower": len(compared) - len(higher) - same,
        "higher_second_opinion_only": sum(not pair["hand_over"] for pair in higher),
    }


def build() -> dict:
    from marker.infer import raw_many  # needs onnxruntime

    live = json.loads((ROOT / "web" / "settings.json").read_text(encoding="utf-8"))
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != live["model"]["sha256"]:
        raise SystemExit(f"{MODEL.name} is not the site's model")
    settings = settings_for(live, {})
    rules = live["rules"]
    pairs = draw_pairs([essay for essay in load_overall() if essay.split == "dev"], PAIRS, SEED)
    texts = []
    for one, two in pairs:
        # Line ends of one kind, as the page's text box gives them.
        first, second = (essay.text.replace("\r\n", "\n").replace("\r", "\n") for essay in (one, two))
        texts += [first, second, first + "\n\n" + second]
    raws = raw_many(MODEL, TOKENIZER, texts)

    found = []
    for start in range(0, len(texts), 3):
        refused = any(refusal(text, rules) for text in texts[start:start + 3])  # alone, or joined
        made = [None if refused else decide(raw.probs, settings, raw.cut or odd_order(text, rules))
                for text, raw in zip(texts[start:start + 3], raws[start:start + 3])]
        one, two, joined = (decision and decision.mark for decision in made)
        found.append({"one": one, "two": two, "joined": joined, "cut": raws[start + 2].cut, "refused": refused,
                      "hand_over": None if refused else made[2].hand_over})
    return {"model": live["model"]["file"], "seed": SEED, **tally(found)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    result = build()
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
