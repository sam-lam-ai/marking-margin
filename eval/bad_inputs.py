"""What the site does with texts that are not essays: how many are refused, handed over, or given a plain mark.

`python -m eval.bad_inputs` writes eval/results/bad_inputs.json.
"""
import json
import sys
from collections.abc import Callable

from marker.config import RESULTS, ROOT, SIZE, VAR
from marker.textrules import odd_order, refusal

CASES = ROOT / "tests" / "fixtures" / "bad_inputs.json"
NOTE = "These 60 texts helped to set the rules, so this count is not an independent test."
# Found with texts written apart from the 60 (docs/decisions.md).
KNOWN_TO_GET_THROUGH = ["some shuffled words, more often in short texts", "invented words inside English grammar", "some to-do lists", "some code",
                        "a text pasted twice plus one sentence"]


def judge(cases: list[dict], rules: dict, hand_over: Callable[[list[str]], list[bool]]) -> dict[str, dict[str, int]]:
    """For each kind, how many texts are refused, handed over, or given a plain mark.

    Only the texts that the rules let through go to `hand_over`, which asks the model, as on the site.
    """
    refused = [refusal(case["text"], rules) is not None for case in cases]
    unsure = iter(hand_over([case["text"] for case, no in zip(cases, refused) if not no]))
    kinds = {}
    for case, no in zip(cases, refused):
        counts = kinds.setdefault(case["kind"], {"refused": 0, "handed_over": 0, "plain_mark": 0})
        counts["refused" if no else "handed_over" if next(unsure) else "plain_mark"] += 1
    return kinds


def refused_essays(rules: dict) -> dict[str, dict]:
    """The other side of the rules: real essays of the fit split that are refused, or go to the teacher for word order."""
    from marker.data import load_language, load_overall

    shares = {}
    for source, essays in (("asap", load_overall()), ("ellipse", load_language())):
        texts = [essay.text for essay in essays if essay.split == "fit"]
        read = [text for text in texts if refusal(text, rules) is None]
        refused, odd = len(texts) - len(read), sum(odd_order(text, rules) for text in read)
        shares[source] = {"essays": len(texts), "refused": refused, "share_refused": refused / len(texts),
                          "to_teacher_for_word_order": odd, "share_to_teacher_for_word_order": odd / len(texts)}
    return shares


def main() -> None:
    from marker.decode import Settings, decide
    from marker.infer import raw_many

    live = json.loads((ROOT / "web" / "settings.json").read_text(encoding="utf-8"))
    settings = Settings(tuple(live["cuts"]), live["level"], live["handover_line"],
                        tuple(map(tuple, live["stretch"])), tuple(live["bands"]))

    def hand_over(texts: list[str]) -> list[bool]:
        marks = raw_many(VAR / "export" / "marker.int8.onnx", VAR / "models" / f"ettin-{SIZE}", texts)
        return [decide(mark.probs, settings, mark.cut or odd_order(text, live["rules"])).hand_over
                for text, mark in zip(texts, marks)]

    cases = json.loads(CASES.read_text(encoding="utf-8"))
    kinds = judge(cases, live["rules"], hand_over)
    totals = {what: sum(counts[what] for counts in kinds.values())
              for what in ("refused", "handed_over", "plain_mark")}
    result = {"model_sha256": live["model"]["sha256"], "texts": len(cases), **totals,
              "kinds": kinds,
              "kinds_with_a_plain_mark": [kind for kind, counts in kinds.items() if counts["plain_mark"]],
              "note": NOTE, "known_to_get_through": KNOWN_TO_GET_THROUGH,
              "real_essays_refused": refused_essays(live["rules"])}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "bad_inputs.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
