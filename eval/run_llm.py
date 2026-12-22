"""Fix the 8B model's prompt and second version on dev: `python -m eval.run_llm`, which writes eval/llm_settings.json.

Both prompts mark the same 200 dev essays; the one that agrees better with the human marks then marks all of dev.
Answers are saved under var/llm/, so a run that stops goes on where it was.
"""
import json
from itertools import combinations_with_replacement

import numpy as np

from marker import llm
from marker.calibrate import cross_fit, tune_cuts
from marker.config import LLM_PROMPT_DEV, MARKS, ROOT, VAR
from marker.data import draw_in_proportion, load_language, load_overall
from marker.decode import average_mark
from marker.runs import halves
from marker.stats import qwk, same
from marker.textrules import count_words

SETTINGS = ROOT / "eval" / "llm_settings.json"
ANSWERS = VAR / "llm"
# Every way of turning the marks 1 to 6 into marks 1 to 6 that never falls: 462 of them.
MAPS = tuple(combinations_with_replacement(MARKS, len(MARKS)))


def best_map(written, human) -> tuple[int, ...]:
    """The map with the best qwk; among equally good ones, the one that changes the marks least.

    A missing mark (not a whole number) stays as it is.
    """
    written, human = np.asarray(written, dtype=float), np.asarray(human)
    whole = written == np.floor(written)
    index = written[whole].astype(int) - 1

    def agreement(mapping):
        new = written.copy()
        new[whole] = np.asarray(mapping)[index]
        value = qwk(human, new)
        return -1.0 if value is None else round(value, 12)

    return max(MAPS, key=lambda m: (agreement(m), -sum(abs(new - old) for new, old in zip(m, MARKS))))


def tune_second(marks, human, kind: str | None = None) -> dict:
    """The second version's settings. If the probabilities sit almost entirely on one mark (median top above 0.95) the
    average mark says nothing new, so the written marks are relabelled instead.
    """
    human = np.asarray(human)
    answered = np.array([m.mark is not None for m in marks])
    if kind is None:
        top = float(np.median([max(m.probs) for m in marks if m.mark is not None]))
        kind = "relabel" if top > 0.95 else "average"
    if kind == "relabel":
        return {"kind": kind, "map": list(best_map(llm.written(marks, float(human.mean())), human))}
    averages = [average_mark(m.probs) for m in marks if m.mark is not None]
    return {"kind": kind, "cuts": list(tune_cuts(averages, human[answered]))}


def _figures(essays, shown) -> dict:
    human, shown = np.array([e.mark for e in essays]), np.asarray(shown, dtype=float)
    topics = np.array([e.topic for e in essays])
    return {"qwk": qwk(human, shown), "same": same(human, shown),
            "by_topic": {str(t): qwk(human[topics == t], shown[topics == t]) for t in sorted(set(topics))}}


def _median_seconds(path, ids) -> float:
    records = llm.saved(path)
    return float(np.median([records[i]["seconds"] for i in ids]))


def longest_texts(texts: list[str]) -> dict[str, str]:
    """The two essays likeliest to make the longest prompt. Runs of blank space cost few tokens, so they don't count."""
    return {"most_words": max(texts, key=count_words),
            "most_characters": max(texts, key=lambda t: len(" ".join(t.split())))}


def main() -> None:
    digest, version = llm.server_info()
    everything = load_overall(extra=True)
    dev = sorted((e for e in everything if e.split == "dev"), key=lambda e: e.id)
    missing = float(np.mean([e.mark for e in dev]))

    # The longest essays at hand, with the longer prompt: each must fit, with its two answer tokens.
    path = ANSWERS / "longest-examples.jsonl"
    longest = longest_texts([e.text for e in everything] + [e.text for e in load_language()])
    answers = llm.mark_all(longest, "examples", path)
    tokens = max(llm.saved(path)[name]["prompt_tokens"] for name in longest)
    if None in [m.mark for m in answers.values()] or tokens + llm.OPTIONS["num_predict"] > llm.OPTIONS["num_ctx"]:
        raise ValueError(f"the longest essays' prompts have up to {tokens} tokens; the answers were {answers}")

    cells = {e.id: (e.topic, e.mark) for e in dev}
    drawn = draw_in_proportion(cells, LLM_PROMPT_DEV, set(cells))
    some = [e for e in dev if e.id in drawn]
    prompts = {}
    for prompt in ("rubric", "examples"):
        path = ANSWERS / f"dev-{prompt}.jsonl"
        marks = llm.mark_all({e.id: e.text for e in some}, prompt, path)
        marks = [marks[e.id] for e in some]
        prompts[prompt] = {**_figures(some, llm.written(marks, missing)),
                           "missing_marks": sum(m.mark is None for m in marks),
                           "median_seconds": _median_seconds(path, drawn)}
    chosen = max(prompts, key=lambda p: prompts[p]["qwk"])  # a tie goes to the shorter prompt, listed first

    path = ANSWERS / f"dev-{chosen}.jsonl"
    marks = llm.mark_all({e.id: e.text for e in dev}, chosen, path)
    marks = np.array([marks[e.id] for e in dev], dtype=object)
    human = np.array([e.mark for e in dev])
    second = tune_second(marks, human)

    def learn(tune_marks, tune_human):
        settings = {"second": tune_second(tune_marks, tune_human, second["kind"]), "missing": missing}
        return lambda judged: llm.adjusted(judged, settings)

    shown, halves_qwk = cross_fit(learn, marks, human, halves([(e.topic, e.mark) for e in dev]))
    answered = [m for m in marks if m.mark is not None]
    records = llm.saved(path)
    settings = {
        "model": llm.MODEL, "digest": digest, "ollama_version": version, "options": llm.OPTIONS, "prompt": chosen,
        "example_ids": [e.id for e in llm.examples()], "second": second,
        "median_top_probability": float(np.median([max(m.probs) for m in answered])), "missing": missing,
        "dev": {
            f"prompts_on_{len(some)}": prompts,
            "essays": len(dev),
            "written": _figures(dev, llm.written(list(marks), missing)),
            # Cross-fitted: qwk is the mean of the two halves', as for the other markers.
            "second": {**_figures(dev, shown), "qwk": halves_qwk},
            "missing_marks": len(dev) - len(answered),
            "median_seconds": _median_seconds(path, [e.id for e in dev]),
            "longest_prompt_tokens": max(tokens, *(records[e.id]["prompt_tokens"] for e in dev)),
        },
    }
    SETTINGS.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
