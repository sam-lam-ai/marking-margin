"""Fix the 8B model's prompt and second version on dev: `python -m eval.run_llm`, which writes eval/llm_settings.json.

Both prompts mark the same 200 dev essays; the one that follows the human marks better then marks all of dev.
Answers are saved under var/llm/, so a run that stops goes on where it was.
"""
import json

import numpy as np

from marker import llm
from marker.calibrate import cross_fit, tune_cuts
from marker.config import LLM_PROMPT_DEV, ROOT, VAR
from marker.data import draw_in_proportion, load_language, load_overall
from marker.decode import average_mark
from marker.runs import halves
from marker.stats import qwk, same
from marker.textrules import count_words

SETTINGS = ROOT / "eval" / "llm_settings.json"
ANSWERS = VAR / "llm"


def tune_second(marks, human) -> dict:
    """The second version's settings: cut-offs for the average mark under the probabilities, tuned on these essays.

    With all the probability on the written mark, the average is that mark, and the cut-offs simply relabel it.
    """
    answered = np.array([m.mark is not None for m in marks])
    averages = [average_mark(m.probs) for m in marks if m.mark is not None]
    return {"cuts": list(tune_cuts(averages, np.asarray(human)[answered]))}


def _figures(essays, shown) -> dict:
    human, shown = np.array([e.mark for e in essays]), np.asarray(shown, dtype=float)
    topics = np.array([e.topic for e in essays])
    return {"qwk": qwk(human, shown), "same": same(human, shown),
            "by_topic": {str(t): qwk(human[topics == t], shown[topics == t]) for t in sorted(set(topics))}}


def _median_seconds(path, ids) -> float:
    records = llm.saved(path)
    return float(np.median([records[i]["seconds"] for i in ids]))


def dev_figures(essays, marks, missing: float) -> dict:
    """How well one prompt's marks follow the human marks: as written, and with tuned cut-offs (cross-fitted)."""
    marks, human = np.array(marks, dtype=object), np.array([e.mark for e in essays])

    def learn(tune_marks, tune_human):
        settings = {"second": tune_second(tune_marks, tune_human), "missing": missing}
        return lambda judged: llm.adjusted(judged, settings)

    shown, halves_qwk = cross_fit(learn, marks, human, halves([(e.topic, e.mark) for e in essays]))
    averages = [missing if m.mark is None else average_mark(m.probs) for m in marks]
    return {"correlation": float(np.corrcoef(averages, human)[0, 1]),
            "written": _figures(essays, llm.written(marks, missing)),
            # Cross-fitted: qwk is the mean of the two halves', as for the other markers.
            "second": {**_figures(essays, shown), "qwk": halves_qwk},
            "missing_marks": sum(m.mark is None for m in marks)}


def choose(prompts: dict[str, dict]) -> str:
    """The prompt whose average marks follow the human marks best, by correlation.

    Correlation doesn't see whether a prompt marks high or low, which the tuned cut-offs put right anyway. A tie goes to
    the shorter prompt, listed first.
    """
    return max(prompts, key=lambda p: prompts[p]["correlation"])


def longest_texts(texts: list[str]) -> dict[str, str]:
    """The two essays likeliest to make the longest prompt. Runs of blank space cost few tokens, so they don't count."""
    return {"most_words": max(texts, key=count_words),
            "most_characters": max(texts, key=lambda t: len(" ".join(t.split())))}


def main() -> None:
    server = llm.server_info()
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
        prompts[prompt] = {**dev_figures(some, [marks[e.id] for e in some], missing),
                           "median_seconds": _median_seconds(path, drawn)}
    chosen = choose(prompts)

    path = ANSWERS / f"dev-{chosen}.jsonl"
    marks = llm.mark_all({e.id: e.text for e in dev}, chosen, path)
    marks = [marks[e.id] for e in dev]
    records = llm.saved(path)
    settings = {
        "model": llm.MODEL, **server, "options": llm.OPTIONS, "prompt": chosen,
        "example_ids": [e.id for e in llm.examples()], "second": tune_second(marks, [e.mark for e in dev]),
        "median_top_probability": float(np.median([max(m.probs) for m in marks if m.mark is not None])),
        "missing": missing,
        "dev": {
            f"prompts_on_{len(some)}": prompts,
            "essays": len(dev),
            **dev_figures(dev, marks, missing),
            "median_seconds": _median_seconds(path, [e.id for e in dev]),
            "longest_prompt_tokens": max(tokens, *(records[e.id]["prompt_tokens"] for e in dev)),
        },
    }
    SETTINGS.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
