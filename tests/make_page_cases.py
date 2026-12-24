"""What Python says about the texts that the browser checks of the mark page type into it.

    python -m tests.make_page_cases texts.json cases.json
"""
import json
import sys
from pathlib import Path

from eval.figures import settings_for
from marker.config import ROOT, SIZE, VAR
from marker.decode import band, decide, language_scores
from marker.infer import OnnxMarker
from marker.model import encode
from marker.textrules import count_words, odd_order, refusal


def judge(texts: list[str]) -> list[dict]:
    live = json.loads((ROOT / "web" / "settings.json").read_text(encoding="utf-8"))
    settings = settings_for(live, {})
    marker = OnnxMarker(VAR / "export" / "marker.int8.onnx", VAR / "models" / f"ettin-{SIZE}")
    cases = []
    for text in texts:
        raw = marker.raw(text)
        decision = decide(raw.probs, settings, raw.cut or odd_order(text, live["rules"]))
        kept = encode(marker.tokenizer, text, marker.max_tokens).ids
        scores = language_scores(raw.language, settings.stretch)
        lowest = sorted(scores)
        rest = sorted(range(6), key=lambda i: scores[i])[2:]
        best = max(scores[i] for i in rest)
        cases.append({
            "refusal": refusal(text, live["rules"]), "mark": decision.mark, "low": decision.low,
            "high": decision.high, "handOver": decision.hand_over, "cut": raw.cut,
            "wordsRead": count_words(marker.tokenizer.decode(kept, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False)),
            "bands": [band(score, settings.bands) for score in scores],
            # Two comments on the lowest, and one more only for a skill that is stronger and doesn't need work.
            "comments": 3 if best > lowest[1] and band(best, settings.bands) > 0 else 2,
        })
    return cases


if __name__ == "__main__":
    texts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_text(json.dumps(judge(texts)), encoding="utf-8")
