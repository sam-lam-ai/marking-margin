"""What Python says about the texts that tests/browser/mark.mjs types into the page.

    python -m tests.make_page_cases texts.json cases.json
"""
import json
import sys
from pathlib import Path

from marker.config import ROOT, SIZE, VAR
from marker.decode import Settings, band, decide, language_scores
from marker.infer import OnnxMarker
from marker.model import encode
from marker.textrules import count_words, odd_order, refusal


def judge(texts: list[str]) -> list[dict]:
    live = json.loads((ROOT / "web" / "settings.json").read_text(encoding="utf-8"))
    settings = Settings(tuple(live["cuts"]), live["level"], live["handover_line"],
                        tuple(map(tuple, live["stretch"])), tuple(live["bands"]))
    marker = OnnxMarker(VAR / "export" / "marker.int8.onnx", VAR / "models" / f"ettin-{SIZE}")
    cases = []
    for text in texts:
        raw = marker.raw(text)
        decision = decide(raw.probs, settings, raw.cut or odd_order(text, live["rules"]))
        kept = encode(marker.tokenizer, text, marker.max_tokens).ids
        cases.append({
            "refusal": refusal(text, live["rules"]), "mark": decision.mark, "low": decision.low,
            "high": decision.high, "handOver": decision.hand_over, "cut": raw.cut,
            "wordsRead": count_words(marker.tokenizer.decode(kept, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False)),
            "bands": [band(score, settings.bands) for score in language_scores(raw.language, settings.stretch)],
        })
    return cases


if __name__ == "__main__":
    texts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_text(json.dumps(judge(texts)), encoding="utf-8")
