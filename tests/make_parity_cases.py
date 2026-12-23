"""Writes what Python says about 50 dev essays, for tests/browser/parity.mjs to hold Chrome to.

    python -m tests.make_parity_cases

The essays come from the datasets, so the file goes to var/, which git ignores.
"""
import hashlib
import json
import sys

from marker.config import ROOT, SEED, SIZE, VAR
from marker.data import draw_in_proportion, load_overall
from marker.decode import Settings, band, decide, language_scores
from marker.infer import raw_many
from tests.make_token_cases import long_essay

ESSAYS = 50
OUT = VAR / "parity" / "cases.json"


def main() -> None:
    live = json.loads((ROOT / "web" / "settings.json").read_text(encoding="utf-8"))
    settings = Settings(tuple(live["cuts"]), live["level"], live["handover_line"],
                        tuple(map(tuple, live["stretch"])), tuple(live["bands"]))
    model = VAR / "export" / "marker.int8.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != live["model"]["sha256"]:
        raise ValueError("web/settings.json describes another file: run python -m marker.export")

    dev = {essay.id: essay for essay in load_overall() if essay.split == "dev"}
    cells = {i: (essay.topic, essay.mark) for i, essay in dev.items()}
    chosen = sorted(draw_in_proportion(cells, ESSAYS, set(cells)))
    # One text of our own as well, long enough to be cut: hardly any essay of the 50 is.
    names, texts = chosen + ["long"], [dev[i].text for i in chosen] + [long_essay()]

    cases = []
    for name, text, raw in zip(names, texts, raw_many(model, VAR / "models" / f"ettin-{SIZE}", texts)):
        decision = decide(raw.probs, settings, raw.cut)
        bands = [band(score, settings.bands) for score in language_scores(raw.language, settings.stretch)]
        cases.append({"id": name, "text": text, "probs": raw.probs, "language": raw.language,
                      "decision": {"mark": decision.mark, "low": decision.low, "high": decision.high,
                                   "handOver": decision.hand_over, "bands": bands, "tokens": raw.tokens,
                                   "cut": raw.cut}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cases), encoding="utf-8")
    print(f"{len(chosen)} dev essays and one long text")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
