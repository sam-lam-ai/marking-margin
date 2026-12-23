"""Turn the trained network into the one ONNX file that Python and the browser both run.

`python -m marker.export` exports the site's run, notes the file in web/settings.json, and compares it on dev with the
full-precision file (eval/results/eight_bit.json). Run it again after `python -m marker.newtopics settings`.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

from marker.config import MARKS, RESULTS, ROOT, VAR
from marker.model import EssayMarker


class _Exported(torch.nn.Module):
    """What the file gives: mark probabilities of the newer standard, and the six language values."""

    def __init__(self, marker: EssayMarker):
        super().__init__()
        self.marker = marker

    def forward(self, input_ids, attention_mask):
        out = self.marker(input_ids, attention_mask)
        return out["newer"].softmax(dim=-1), out["language"]


def export_onnx(model: EssayMarker, path: Path) -> None:
    """Write a file that takes one essay of any length: input_ids and attention_mask of shape [1, n]."""
    was_training = model.training
    ids = torch.ones(1, 8, dtype=torch.long, device=next(model.parameters()).device)  # an example input to trace
    try:
        torch.onnx.export(
            _Exported(model).eval(), (ids, torch.ones_like(ids)), path,
            input_names=["input_ids", "attention_mask"], output_names=["probs", "language"],
            dynamic_shapes={"input_ids": {1: torch.export.Dim.AUTO}, "attention_mask": {1: torch.export.Dim.AUTO}},
            opset_version=18, external_data=False, verbose=False)
    finally:
        model.train(was_training)
    _remove_node_metadata(path)


def _remove_node_metadata(path: Path) -> None:
    """The exporter notes on every node which source file it came from. Visitors download the file, so drop that."""
    exported = onnx.load(path)
    nodes = list(exported.graph.node) + [node for function in exported.functions for node in function.node]
    while nodes:
        node = nodes.pop()
        del node.metadata_props[:]
        for attribute in node.attribute:  # some nodes hold graphs of their own, such as the branches of an If
            for graph in (attribute.g, *attribute.graphs):
                nodes.extend(graph.node)
    onnx.save(exported, path)


def to_8bit(full: Path, small: Path) -> None:
    """Store the large weight tables as signed 8-bit numbers, and turn them back to full precision when the file runs.

    Only the storage is 8-bit. The sums are done in full precision, so Python, Chrome and different processors give
    nearly the same results. A weight used in a multiplication has one scale for each output column; the embedding
    table has one for each word.

    Each table is stored with one scale per row. A MatMul keeps its output columns in the other direction, so such a
    table is stored turned round, with a Transpose to turn it back. Stored the plain way, ONNX Runtime's optimiser
    merges DequantizeLinear and MatMul into one low-precision step (MatMulNBits), and the results change with it.
    """
    model = onnx.load(full)
    weights = {tensor.name: tensor for tensor in model.graph.initializer if len(tensor.dims) == 2}
    restore = []
    for name, turned in _large_tables(model.graph, weights).items():
        values = numpy_helper.to_array(weights[name])
        values = values.T if turned else values
        scale = np.abs(values).max(axis=1) / 127
        scale[scale == 0] = 1  # a row of zeros stays zeros
        stored = np.round(values / scale[:, None]).astype(np.int8)
        model.graph.initializer.remove(weights[name])
        model.graph.initializer.extend([numpy_helper.from_array(stored, f"{name}_8bit"),
                                        numpy_helper.from_array(scale.astype(np.float32), f"{name}_scale")])
        restored = f"{name}_turned" if turned else name
        restore.append(helper.make_node("DequantizeLinear", [f"{name}_8bit", f"{name}_scale"], [restored], axis=0))
        if turned:
            restore.append(helper.make_node("Transpose", [restored], [name], perm=[1, 0]))
    nodes = restore + list(model.graph.node)  # a node must come after the ones it reads from
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save(model, small)


def _large_tables(graph: onnx.GraphProto, weights: dict) -> dict[str, bool]:
    """The weight tables to store in 8 bits, each with whether its output columns have to be turned into rows."""
    tables = {}
    for node in graph.node:
        if node.op_type in ("MatMul", "Gemm") and node.input[1] in weights:
            # A Gemm with transB already holds one row for each output.
            tables[node.input[1]] = not any(a.name == "transB" and a.i for a in node.attribute)
        elif node.op_type == "Gather" and node.input[0] in weights:
            tables[node.input[0]] = False  # the embedding table: one row for each word
    return tables


def _compare_on_dev(full: Path, small: Path, tokenizer: Path, settings) -> dict:
    """Both files mark every dev essay with the site's cut-offs. Only the difference between them matters here."""
    from marker.data import load_overall
    from marker.decode import shown_mark
    from marker.infer import raw_many
    from marker.stats import qwk

    essays = [essay for essay in load_overall() if essay.split == "dev"]
    human = [essay.mark for essay in essays]
    probs, shown = {}, {}
    for name, path in (("full", full), ("eight_bit", small)):
        probs[name] = np.array([mark.probs for mark in raw_many(path, tokenizer, [essay.text for essay in essays])])
        shown[name] = [shown_mark(p, settings) for p in probs[name]]
    return {"essays": len(essays),
            "qwk_full": qwk(human, shown["full"]),
            "qwk_8bit": qwk(human, shown["eight_bit"]),
            "difference": qwk(human, shown["eight_bit"]) - qwk(human, shown["full"]),
            "essays_with_another_mark": sum(a != b for a, b in zip(shown["full"], shown["eight_bit"])),
            "largest_probability_difference": float(np.abs(probs["full"] - probs["eight_bit"]).max()),
            "full_probs": probs["full"], "ids": [essay.id for essay in essays]}


def main() -> None:
    from marker.runs import dev_file
    from marker.train import load_run

    run = json.loads((ROOT / "eval" / "newtopic_settings.json").read_text(encoding="utf-8"))["site_run"]
    described = json.loads((VAR / "runs" / run / "recipe.json").read_text(encoding="utf-8"))
    full, small = VAR / "export" / "marker.onnx", VAR / "export" / "marker.int8.onnx"
    full.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(load_run(run), full)
    to_8bit(full, small)

    settings_file = ROOT / "web" / "settings.json"
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    sha256 = hashlib.sha256(small.read_bytes()).hexdigest()
    settings["model"] = {"file": f"marker-{sha256[:8]}.onnx", "bytes": small.stat().st_size, "sha256": sha256}
    settings_file.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(settings["model"]))

    found = _compare_on_dev(full, small, VAR / "models" / f"ettin-{described['size']}", settings["cuts"])
    # A check that the file holds the run's own network: the training code saved its dev probabilities.
    saved = dev_file(run, "dev_overall.csv").set_index("id").loc[found.pop("ids"), [f"p{m}" for m in MARKS]]
    difference = np.abs(saved.to_numpy() - found.pop("full_probs")).max()
    result = {"run": run, "model_sha256": sha256, **found, "full_file_against_training_code": float(difference)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "eight_bit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
