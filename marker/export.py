"""Turn the trained network into the one ONNX file that Python and the browser both run."""
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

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
