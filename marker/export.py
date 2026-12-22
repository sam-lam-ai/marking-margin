"""Turn the trained network into the one ONNX file that Python and the browser both run."""
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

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
    """Store the large weight tables as 8-bit numbers.

    MatMul weights become signed, with one scale per channel. ONNX Runtime ignores both settings for Gather: the
    embedding table is stored unsigned, with one scale for the whole table.
    """
    quantize_dynamic(full, small, weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul", "Gather"])
