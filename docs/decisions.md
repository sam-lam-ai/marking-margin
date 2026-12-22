# Decisions

A record of the choices made while building Marking Margin, with the reason for each and, where something was tried,
what was measured.

## Copied files

From the `uk-pension-agent` repository at commit `d2e4cb0`:

- `LICENSE`, unchanged.
- `tests/test_repo_hygiene.py`, without the pattern for that project's own settings.

## ONNX export

Decision: export with `torch.onnx.export` in its default mode (`dynamo=True`), opset 18, with the model's own attention
setting. Both inputs have a free length (`torch.export.Dim.AUTO`).

Reason: it worked on ModernBERT at the first attempt, with `torch` 2.14.1, `transformers` 5.27.1, `onnx` 1.24.0,
`onnxscript` 0.7.2 and `onnxruntime` 1.32.0, so none of the fallbacks (`dynamo=False`, eager attention, an older
package pair) was needed. Naming the length with `torch.export.Dim("length")` on both inputs also exported, but gave a
warning about the repeated name.

Evidence, on a tiny random ModernBERT (2 layers, 32 wide, full vocabulary, `initializer_range` 0.5), so these are not
figures for the real model:

- Largest difference in mark probabilities between the full ONNX file and PyTorch, at lengths 1, 2, 256, 257, 513,
  1,024 and 1,536 tokens: 0.000000089.
- File size: 6,556,374 bytes in full precision, 1,668,812 bytes in 8-bit (25%).

Decision: after the export, remove the notes the exporter attaches to every node.
Reason: they hold the paths of the source files on the computer that ran the export, `quantize_dynamic` keeps them, and
visitors download the file.

## 8-bit weights

Decision: `quantize_dynamic` with signed 8-bit weights, per channel, on `MatMul` and `Gather`.
ONNX Runtime ignores the signed and per-channel settings for `Gather`: the embedding table is stored as unsigned 8-bit
with one scale for the whole table. The method stays, because the effect is small.
