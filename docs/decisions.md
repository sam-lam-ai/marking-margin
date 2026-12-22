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

## Model size

Decision: the 68M encoder (`jhu-clsp/ettin-encoder-68m`), on one processor thread. The site therefore needs no service
worker.

Reason: the rule is the largest size that marks a 400-word essay with a median of 5.0 s or less and needs a first visit
of 100 MB (100,000,000 bytes) or less. The 68M model passes both.

Measured with `node tests/browser/speed.mjs --threads 1` in Chrome 159.0.8154.110 on a laptop with an Intel Core
i9-14900HX, processor only (WebAssembly), files served without special headers, as GitHub Pages serves them. The sample
essay is 400 words (466 tokens). Each figure is from 20 runs, after loading and 2 warm-up runs. The output layers were
untrained, as training does not change speed. The first visit is everything the browser asked for, uncompressed. The
results are in `eval/results/browser_speed.json`.

| Encoder | Median | Slowest | Model file | First visit |
|---|---|---|---|---|
| 17M, 8-bit | 0.14 s | 0.16 s | 17.0 MB | 34.1 MB |
| 32M, 8-bit | 0.33 s | 0.41 s | 32.2 MB | 49.3 MB |
| 68M, 8-bit | 0.92 s | 1.00 s | 68.8 MB | 85.9 MB |
| 68M, 8-bit, visible window | 0.92 s | 1.04 s | 68.8 MB | 85.9 MB |
| 68M, full precision (for information) | 1.33 s | 1.46 s | 272.8 MB | 289.9 MB |

These times are for this laptop; an older computer will be slower.

The same 8-bit file does not give the same numbers in Python and in Chrome. On the sample essay the token ids were the
same, and the full-precision file agreed to within 0.000002, but the 8-bit 68M file differed by up to 0.017 in a mark
probability and 0.26 in a language value (untrained output layers).
