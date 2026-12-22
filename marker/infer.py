"""Run the exported ONNX file on the processor."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime
from transformers import AutoTokenizer

from marker.config import MAX_TOKENS
from marker.model import encode


@dataclass(frozen=True)
class RawMark:
    probs: tuple[float, ...]
    language: tuple[float, ...]
    tokens: int  # tokens in the whole text, before any cut
    cut: bool


class OnnxMarker:
    def __init__(self, path: Path, tokenizer_dir: Path, max_tokens: int = MAX_TOKENS):
        # One thread per essay: the number of cores does not change the result, and raw_many can run essays side by
        # side. Another kind of processor can still differ slightly, as ONNX Runtime picks its 8-bit routine by it.
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        self.max_tokens = max_tokens

    def raw(self, text: str) -> RawMark:
        return self._run(encode(self.tokenizer, text, self.max_tokens))

    def _run(self, encoded) -> RawMark:
        ids = np.array([encoded.ids], dtype=np.int64)
        probs, language = self.session.run(["probs", "language"],
                                           {"input_ids": ids, "attention_mask": np.ones_like(ids)})
        return RawMark(tuple(probs[0].tolist()), tuple(language[0].tolist()), encoded.total, encoded.cut)


def raw_many(path: Path, tokenizer_dir: Path, texts: list[str], workers: int = 12) -> list[RawMark]:
    """raw() for many texts, `workers` at a time, in the order given."""
    marker = OnnxMarker(path, tokenizer_dir)
    # Tokenise first, in this thread: the tokenizer is not safe to share between threads, the session is.
    encoded = [encode(marker.tokenizer, text, marker.max_tokens) for text in texts]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(marker._run, encoded))
