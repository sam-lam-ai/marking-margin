"""Find essays that are copies of each other with small changes, so that no copy of a dev essay is trained on."""
import hashlib
import re
from itertools import combinations

import numpy as np

RUN = 8  # words in one sequence
SHARE = 0.5  # of the shorter essay's distinct sequences
COMMON = 20  # a sequence in more essays than this is a quotation from a source, not a sign of copying


def normalise(text: str) -> str:
    """Lower case, with every run of other characters than a-z and 0-9 as one space."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _sequences(text: str) -> np.ndarray:
    """The distinct 8-word sequences of a text, each as a 64-bit number that is the same in every run."""
    words = normalise(text).split()
    numbers = (hashlib.blake2b(" ".join(words[i:i + RUN]).encode(), digest_size=8).digest()
               for i in range(len(words) - RUN + 1))
    return np.unique(np.frombuffer(b"".join(numbers), dtype=np.uint64))


def near_copies(a: dict[str, str], b: dict[str, str] | None = None) -> list[tuple[str, str, float]]:
    """Pairs that share at least half of the shorter essay's sequences, as (id, id, share).

    With one set, the pairs are within it. With two, each pair is one essay of `a` and one of `b`.
    """
    ids = sorted(a) + sorted(b or {})
    texts = [a[i] for i in sorted(a)] + [b[i] for i in sorted(b or {})]
    held = [_sequences(text) for text in texts]
    if not held:
        return []

    # Sort all sequences, so that the essays holding the same one stand next to each other.
    every = np.concatenate(held)
    owner = np.repeat(np.arange(len(held), dtype=np.int32), [len(h) for h in held])
    order = np.argsort(every, kind="stable")
    every, owner = every[order], owner[order]
    starts = np.flatnonzero(np.r_[True, every[1:] != every[:-1]]) if len(every) else np.empty(0, dtype=np.int64)
    sizes = np.diff(np.r_[starts, len(every)])
    usable = (sizes >= 2) & (sizes <= COMMON)

    candidates = set()
    for start, size in zip(starts[usable].tolist(), sizes[usable].tolist()):
        candidates.update(combinations(owner[start:start + size].tolist(), 2))
    if b is not None:
        candidates = {(i, j) for i, j in candidates if i < len(a) <= j}

    # The share counts every sequence the two essays have in common, the common ones too.
    pairs = []
    for i, j in candidates:
        shared = len(np.intersect1d(held[i], held[j], assume_unique=True))
        share = shared / min(len(held[i]), len(held[j]))
        if share >= SHARE:
            pairs.append((ids[i], ids[j], share))
    return sorted(pairs)
