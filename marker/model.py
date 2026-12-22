"""The network: a ModernBERT encoder, mean pooling and three small output layers."""
from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from marker.config import MARKS, SKILLS, VAR


class EssayMarker(nn.Module):
    """One shared encoder. "newer" and "older" score the two marking standards; "language" scores the six skills."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.newer = nn.Linear(width, len(MARKS))
        self.older = nn.Linear(width, len(MARKS))
        self.language = nn.Linear(width, len(SKILLS))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # the average over real tokens, not padding
        return {"newer": self.newer(pooled), "older": self.older(pooled), "language": self.language(pooled)}


def load_encoder(size: str) -> tuple[nn.Module, PreTrainedTokenizerBase]:
    """The pretrained Ettin encoder and its tokenizer ("68m", "32m" or "17m"), from the downloaded folder only.

    use_kernels=False: otherwise transformers asks the Hub for replacement code for some layers, and would run it.
    """
    folder = VAR / "models" / f"ettin-{size}"
    encoder = AutoModel.from_pretrained(folder, local_files_only=True, weights_only=True, dtype=torch.float32,
                                        use_kernels=False)
    return encoder, AutoTokenizer.from_pretrained(folder, local_files_only=True)


@dataclass(frozen=True)
class Encoded:
    ids: list[int]
    total: int  # tokens in the whole text, [CLS] and [SEP] included
    cut: bool


def clean_text(text: str) -> str:
    """Non-breaking spaces become plain spaces, and every kind of line end becomes "\n".

    Many training essays hold non-breaking spaces, and so does text that visitors paste. web/clean.js is the
    JavaScript twin.
    """
    for space in ("\u00a0", "\u2007", "\u202f"):
        text = text.replace(space, " ")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def encode(tokenizer, text: str, max_tokens: int) -> Encoded:
    """Token ids of a text. A long text loses its end but keeps [CLS] in front and [SEP] behind."""
    ids = tokenizer(clean_text(text), verbose=False)["input_ids"]
    total = len(ids)
    if total <= max_tokens:
        return Encoded(ids, total, False)
    return Encoded(ids[:max_tokens - 1] + ids[-1:], total, True)
