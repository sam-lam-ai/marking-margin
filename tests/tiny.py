"""A tiny random ModernBERT and a word-level tokenizer, so that the tests need no download."""
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from marker.model import EssayMarker

WORDS = ("the", "car", "is", "good", "because", "people", "can", "read")


def tiny_encoder() -> ModernBertModel:
    torch.manual_seed(0)
    # Large starting weights, so that the layers really shape the output and the closeness tests can catch faults.
    return ModernBertModel(ModernBertConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                            num_attention_heads=2, initializer_range=0.5))


def tiny_marker() -> EssayMarker:
    return EssayMarker(tiny_encoder()).eval()


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    vocab = {word: i for i, word in enumerate(specials + list(WORDS))}
    core = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    core.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    return PreTrainedTokenizerFast(tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]")


def essay(words: int) -> str:
    return " ".join(WORDS[i % len(WORDS)] for i in range(words))
