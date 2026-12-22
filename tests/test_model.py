import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from marker import model  # noqa: E402
from tests.tiny import essay, tiny_encoder, tiny_marker, tiny_tokenizer  # noqa: E402


def test_output_shapes():
    ids = torch.randint(0, 1000, (3, 12))
    with torch.no_grad():
        out = tiny_marker()(ids, torch.ones_like(ids))
    assert {name: tuple(value.shape) for name, value in out.items()} == {
        "newer": (3, 6), "older": (3, 6), "language": (3, 6)}


def test_padding_changes_nothing():
    marker = tiny_marker()
    ids = torch.randint(0, 1000, (1, 20))
    padded = torch.cat([ids, torch.zeros(1, 15, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(1, 20), torch.zeros(1, 15)], dim=1).long()
    with torch.no_grad():
        alone, with_padding = marker(ids, torch.ones_like(ids)), marker(padded, mask)
    for name in alone:
        assert torch.allclose(alone[name], with_padding[name], atol=1e-4), name


def test_cut_keeps_end_token():
    tokenizer = tiny_tokenizer()
    encoded = model.encode(tokenizer, essay(38), max_tokens=16)
    assert len(encoded.ids) == 16
    assert encoded.ids[0] == tokenizer.cls_token_id
    assert encoded.ids[-1] == tokenizer.sep_token_id
    assert encoded.total == 40
    assert encoded.cut is True


def test_short_text_is_not_cut():
    encoded = model.encode(tiny_tokenizer(), essay(14), max_tokens=16)
    assert (len(encoded.ids), encoded.total, encoded.cut) == (16, 16, False)


def test_same_clean_up_as_the_browser_on_the_shared_texts():
    cases = json.loads((Path(__file__).parent / "fixtures" / "clean_cases.json").read_text(encoding="utf-8"))
    assert len(cases) >= 5
    for name, text, expected in cases:
        assert model.clean_text(text) == expected, name


def test_encode_cleans_the_text_before_the_tokenizer_sees_it():
    seen = []

    def tokenizer(text, **options):
        seen.append(text)
        return tiny_tokenizer()(text, **options)

    model.encode(tokenizer, "the\u00a0car\r\nis good", max_tokens=16)
    assert seen == ["the car\nis good"]


def test_load_encoder_reads_the_local_folder(monkeypatch, tmp_path):
    # transformers would otherwise swap layers for code that it fetches from the Hub while training.
    import transformers.modeling_utils

    fetched = []
    monkeypatch.setattr(transformers.modeling_utils, "kernelize", lambda *args, **kwargs: fetched.append(args))
    folder = tmp_path / "models" / "ettin-17m"
    original = tiny_encoder()
    original.config.save_pretrained(folder)
    torch.save(original.state_dict(), folder / "pytorch_model.bin")
    tiny_tokenizer().save_pretrained(folder)
    monkeypatch.setattr(model, "VAR", tmp_path)

    encoder, tokenizer = model.load_encoder("17m")
    encoder.train()
    encoder.eval()

    assert not fetched and not encoder.use_kernels

    for name, value in original.state_dict().items():
        assert torch.equal(encoder.state_dict()[name], value), name
    assert tokenizer(essay(3))["input_ids"] == tiny_tokenizer()(essay(3))["input_ids"]
