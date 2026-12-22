import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
onnx = pytest.importorskip("onnx")
import onnx.numpy_helper  # noqa: E402
onnxruntime = pytest.importorskip("onnxruntime")

from marker.config import ROOT  # noqa: E402
from marker.export import export_onnx, to_8bit  # noqa: E402
from marker.infer import OnnxMarker, raw_many  # noqa: E402
from tests.tiny import essay, tiny_marker, tiny_tokenizer  # noqa: E402

LENGTHS = (5, 60, 300)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("onnx")
    marker = tiny_marker()
    export_onnx(marker, folder / "full.onnx")
    to_8bit(folder / "full.onnx", folder / "small.onnx")
    tiny_tokenizer().save_pretrained(folder / "tokenizer")
    return marker, folder


def run(path, ids):
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(["probs", "language"], {"input_ids": ids, "attention_mask": np.ones_like(ids)})


def some_ids(length):
    return np.random.default_rng(length).integers(0, 50_000, (1, length))


def test_file_has_the_agreed_inputs_and_outputs(files):
    graph = onnx.load(files[1] / "full.onnx")
    assert [value.name for value in graph.graph.input] == ["input_ids", "attention_mask"]
    assert [value.name for value in graph.graph.output] == ["probs", "language"]
    assert {o.domain: o.version for o in graph.opset_import}[""] == 18


@pytest.mark.parametrize("name", ["full.onnx", "small.onnx"])
def test_file_holds_no_local_path(files, name):
    content = (files[1] / name).read_bytes().lower()  # visitors download this file
    native = str(ROOT)
    for spelling in (native, ROOT.as_posix(), native.replace("\\", "\\\\"), ".venv"):
        assert spelling.lower().encode() not in content, spelling


@pytest.mark.parametrize("length", LENGTHS)
def test_onnx_matches_torch(files, length):
    marker, folder = files
    ids = some_ids(length)
    with torch.no_grad():
        out = marker(torch.from_numpy(ids), torch.ones(1, length, dtype=torch.long))
    probs, language = run(folder / "full.onnx", ids)
    np.testing.assert_allclose(probs, out["newer"].softmax(-1).numpy(), atol=1e-3)
    np.testing.assert_allclose(language, out["language"].numpy(), atol=1e-3)


def test_probs_sum_to_one(files):
    probs, language = run(files[1] / "full.onnx", some_ids(60))
    assert probs.shape == language.shape == (1, 6)
    assert probs.sum() == pytest.approx(1.0, abs=1e-5)


def test_8bit_file_is_smaller_and_close(files):
    folder = files[1]
    assert (folder / "small.onnx").stat().st_size < 0.4 * (folder / "full.onnx").stat().st_size
    for length in LENGTHS:
        ids = some_ids(length)
        small, full = run(folder / "small.onnx", ids), run(folder / "full.onnx", ids)
        np.testing.assert_allclose(small[0], full[0], atol=0.01)
        np.testing.assert_allclose(small[1], full[1], atol=0.05)


def test_8bit_weights_have_a_scale_for_each_column_and_each_word(files):
    full = onnx.load(files[1] / "full.onnx").graph
    small = onnx.load(files[1] / "small.onnx").graph
    before = {t.name: onnx.numpy_helper.to_array(t) for t in full.initializer if len(t.dims) == 2}
    after = {t.name: onnx.numpy_helper.to_array(t) for t in small.initializer}
    made_by = {node.output[0]: node for node in small.node}
    tables = {}  # weight name -> the table with one row for each thing that gets its own scale
    for node in full.node:
        if node.op_type == "MatMul" and node.input[1] in before:
            tables[node.input[1]] = before[node.input[1]].T  # a row for each output column
        elif node.op_type == "Gemm" and node.input[1] in before:
            assert [a.i for a in node.attribute if a.name == "transB"] == [1]
            tables[node.input[1]] = before[node.input[1]]  # already a row for each output
        elif node.op_type == "Gather" and node.input[0] in before:
            tables[node.input[0]] = before[node.input[0]]  # a row for each word
    assert {node.op_type for node in full.node if set(node.input) & set(tables)} == {"MatMul", "Gemm", "Gather"}
    assert not set(tables) & set(after), "no full-precision copy left"
    for name, table in tables.items():
        node = made_by[name]
        if node.op_type == "Transpose":
            node = made_by[node.input[0]]
        assert node.op_type == "DequantizeLinear" and len(node.input) == 2, "no zero point"
        assert [a.i for a in node.attribute if a.name == "axis"] == [0]
        stored, scale = after[node.input[0]], after[node.input[1]]
        assert stored.dtype == np.int8 and stored.shape == table.shape and scale.shape == (len(table),)
        assert (np.abs(stored.astype(int)).max(axis=1) == 127).all()  # each scale fits its own row
        assert (np.abs(stored * scale[:, None] - table) <= scale[:, None] / 2 + 1e-7).all()


def test_8bit_file_does_not_depend_on_the_optimiser(files):
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    path = str(files[1] / "small.onnx")
    plain = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    for length in LENGTHS:
        ids = some_ids(length)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        for one, other in zip(plain.run(["probs", "language"], feed), run(path, ids)):
            np.testing.assert_allclose(one, other, atol=1e-4)


def test_raw_gives_the_file_outputs_for_a_text(files):
    folder = files[1]
    mark = OnnxMarker(folder / "full.onnx", folder / "tokenizer", max_tokens=16).raw(essay(38))
    ids = tiny_tokenizer()(essay(38))["input_ids"]
    probs, language = run(folder / "full.onnx", np.array([ids[:15] + ids[-1:]]))
    assert mark.probs == pytest.approx(probs[0].tolist())
    assert mark.language == pytest.approx(language[0].tolist())
    assert (mark.tokens, mark.cut) == (40, True)


def test_raw_many_keeps_the_order(files):
    folder = files[1]
    texts = [essay(n) for n in (200, 3, 90, 1, 40, 7)]
    one = OnnxMarker(folder / "full.onnx", folder / "tokenizer")
    many = raw_many(folder / "full.onnx", folder / "tokenizer", texts, workers=4)
    assert [mark.tokens for mark in many] == [202, 5, 92, 3, 42, 9]
    for text, mark in zip(texts, many):
        assert mark.probs == pytest.approx(one.raw(text).probs)
