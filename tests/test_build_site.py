import hashlib
import json

import pytest

import build_site


def fake_build(tmp_path, monkeypatch, out_dir):
    """Build from small stand-ins, so the test needs neither node_modules nor a model."""
    web, node, tokenizer = tmp_path / "web", tmp_path / "node_modules", tmp_path / "tokenizer"
    for path in [web / "page.html", *(node / name for name in build_site.LIBRARIES),
                 *(tokenizer / name for name in build_site.TOKENIZER_FILES), tmp_path / "new.onnx"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    monkeypatch.setattr(build_site, "WEB", web)
    monkeypatch.setattr(build_site, "NODE", node)
    monkeypatch.setattr(build_site, "SITE", tmp_path / "site")
    monkeypatch.setattr(build_site, "RESULTS", tmp_path / "no_results")
    out_dir.mkdir()
    (out_dir / "old.onnx").write_text("left by an earlier build", encoding="utf-8")
    build_site.build(out_dir, tmp_path / "new.onnx", tokenizer)


def test_site_holds_nothing_from_an_earlier_build(tmp_path, monkeypatch):
    fake_build(tmp_path, monkeypatch, tmp_path / "site")
    found = sorted(path.name for path in (tmp_path / "site").iterdir())
    assert found == ["new.onnx", "page.html", "results", "tokenizer", "vendor"]


def test_no_other_folder_is_emptied(tmp_path, monkeypatch):
    fake_build(tmp_path, monkeypatch, tmp_path / "elsewhere")
    assert (tmp_path / "elsewhere" / "old.onnx").exists()
    assert (tmp_path / "elsewhere" / "new.onnx").exists()


def test_the_model_in_the_settings_goes_under_its_published_name(tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    published = {"file": "marker-2d711642.onnx", "sha256": hashlib.sha256(b"x").hexdigest()}  # fake_build writes "x"
    (web / "settings.json").write_text(json.dumps({"model": published}), encoding="utf-8")
    fake_build(tmp_path, monkeypatch, tmp_path / "site")
    assert (tmp_path / "site" / "marker-2d711642.onnx").is_file()
    assert not (tmp_path / "site" / "new.onnx").exists()


def test_without_a_model_the_pages_and_the_results_are_still_built(tmp_path, monkeypatch):
    web, results = tmp_path / "web", tmp_path / "results"
    for path in (web / "check.html", results / "school.json", results / "README.md"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    monkeypatch.setattr(build_site, "WEB", web)
    monkeypatch.setattr(build_site, "RESULTS", results)
    monkeypatch.setattr(build_site, "NODE", tmp_path / "no_node_modules")
    build_site.build(tmp_path / "out")
    found = sorted(path.relative_to(tmp_path / "out").as_posix() for path in (tmp_path / "out").rglob("*"))
    assert found == ["check.html", "results", "results/school.json"]


def test_a_model_needs_its_tokenizer(tmp_path):
    with pytest.raises(ValueError, match="together"):
        build_site.build(tmp_path / "out", tmp_path / "new.onnx")
