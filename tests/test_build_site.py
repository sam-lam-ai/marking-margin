import hashlib
import json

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
    out_dir.mkdir()
    (out_dir / "old.onnx").write_text("left by an earlier build", encoding="utf-8")
    build_site.build(out_dir, tmp_path / "new.onnx", tokenizer)


def test_site_holds_nothing_from_an_earlier_build(tmp_path, monkeypatch):
    fake_build(tmp_path, monkeypatch, tmp_path / "site")
    assert sorted(path.name for path in (tmp_path / "site").iterdir()) == ["new.onnx", "page.html", "tokenizer", "vendor"]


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
