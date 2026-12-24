import hashlib
import json
import re
import shutil

import pytest

import build_site

SOURCE_WEB, SOURCE_RESULTS = build_site.WEB, build_site.RESULTS
POLICY = ("default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; "
          "connect-src 'self'; worker-src 'self'; base-uri 'none'; form-action 'none'")


def stand_in_results(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in build_site.NEEDED_RESULTS:
        (folder / f"{name}.json").write_text("{}", encoding="utf-8")
    return folder


def fake_build(tmp_path, monkeypatch, out_dir):
    """Build from small stand-ins, so the test needs neither node_modules nor a model."""
    web, node, tokenizer = tmp_path / "web", tmp_path / "node_modules", tmp_path / "tokenizer"
    for path in [web / "page.html", *(web / name for name in ("quoted.json", "strings.json")), *(node / name for name in build_site.LIBRARIES),
                 *(tokenizer / name for name in build_site.TOKENIZER_FILES), tmp_path / "new.onnx"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if path.parent == web and path.suffix == ".json" else "x", encoding="utf-8")
    monkeypatch.setattr(build_site, "WEB", web)
    monkeypatch.setattr(build_site, "NODE", node)
    monkeypatch.setattr(build_site, "SITE", tmp_path / "site")
    monkeypatch.setattr(build_site, "RESULTS", stand_in_results(tmp_path / "stand_in_results"))
    out_dir.mkdir(exist_ok=True)
    (out_dir / "old.onnx").write_text("left by an earlier build", encoding="utf-8")
    build_site.build(out_dir, tmp_path / "new.onnx", tokenizer)


def test_site_holds_nothing_from_an_earlier_build(tmp_path, monkeypatch):
    fake_build(tmp_path, monkeypatch, tmp_path / "site")
    found = sorted(path.name for path in (tmp_path / "site").iterdir())
    assert found == ["new.onnx", "page.html", "quoted.json", "results", "strings.json", "tokenizer", "vendor"]


def test_the_tokenizer_library_keeps_its_licence(tmp_path, monkeypatch):
    fake_build(tmp_path, monkeypatch, tmp_path / "site")
    assert "@huggingface/tokenizers/LICENSE" in build_site.LIBRARIES and (tmp_path / "site" / "vendor" / "LICENSE").is_file()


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
    web, results = tmp_path / "web", stand_in_results(tmp_path / "results")
    for path in (web / "check.html", web / "quoted.json", web / "strings.json", results / "README.md"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(build_site, "WEB", web)
    monkeypatch.setattr(build_site, "RESULTS", results)
    monkeypatch.setattr(build_site, "NODE", tmp_path / "no_node_modules")
    build_site.build(tmp_path / "out")
    found = sorted(path.relative_to(tmp_path / "out").as_posix() for path in (tmp_path / "out").rglob("*"))
    assert found == ["check.html", "quoted.json", "results",
                     *sorted(f"results/{name}.json" for name in build_site.NEEDED_RESULTS), "strings.json"]


def test_a_model_needs_its_tokenizer(tmp_path):
    with pytest.raises(ValueError, match="together"):
        build_site.build(tmp_path / "out", tmp_path / "new.onnx")


@pytest.mark.parametrize("fault", ["a result", "a broken result", "a library", "the tokenizer", "the model",
                                   "the quoted figures", "the texts", "broken texts"])
def test_a_missing_input_stops_the_build_before_the_old_site_is_emptied(tmp_path, monkeypatch, fault):
    fake_build(tmp_path, monkeypatch, tmp_path / "site")
    broken = {"a result": tmp_path / "stand_in_results" / "targets.json",
              "a broken result": tmp_path / "stand_in_results" / "targets.json",
              "a library": tmp_path / "node_modules" / build_site.LIBRARIES[0],
              "the tokenizer": tmp_path / "tokenizer" / "tokenizer.json", "the model": tmp_path / "new.onnx",
              "the quoted figures": tmp_path / "web" / "quoted.json", "the texts": tmp_path / "web" / "strings.json",
              "broken texts": tmp_path / "web" / "strings.json"}[fault]
    if fault.startswith(("a broken", "broken")):
        broken.write_text("{", encoding="utf-8")
    else:
        broken.unlink()
    (tmp_path / "site" / "kept.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match=broken.name):
        build_site.build(tmp_path / "site", tmp_path / "new.onnx", tmp_path / "tokenizer")
    assert (tmp_path / "site" / "kept.txt").exists()


@pytest.mark.parametrize("option", ["--model", "--tokenizer"])
def test_one_of_model_and_tokenizer_alone_ends_with_a_sentence(tmp_path, monkeypatch, option):
    monkeypatch.setattr(build_site, "SITE", tmp_path / "site")
    with pytest.raises(SystemExit, match="The site was not built: give --model and --tokenizer together"):
        build_site.main([option, str(tmp_path / "x")])
    assert not (tmp_path / "site").exists()


@pytest.mark.parametrize("wrong", ["model", "tokenizer", None])
def test_a_model_or_tokenizer_that_is_not_the_published_one_stops_the_build(tmp_path, monkeypatch, wrong):
    web, checksums = tmp_path / "web", tmp_path / "checksums.json"
    web.mkdir()  # fake_build adds the other files that a build needs
    digest = hashlib.sha256(b"x").hexdigest()  # fake_build writes "x" into every file
    other = hashlib.sha256(b"y").hexdigest()
    model = {"file": "marker-2d711642.onnx", "sha256": other if wrong == "model" else digest}
    (web / "settings.json").write_text(json.dumps({"model": model}), encoding="utf-8")
    checksums.write_text(json.dumps({f"ettin-{build_site.SIZE}/{name}": other if wrong == "tokenizer" else digest
                                     for name in build_site.TOKENIZER_FILES}), encoding="utf-8")
    fake_build(tmp_path, monkeypatch, tmp_path / "elsewhere")
    monkeypatch.setattr(build_site, "CHECKSUMS", checksums)
    arguments = ["--model", str(tmp_path / "new.onnx"), "--tokenizer", str(tmp_path / "tokenizer")]
    if wrong:
        with pytest.raises(SystemExit, match=f"not the published {wrong}"):
            build_site.main(arguments)
        assert not (tmp_path / "site").exists()
    else:
        build_site.main(arguments)
        assert (tmp_path / "site" / "marker-2d711642.onnx").is_file()


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The real pages and results, built without a model."""
    out = tmp_path_factory.mktemp("built") / "site"
    build_site.build(out)
    return out


def test_every_page_and_result_is_in_the_built_site(site):
    for name in ["index.html", "trust.html", "check.html", "style.css", "strings.json", "settings.json", "quoted.json",
                 "comments.json", *(path.name for path in SOURCE_WEB.glob("*.js"))]:
        assert (site / name).is_file(), name
    for path in SOURCE_RESULTS.glob("*.json"):
        assert (site / "results" / path.name).read_bytes() == path.read_bytes(), path.name


def test_the_footer_leads_to_the_code(site):
    assert 'href: "https://github.com/sam-lam-ai/marking-margin"' in (site / "app.js").read_text(encoding="utf-8")


def test_every_page_carries_the_content_policy(site):
    pages = list(site.glob("*.html"))
    assert len(pages) == 3
    for page in pages:
        text = page.read_text(encoding="utf-8")
        assert f'<meta http-equiv="Content-Security-Policy" content="{POLICY}">' in text, page.name
        assert not re.search(r"<style|\sstyle=|\son[a-z]+=|<script(?![^>]*\ssrc=)", text), page.name


def test_no_page_or_script_holds_an_outside_address_except_the_credits(site):
    """The one other address is the name of the SVG language, which is never fetched."""
    allowed = {"trust.js": {address for address in re.findall(r'"(https://(?:github\.com|huggingface\.co|creativecommons\.org)/[^"]+)"',
                                                              (SOURCE_WEB / "trust.js").read_text(encoding="utf-8"))},
               "charts.js": {"http://www.w3.org/2000/svg"},
               "app.js": {"https://github.com/sam-lam-ai/marking-margin"}}
    assert len(allowed["trust.js"]) == 6
    for path in [*site.glob("*.html"), *site.glob("*.js"), *site.glob("*.css"), site / "strings.json"]:
        found = set(re.findall(r"(?:https?:)?//[\w.-]+\.\w+[^\s\"'`)<]*", path.read_text(encoding="utf-8")))
        assert found - allowed.get(path.name, set()) == set(), path.name
