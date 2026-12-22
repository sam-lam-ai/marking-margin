import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from marker import download

BODY = b"x" * 100


@pytest.fixture
def server():
    """A local server: /whole sends all of BODY, /short announces 100 bytes and stops after 10."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers["User-Agent"]))
            self.send_response(200)
            if self.path == "/page":
                self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(BODY)))
            self.end_headers()
            self.wfile.write(BODY[:10] if self.path == "/short" else BODY)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()
    httpd.server_close()


def add_file(monkeypatch, tmp_path, url, size):
    monkeypatch.setattr(download, "ROOT", tmp_path)
    monkeypatch.setitem(download.FILES, "test", download.RemoteFile(url, "var/file.bin", size))
    return tmp_path / "var" / "file.bin"


def test_fetch_downloads_and_logs_checksum(server, monkeypatch, tmp_path):
    url, seen = server
    target = add_file(monkeypatch, tmp_path, url + "/whole", len(BODY))
    assert download.fetch("test") == target
    assert target.read_bytes() == BODY
    log = json.loads((tmp_path / "data" / "checksums.json").read_text(encoding="utf-8"))
    assert log == {"test": hashlib.sha256(BODY).hexdigest()}
    assert seen == [("/whole", "marking-margin/0.1")]


@pytest.mark.parametrize("size", [len(BODY), None])
def test_fetch_skips_complete_file(server, monkeypatch, tmp_path, size):
    url, seen = server
    target = add_file(monkeypatch, tmp_path, url + "/whole", size)
    target.parent.mkdir(parents=True)
    target.write_bytes(BODY)
    assert download.fetch("test") == target
    assert seen == []


def test_fetch_replaces_file_of_wrong_size(server, monkeypatch, tmp_path):
    url, _ = server
    target = add_file(monkeypatch, tmp_path, url + "/whole", len(BODY))
    target.parent.mkdir(parents=True)
    target.write_bytes(BODY[:10])
    download.fetch("test")
    assert target.read_bytes() == BODY


@pytest.mark.parametrize("path, size", [("/short", None), ("/short", len(BODY)), ("/whole", len(BODY) + 1)])
def test_fetch_keeps_no_partial_file(server, monkeypatch, tmp_path, path, size):
    url, _ = server
    target = add_file(monkeypatch, tmp_path, url + path, size)
    with pytest.raises(OSError):
        download.fetch("test")
    assert list(target.parent.iterdir()) == []


def test_fetch_refuses_a_web_page(server, monkeypatch, tmp_path):
    url, _ = server
    target = add_file(monkeypatch, tmp_path, url + "/page", None)
    with pytest.raises(OSError, match="web page"):
        download.fetch("test")
    assert list(target.parent.iterdir()) == []
    assert not (tmp_path / "data" / "checksums.json").exists()


def test_dataset_files_are_pinned_and_stay_out_of_git():
    datasets = {key: f for key, f in download.FILES.items() if not key.startswith("ettin-")}
    assert sorted({key.split("/")[0] for key in datasets}) == ["asap", "csee", "ellipse", "persuade"]
    assert all(f.target.startswith("data/raw/") for f in datasets.values())
    assert datasets["asap/train.zip"].size == 11_240_696
    assert datasets["ellipse/train.csv"].size == 9_861_486
    assert datasets["persuade/train.csv"].size == 616_894_963
    assert datasets["persuade/test.zip"].size == 14_060_214


def test_ettin_files_are_pinned():
    assert len([key for key in download.FILES if key.startswith("ettin-")]) == 15
    weights = download.FILES["ettin-68m/pytorch_model.bin"]
    assert weights.url == ("https://huggingface.co/jhu-clsp/ettin-encoder-68m/resolve/"
                           "ac19ae4bc51093b31c475665ac872a936d056cc2/pytorch_model.bin")
    assert weights.target == "var/models/ettin-68m/pytorch_model.bin"
    assert weights.size == 273_868_198
