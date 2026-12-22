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


def test_ettin_files_are_pinned():
    assert len(download.FILES) == 15
    weights = download.FILES["ettin-68m/pytorch_model.bin"]
    assert weights.url == ("https://huggingface.co/jhu-clsp/ettin-encoder-68m/resolve/"
                           "ac19ae4bc51093b31c475665ac872a936d056cc2/pytorch_model.bin")
    assert weights.target == "var/models/ettin-68m/pytorch_model.bin"
    assert weights.size == 273_868_198
