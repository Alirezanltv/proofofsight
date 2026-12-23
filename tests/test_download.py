import hashlib
import http.server
import threading

import pytest

from proofofsight import config as cfg
from proofofsight import download

BODY = bytes(range(256)) * 4000


@pytest.fixture
def server(tmp_path, monkeypatch):
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Range"))
            start = int((seen[-1] or "bytes=0-")[6:-1])
            self.send_response(206 if seen[-1] else 200)
            self.send_header("Content-Length", str(len(BODY) - start))
            self.end_headers()
            self.wfile.write(BODY[start:])

        def log_message(self, *_):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(cfg, "BUCKET", f"http://127.0.0.1:{httpd.server_port}/")
    monkeypatch.setattr(download, "VIDEO", tmp_path)
    yield seen
    httpd.shutdown()


def item(etag=hashlib.md5(BODY).hexdigest()):
    return {"clip": "x", "key": "x.avi", "size": len(BODY), "etag": etag}


def test_resumes_from_partial_file(server, tmp_path):
    (tmp_path / "x.part").write_bytes(BODY[:1000])
    assert download.fetch(item()).startswith("resumed")
    assert server == ["bytes=1000-"]
    assert (tmp_path / "x.avi").read_bytes() == BODY


def test_corrupt_partial_is_rejected(server, tmp_path):
    (tmp_path / "x.part").write_bytes(b"\0" * 1000)
    with pytest.raises(OSError, match="checksum"):
        download.fetch(item())
    assert not (tmp_path / "x.avi").exists()


def test_multipart_checksum(tmp_path):
    big = tmp_path / "big"
    big.write_bytes(b"a" * (8 << 20) + b"b")
    parts = hashlib.md5(b"a" * (8 << 20)).digest() + hashlib.md5(b"b").digest()
    assert download.checksum(big, "x-2") == hashlib.md5(parts).hexdigest() + "-2"
