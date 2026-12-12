"""The downloader: resumes, retries and refuses the wrong file. Uses a local server."""

import hashlib
import http.server
import threading

import pytest
import vanilla
from vanilla.data import builtin

DATA = bytes(range(256)) * 5000


class Handler(http.server.BaseHTTPRequestHandler):
    log, drop = [], [1]

    def do_GET(self):
        r = self.headers.get("Range")
        at = int(r[6:-1]) if r else 0
        self.log.append(at)
        self.send_response(206 if r else 200)
        self.send_header("Content-Length", str(len(DATA) - at))
        self.end_headers()
        if self.drop and self.drop.pop():
            self.wfile.write(DATA[at:at + 600_000])       # then the connection dies
            return
        self.wfile.write(DATA[at:])

    def log_message(self, *a):
        pass


def test_download(tmp_path, monkeypatch):
    monkeypatch.setattr(builtin.time, "sleep", lambda s: None)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url, good = f"http://127.0.0.1:{s.server_port}/set.zip", hashlib.sha256(DATA).hexdigest()
    try:
        p = builtin._download(url, good, str(tmp_path))
        assert open(p, "rb").read() == DATA
        assert Handler.log[0] == 0 and 0 < Handler.log[1] <= 600_000      # it continued, not restarted
        n = len(Handler.log)
        builtin._download(url, good, str(tmp_path))
        assert len(Handler.log) == n                                      # already there
        with pytest.raises(vanilla.DataError, match="not the expected file"):
            builtin._download(url, "0" * 64, str(tmp_path / ".."))
    finally:
        s.shutdown()


def test_list(capsys):
    rows = vanilla.data.datasets()
    assert {"vn:shapes", "vn:pennfudan", "vn:coco128"} == {r["name"] for r in rows}
    assert "vn:shapes" in capsys.readouterr().out
