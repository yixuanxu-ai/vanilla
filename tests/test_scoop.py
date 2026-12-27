"""scoop: making, checking, pulling and uploading packages (against a local fake of the registry and of GitHub)."""

import base64
import http.server
import io
import json
import os
import stat
import sys
import threading
import time
import zipfile

import pytest

import vanilla
import vanilla.nn as nn
import vanilla.scoop as scoop
from vanilla.scoop import _sop, _store
from vanilla.scoop.cli import main as cli

BLOCKS = '''"""Test blocks."""

import vanilla.scoop as scoop


class ConvBlock(scoop.nn.Block):
    """Conv, BN, SiLU."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = scoop.nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride, bias=False)
        self.bn = scoop.nn.BatchNorm(out_ch)
        self.act = scoop.nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Residual(scoop.nn.Block):
    def __init__(self, ch):
        super().__init__()
        self.a = ConvBlock(ch, ch)

    def forward(self, x):
        return x + self.a(x)
'''


@pytest.fixture(autouse=True)
def scoop_home(tmp_path, monkeypatch):
    monkeypatch.setenv("VANILLA_SCOOP_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VANILLA_SCOOP_CONFIG", str(tmp_path / "config"))
    monkeypatch.delenv("SCOOP_API_KEY", raising=False)
    _store._blocks_cache.clear()
    _store._loaded.clear()
    yield
    _store._blocks_cache.clear()
    _store._loaded.clear()


def project(tmp_path, name="test-blocks", version="0.1.0", code=BLOCKS, extra=""):
    d = tmp_path / f"{name}-{version}"
    d.mkdir()
    (d / "scoop.yml").write_text(f"name: {name}\nver: {version}\ndescription: Test blocks.\nauthor: Someone\nsource: blocks.py\n"
                                 f"license: MIT\nrepo: https://github.com/someone/{name}\n{extra}")
    (d / "blocks.py").write_text(code)
    (d / "README.md").write_text(f"# {name}\n")
    return d


def test_build_pull_and_use(tmp_path):
    d = project(tmp_path)
    out = scoop.build(str(d), quiet=True)
    assert out.replace(os.sep, "/").endswith("dist/test-blocks-0.1.0.sop") and (d / "build" / "test-blocks-0.1.0" / "src" / "blocks.py").exists()
    first = open(out, "rb").read()
    assert scoop.build(str(d), quiet=True) and open(out, "rb").read() == first, "builds are reproducible"
    pkg = scoop.pull(out, quiet=True)
    assert pkg.blocks == ["ConvBlock", "Residual"] and scoop.installed() == {"local/test-blocks": "0.1.0"}

    class M(nn.Model):
        def __init__(self):
            super().__init__(input=[3, 32, 32])
            self.a = scoop.ConvBlock(3, 8, stride=2)
            self.b = scoop.Residual(8)
            self.head = nn.DetectionHead(8, classes=2)

        def forward(self, x):
            return self.head(self.b(self.a(x)))

    m = M()
    m.save(str(tmp_path / "m.vn"), training=False)
    scoop.remove("local/test-blocks")
    assert scoop.installed() == {}
    again = vanilla.load(str(tmp_path / "m.vn"))           # a saved model does not need the package
    x = vanilla.randn(1, 3, 32, 32)
    np = pytest.importorskip("numpy")
    a, b = again.predict(x), m.predict(x)
    a, b = (a if isinstance(a, (list, tuple)) else [a]), (b if isinstance(b, (list, tuple)) else [b])
    assert all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(a, b))


def test_missing_and_ambiguous_blocks(tmp_path):
    with pytest.raises(vanilla.ConfigError, match="no pulled package has a block 'ConvBlock'"):
        scoop.ConvBlock
    assert not hasattr(scoop, "ConvBlock")
    scoop.pull(scoop.build(str(project(tmp_path, "one")), quiet=True), quiet=True)
    scoop.pull(scoop.build(str(project(tmp_path, "two")), quiet=True), quiet=True)
    with pytest.raises(vanilla.ConfigError, match="more than one pulled package") as e:
        scoop.ConvBlock
    assert 'scoop.get("local/one").ConvBlock' in e.value.fix
    assert scoop.get("local/two").ConvBlock is not scoop.get("local/one").ConvBlock


def test_scoop_nn_has_no_model():
    assert scoop.nn.Conv2D is nn.Conv2D and "Model" not in scoop.nn.__all__
    with pytest.raises(vanilla.ConfigError, match="no Model"):
        scoop.nn.Model


def test_the_checker_knows_every_layer():
    import types
    public = {n for n in dir(nn) if not n.startswith("_") and not isinstance(getattr(nn, n), types.ModuleType)} - {"Model", "ConfigError", "suggest"}
    assert public == _sop.NN_NAMES


@pytest.mark.parametrize("code, what", [
    ("import os\n", "`import os` is not allowed"),
    ("import vanilla.scoop as scoop\nx = scoop.subprocess\n", "`scoop.subprocess`"),
    ("import vanilla.scoop as scoop\ndef f():\n    return scoop._store\n", "private"),
    ("import typing\ndef f():\n    return typing.sys\n", "`typing.sys`"),
    ("def f(o, n):\n    return getattr(o, n)\n", "getattr"),
    ("x = eval('1')\n", "`eval`"),
    ("def f(x):\n    return x.__class__.__bases__\n", "internals"),
    ("def f():\n    return (i for i in []).gi_frame\n", "internals"),
    ("import vanilla.scoop as scoop\nclass M(scoop.nn.Model):\n    pass\n", "not models"),
    ("from vanilla import Model\n", "not models"),
    ("print('hi')\n", "top level"),
    ("import vanilla.scoop as scoop\ns = scoop\n", "may only be used"),
])
def test_the_checker_refuses(tmp_path, code, what):
    d = project(tmp_path, code=code + "\nimport vanilla.scoop as scoop\n\n\nclass Fine(scoop.nn.Block):\n    pass\n")
    with pytest.raises(vanilla.ConfigError, match=what.replace("(", r"\(")):
        scoop.build(str(d), quiet=True)


def test_scoop_yml_errors(tmp_path):
    d = project(tmp_path)
    (d / "scoop.yml").write_text("name: Bad_Name\nversion: 0.1.0\ndescription: x\nauthor: y\nsource: blocks.py\n")
    with pytest.raises(vanilla.ConfigError, match="not a package name"):
        scoop.build(str(d), quiet=True)
    (d / "scoop.yml").write_text("name: ok\nversion: one\ndescription: x\nauthor: y\nsource: blocks.py\n")
    with pytest.raises(vanilla.ConfigError, match="not a version"):
        scoop.build(str(d), quiet=True)
    (d / "scoop.yml").write_text("name: ok\nversion: 0.1.0\ndescription: x\nauthor: y\nsource: ../evil.py\n")
    with pytest.raises(vanilla.ConfigError, match="inside the package folder"):
        scoop.build(str(d), quiet=True)
    (d / "scoop.yml").write_text("name: ok\nversion: 0.1.0\nauthor: y\nsource: blocks.py\n")
    with pytest.raises(vanilla.ConfigError, match="no 'description'"):
        scoop.build(str(d), quiet=True)
    (d / "scoop.yml").write_text("name: ok\nversion: 0.1.0\ndescription: x\nauthor: y\nsource: blocks.py\nwhitepaper: javascript:alert(1)\n")
    with pytest.raises(vanilla.ConfigError, match="https://"):
        scoop.build(str(d), quiet=True)


def rezip(data, change):
    z = zipfile.ZipFile(io.BytesIO(data))
    files = {i.filename: z.read(i) for i in z.infolist()}
    change(files)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as out:
        for n, b in files.items():
            out.writestr(n, b)
    return buf.getvalue()


def test_damaged_packages_are_refused(tmp_path):
    data = open(scoop.build(str(project(tmp_path)), quiet=True), "rb").read()
    cases = {
        "checksum": lambda f: f.__setitem__("src/blocks.py", f["src/blocks.py"] + b"\n# changed\n"),
        "unexpected entry": lambda f: f.__setitem__("../../evil.py", b"x"),
        "list of blocks": lambda f: f.__setitem__("sop.json", json.dumps({**json.loads(f["sop.json"]), "blocks": []}).encode()),
    }
    for what, change in cases.items():
        p = tmp_path / f"bad-{what.replace(' ', '-')}.sop"
        p.write_bytes(rezip(data, change))
        with pytest.raises(vanilla.FormatError, match=what):
            scoop.pull(str(p), quiet=True)
    # code that would not pass the check, with every checksum right
    def evil(f):
        f["src/blocks.py"] = f["src/blocks.py"] + b"\nimport os\n"
        info = json.loads(f["sop.json"])
        info["files"]["src/blocks.py"] = _sop.sha256(f["src/blocks.py"])
        f["sop.json"] = json.dumps(info).encode()
    p = tmp_path / "evil.sop"
    p.write_bytes(rezip(data, evil))
    with pytest.raises(vanilla.FormatError, match="import os"):
        scoop.pull(str(p), quiet=True)
    assert scoop.installed() == {}


def test_a_saved_key_expires_after_two_weeks(tmp_path, monkeypatch):
    _store.save_key("someone", "k123")
    path = _store._cred_path()
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert scoop.whoami()[0] == "someone"
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 14 * 24 * 3600 - 60)
    assert scoop.whoami() is not None
    monkeypatch.setattr(time, "time", lambda: now + 14 * 24 * 3600 + 1)
    assert scoop.whoami() is None and not os.path.exists(path)


# -- a fake registry and a fake GitHub ---------------------------------------------------------------------------------------------
class Fake(http.server.BaseHTTPRequestHandler):
    files, calls, user, scopes = {}, [], "someone", "gist, public_repo"

    def log_message(self, *a):
        pass

    def reply(self, code, body=b"", headers=()):
        self.send_response(code)
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

    def do_GET(self):
        Fake.calls.append(("GET", self.path))
        if self.path == "/gh/user":
            return self.reply(200 if self.headers["Authorization"] == "Bearer good" else 401, {"login": Fake.user}, [("X-OAuth-Scopes", Fake.scopes)])
        if self.path.startswith("/gh/repos/yixuanxu-ai/scoop/issues/7/comments"):
            res = {"ok": True, "url": "http://registry/p/someone/test-blocks/0.1.0/"}
            return self.reply(200, [{"user": {"login": "someone"}, "body": "<!-- scoop:result {\"ok\": false} -->"},
                                    {"user": {"login": "github-actions[bot]"}, "body": f"<!-- scoop:result {json.dumps(res)} -->\nPublished"}])
        b = Fake.files.get(self.path)
        self.reply(200 if b is not None else 404, b or b"")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.calls.append(("POST", self.path, body))
        if self.path == "/gh/gists":
            return self.reply(201, {"id": "abc123def4567890abcd"})
        return self.reply(201, {"number": 7, "html_url": "http://github/issues/7"})

    def do_DELETE(self):
        Fake.calls.append(("DELETE", self.path))
        self.reply(204)


@pytest.fixture
def fake(monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("SCOOP_REGISTRY", url + "/reg/")
    monkeypatch.setenv("SCOOP_GITHUB_API", url + "/gh")
    Fake.files, Fake.calls = {}, []
    yield Fake
    server.shutdown()


def publish(fake, tmp_path, version="0.1.0"):
    data = open(scoop.build(str(project(tmp_path, version=version)), quiet=True), "rb").read()
    rel = f"files/someone/test-blocks/test-blocks-{version}.sop"
    meta = json.loads(fake.files.get("/reg/api/someone/test-blocks.json", b'{"versions": {}}'))
    meta["versions"][version] = {"sha256": _sop.sha256(data), "size": len(data), "file": rel}
    fake.files["/reg/api/someone/test-blocks.json"] = json.dumps(meta).encode()
    fake.files["/reg/" + rel] = data
    return data


def test_pull_from_the_registry(fake, tmp_path):
    publish(fake, tmp_path, "0.1.0")
    publish(fake, tmp_path, "0.2.0b1")
    pkg = scoop.pull("someone/test-blocks", quiet=True)
    assert pkg.version == "0.1.0", "without @version, the latest release (not a pre-release)"
    assert scoop.pull("someone/test-blocks@0.2.0b1", quiet=True).version == "0.2.0b1"
    assert scoop.installed() == {"someone/test-blocks": "0.2.0b1"}
    assert scoop.ConvBlock is scoop.get("someone/test-blocks@0.2.0b1").ConvBlock
    with pytest.raises(vanilla.ConfigError, match="no version 9.9.9"):
        scoop.pull("someone/test-blocks@9.9.9", quiet=True)
    with pytest.raises(vanilla.ConfigError, match="no package someone/nothing"):
        scoop.pull("someone/nothing", quiet=True)
    # a file that does not match the registry's hash is not installed
    fake.files["/reg/files/someone/test-blocks/test-blocks-0.1.0.sop"] += b"x"
    scoop.remove("someone/test-blocks")
    with pytest.raises(vanilla.FormatError, match="checksum"):
        scoop.pull("someone/test-blocks@0.1.0", quiet=True)


def test_login_and_upload(fake, tmp_path, monkeypatch, capsys):
    with pytest.raises(vanilla.ConfigError, match="refused the key"):
        scoop.login("bad", use_gh=False)
    fake.scopes = "gist"
    with pytest.raises(vanilla.ConfigError, match="lacks the public_repo"):
        scoop.login("good", use_gh=False)
    fake.scopes = "gist, repo"
    assert scoop.login("good", use_gh=False) == "someone" and scoop.whoami()[0] == "someone"
    d = project(tmp_path)
    scoop.build(str(d), quiet=True)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    res = scoop.upload(str(d / "dist"))
    out = capsys.readouterr().out
    assert res[0]["ok"] and "+ someone/test-blocks@0.1.0" in out and "Uploading test-blocks-0.1.0.sop" in out
    posts = [c for c in fake.calls if c[0] == "POST"]
    gist = posts[0][2]["files"]["test-blocks-0.1.0.sop.b64"]["content"]
    assert base64.b64decode(gist) == open(d / "dist" / "test-blocks-0.1.0.sop", "rb").read()
    issue = posts[1][2]
    assert issue["title"] == "publish someone/test-blocks@0.1.0" and "<!-- scoop:upload -->" in issue["body"]
    req = json.loads(issue["body"].split("```json\n")[1].split("\n```")[0])
    assert req["gist"] == "abc123def4567890abcd" and req["size"] == len(base64.b64decode(gist))
    assert ("DELETE", "/gh/gists/abc123def4567890abcd") in fake.calls, "the gist is deleted once published"
    # a published version is not uploaded again
    (tmp_path / "x").mkdir()
    publish(fake, tmp_path / "x", "0.1.0")
    with pytest.raises(vanilla.ConfigError, match="already published"):
        scoop.upload(str(d / "dist"))


def test_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli(["init", "my-blocks"]) == 0 and (tmp_path / "scoop.yml").exists()
    assert cli(["build"]) == 0 and (tmp_path / "dist" / "my-blocks-0.1.0.sop").exists()
    assert cli(["pull", "dist/my-blocks-0.1.0.sop"]) == 0
    assert cli(["list"]) == 0 and "local/my-blocks@0.1.0" in capsys.readouterr().out
    assert cli(["pull", "not a spec"]) == 1 and "is not a package" in capsys.readouterr().err
    assert cli(["whoami"]) == 1 and "ERR! not logged in" in capsys.readouterr().err
    assert cli(["pull", "dist/my-blocks-0.1.0.sop", "not a spec"]) == 1
    out = capsys.readouterr()
    assert "Successfully installed local/my-blocks@0.1.0" in out.out and "scoop pulled 1/2 packages." in out.out and "ERR!" in out.err
    assert sys.modules["vanilla.scoop"].ConvBlock
