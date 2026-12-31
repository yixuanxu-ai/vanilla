"""blocks: making, checking, pulling and uploading packages (against a local fake of the registry and of GitHub)."""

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
import vanilla.blocks as blocks
from vanilla.blocks import _blk, _store
from vanilla.blocks.cli import main as cli

BLOCKS = '''"""Test blocks."""

import vanilla.blocks as blocks


class ConvBlock(blocks.nn.Block):
    """Conv, BN, SiLU."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = blocks.nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride, bias=False)
        self.bn = blocks.nn.BatchNorm(out_ch)
        self.act = blocks.nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Residual(blocks.nn.Block):
    def __init__(self, ch):
        super().__init__()
        self.a = ConvBlock(ch, ch)

    def forward(self, x):
        return x + self.a(x)
'''


@pytest.fixture(autouse=True)
def blocks_home(tmp_path, monkeypatch):
    monkeypatch.setenv("VANILLA_BLOCKS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VANILLA_BLOCKS_CONFIG", str(tmp_path / "config"))
    for v in ("BLOCKS_API_KEY", "SCOOP_API_KEY", "SCOOP_REGISTRY", "VANILLA_SCOOP_HOME", "VANILLA_SCOOP_CONFIG"):
        monkeypatch.delenv(v, raising=False)
    _store._blocks_cache.clear()
    _store._loaded.clear()
    yield
    _store._blocks_cache.clear()
    _store._loaded.clear()


def project(tmp_path, name="test-blocks", version="0.1.0", code=BLOCKS, extra=""):
    d = tmp_path / f"{name}-{version}"
    d.mkdir()
    (d / "blocks.yml").write_text(f"name: {name}\nver: {version}\ndescription: Test blocks.\nauthor: Someone\nsource: blocks.py\n"
                                 f"license: MIT\nrepo: https://github.com/someone/{name}\n{extra}")
    (d / "blocks.py").write_text(code)
    (d / "README.md").write_text(f"# {name}\n")
    return d


def test_build_pull_and_use(tmp_path):
    d = project(tmp_path)
    out = blocks.build(str(d), quiet=True)
    assert out.replace(os.sep, "/").endswith("dist/test-blocks-0.1.0.blk") and (d / "build" / "test-blocks-0.1.0" / "src" / "blocks.py").exists()
    first = open(out, "rb").read()
    assert blocks.build(str(d), quiet=True) and open(out, "rb").read() == first, "builds are reproducible"
    pkg = blocks.pull(out, quiet=True)
    assert pkg.blocks == ["ConvBlock", "Residual"] and blocks.installed() == {"local/test-blocks": "0.1.0"}

    class M(nn.Model):
        def __init__(self):
            super().__init__(input=[3, 32, 32])
            self.a = blocks.ConvBlock(3, 8, stride=2)
            self.b = blocks.Residual(8)
            self.head = nn.DetectionHead(8, classes=2)

        def forward(self, x):
            return self.head(self.b(self.a(x)))

    m = M()
    m.save(str(tmp_path / "m.vn"), training=False)
    blocks.remove("local/test-blocks")
    assert blocks.installed() == {}
    again = vanilla.load(str(tmp_path / "m.vn"))           # a saved model does not need the package
    x = vanilla.randn(1, 3, 32, 32)
    np = pytest.importorskip("numpy")
    a, b = again.predict(x), m.predict(x)
    a, b = (a if isinstance(a, (list, tuple)) else [a]), (b if isinstance(b, (list, tuple)) else [b])
    assert all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(a, b))


def test_missing_and_ambiguous_blocks(tmp_path):
    with pytest.raises(vanilla.ConfigError, match="no pulled package has a block 'ConvBlock'"):
        blocks.ConvBlock
    assert not hasattr(blocks, "ConvBlock")
    blocks.pull(blocks.build(str(project(tmp_path, "one")), quiet=True), quiet=True)
    blocks.pull(blocks.build(str(project(tmp_path, "two")), quiet=True), quiet=True)
    with pytest.raises(vanilla.ConfigError, match="more than one pulled package") as e:
        blocks.ConvBlock
    assert 'blocks.get("local/one").ConvBlock' in e.value.fix
    assert blocks.get("local/two").ConvBlock is not blocks.get("local/one").ConvBlock


def test_blocks_nn_has_no_model():
    assert blocks.nn.Conv2D is nn.Conv2D and "Model" not in blocks.nn.__all__
    with pytest.raises(vanilla.ConfigError, match="no Model"):
        blocks.nn.Model


def test_the_checker_knows_every_layer():
    import types
    public = {n for n in dir(nn) if not n.startswith("_") and not isinstance(getattr(nn, n), types.ModuleType)} - {"Model", "ConfigError", "suggest"}
    assert public == _blk.NN_NAMES


@pytest.mark.parametrize("code, what", [
    ("import os\n", "`import os` is not allowed"),
    ("import vanilla.blocks as blocks\nx = blocks.subprocess\n", "`blocks.subprocess`"),
    ("import vanilla.blocks as blocks\ndef f():\n    return blocks._store\n", "private"),
    ("import typing\ndef f():\n    return typing.sys\n", "`typing.sys`"),
    ("def f(o, n):\n    return getattr(o, n)\n", "getattr"),
    ("x = eval('1')\n", "`eval`"),
    ("def f(x):\n    return x.__class__.__bases__\n", "internals"),
    ("def f():\n    return (i for i in []).gi_frame\n", "internals"),
    ("import vanilla.blocks as blocks\nclass M(blocks.nn.Model):\n    pass\n", "not models"),
    ("from vanilla import Model\n", "not models"),
    ("print('hi')\n", "top level"),
    ("import vanilla.blocks as blocks\ns = blocks\n", "may only be used"),
])
def test_the_checker_refuses(tmp_path, code, what):
    d = project(tmp_path, code=code + "\nimport vanilla.blocks as blocks\n\n\nclass Fine(blocks.nn.Block):\n    pass\n")
    with pytest.raises(vanilla.ConfigError, match=what.replace("(", r"\(")):
        blocks.build(str(d), quiet=True)


def test_blocks_yml_errors(tmp_path):
    d = project(tmp_path)
    (d / "blocks.yml").write_text("name: Bad_Name\nversion: 0.1.0\ndescription: x\nauthor: y\nsource: blocks.py\n")
    with pytest.raises(vanilla.ConfigError, match="not a package name"):
        blocks.build(str(d), quiet=True)
    (d / "blocks.yml").write_text("name: ok\nversion: one\ndescription: x\nauthor: y\nsource: blocks.py\n")
    with pytest.raises(vanilla.ConfigError, match="not a version"):
        blocks.build(str(d), quiet=True)
    (d / "blocks.yml").write_text("name: ok\nversion: 0.1.0\ndescription: x\nauthor: y\nsource: ../evil.py\n")
    with pytest.raises(vanilla.ConfigError, match="inside the package folder"):
        blocks.build(str(d), quiet=True)
    (d / "blocks.yml").write_text("name: ok\nversion: 0.1.0\nauthor: y\nsource: blocks.py\n")
    with pytest.raises(vanilla.ConfigError, match="no 'description'"):
        blocks.build(str(d), quiet=True)
    (d / "blocks.yml").write_text("name: ok\nversion: 0.1.0\ndescription: x\nauthor: y\nsource: blocks.py\nwhitepaper: javascript:alert(1)\n")
    with pytest.raises(vanilla.ConfigError, match="https://"):
        blocks.build(str(d), quiet=True)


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
    data = open(blocks.build(str(project(tmp_path)), quiet=True), "rb").read()
    cases = {
        "checksum": lambda f: f.__setitem__("src/blocks.py", f["src/blocks.py"] + b"\n# changed\n"),
        "unexpected entry": lambda f: f.__setitem__("../../evil.py", b"x"),
        "list of blocks": lambda f: f.__setitem__("sop.json", json.dumps({**json.loads(f["sop.json"]), "blocks": []}).encode()),
    }
    for what, change in cases.items():
        p = tmp_path / f"bad-{what.replace(' ', '-')}.blk"
        p.write_bytes(rezip(data, change))
        with pytest.raises(vanilla.FormatError, match=what):
            blocks.pull(str(p), quiet=True)
    # code that would not pass the check, with every checksum right
    def evil(f):
        f["src/blocks.py"] = f["src/blocks.py"] + b"\nimport os\n"
        info = json.loads(f["sop.json"])
        info["files"]["src/blocks.py"] = _blk.sha256(f["src/blocks.py"])
        f["sop.json"] = json.dumps(info).encode()
    p = tmp_path / "evil.blk"
    p.write_bytes(rezip(data, evil))
    with pytest.raises(vanilla.FormatError, match="import os"):
        blocks.pull(str(p), quiet=True)
    assert blocks.installed() == {}


def test_a_saved_key_expires_after_two_weeks(tmp_path, monkeypatch):
    _store.save_key("someone", "k123")
    path = _store._cred_path()
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert blocks.whoami()[0] == "someone"
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 14 * 24 * 3600 - 60)
    assert blocks.whoami() is not None
    monkeypatch.setattr(time, "time", lambda: now + 14 * 24 * 3600 + 1)
    assert blocks.whoami() is None and not os.path.exists(path)


# -- a fake registry (its files and its API) -----------------------------------------------------------------------------------
class Fake(http.server.BaseHTTPRequestHandler):
    files, calls = {}, []
    users = {"someone": "right password"}
    orgs = {"team": {"someone"}}

    def log_message(self, *a):
        pass

    def reply(self, code, body=b""):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

    def user(self):
        h = self.headers.get("Authorization") or ""
        return h[7:].split("-")[1] if h.startswith("Bearer key-") else None

    def do_GET(self):
        Fake.calls.append(("GET", self.path))
        if self.path == "/reg/api/me":
            u = self.user()
            return self.reply(200, {"ok": True, "name": u}) if u else self.reply(401, {"ok": False, "error": "not logged in."})
        b = Fake.files.get(self.path)
        self.reply(200 if b is not None else 404, b or b"")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        Fake.calls.append(("POST", self.path, body))
        if self.path == "/reg/api/login":
            if Fake.users.get(body.get("name")) != body.get("password"):
                return self.reply(401, {"ok": False, "error": "wrong name or password."})
            return self.reply(200, {"ok": True, "name": body["name"], "key": f"key-{body['name']}-1", "expires": time.time() + 14 * 86400})
        if self.path == "/reg/api/signup":
            if body["name"] in Fake.users:
                return self.reply(409, {"ok": False, "error": f"{body['name']} is taken."})
            Fake.users[body["name"]] = body["password"]
            return self.reply(200, {"ok": True, "name": body["name"], "key": f"key-{body['name']}-1", "expires": 0})
        u = self.user()
        if not u:
            return self.reply(401, {"ok": False, "error": "not logged in."})
        if self.path == "/reg/api/upload":
            pub = body["publisher"]
            if pub != u and u not in Fake.orgs.get(pub, ()):
                return self.reply(403, {"ok": False, "error": f"{u} cannot publish under {pub}.", "fix": f"ask an owner of {pub} to add you."})
            info, _ = _blk.unpack(base64.b64decode(body["package"]))
            return self.reply(200, {"ok": True, "url": f"http://registry/p/{pub}/{info['name']}/{info['version']}/"})
        if self.path == "/reg/api/rate":
            if body["package"].startswith(u + "/"):
                return self.reply(403, {"ok": False, "error": "publishers do not rate their own packages."})
            return self.reply(200, {"ok": True})
        self.reply(200, {"ok": True})


@pytest.fixture
def fake(monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("BLOCKS_REGISTRY", url + "/reg/")
    Fake.files, Fake.calls = {}, []
    yield Fake
    server.shutdown()


def publish(fake, tmp_path, version="0.1.0"):
    data = open(blocks.build(str(project(tmp_path, version=version)), quiet=True), "rb").read()
    rel = f"files/someone/test-blocks/test-blocks-{version}.blk"
    meta = json.loads(fake.files.get("/reg/api/someone/test-blocks.json", b'{"versions": {}}'))
    meta["versions"][version] = {"sha256": _blk.sha256(data), "size": len(data), "file": rel}
    fake.files["/reg/api/someone/test-blocks.json"] = json.dumps(meta).encode()
    fake.files["/reg/" + rel] = data
    return data


def test_pull_from_the_registry(fake, tmp_path):
    publish(fake, tmp_path, "0.1.0")
    publish(fake, tmp_path, "0.2.0b1")
    pkg = blocks.pull("someone/test-blocks", quiet=True)
    assert pkg.version == "0.1.0", "without @version, the latest release (not a pre-release)"
    assert blocks.pull("someone/test-blocks@0.2.0b1", quiet=True).version == "0.2.0b1"
    assert blocks.installed() == {"someone/test-blocks": "0.2.0b1"}
    assert blocks.ConvBlock is blocks.get("someone/test-blocks@0.2.0b1").ConvBlock
    with pytest.raises(vanilla.ConfigError, match="no version 9.9.9"):
        blocks.pull("someone/test-blocks@9.9.9", quiet=True)
    with pytest.raises(vanilla.ConfigError, match="no package someone/nothing"):
        blocks.pull("someone/nothing", quiet=True)
    # a file that does not match the registry's hash is not installed
    fake.files["/reg/files/someone/test-blocks/test-blocks-0.1.0.blk"] += b"x"
    blocks.remove("someone/test-blocks")
    with pytest.raises(vanilla.FormatError, match="checksum"):
        blocks.pull("someone/test-blocks@0.1.0", quiet=True)


def test_login_and_upload(fake, tmp_path, monkeypatch, capsys):
    with pytest.raises(vanilla.ConfigError, match="wrong name or password"):
        blocks.login(name="someone", password="nope")
    assert blocks.login(name="someone", password="right password") == "someone" and blocks.whoami()[0] == "someone"
    assert _store.saved_key()[1] == "key-someone-1"
    d = project(tmp_path)
    blocks.build(str(d), quiet=True)
    res = blocks.upload(str(d / "dist"))
    out = capsys.readouterr().out
    assert res[0]["ok"] and "+ someone/test-blocks@0.1.0" in out and "Uploading test-blocks-0.1.0.blk" in out
    req = [c for c in fake.calls if c[0] == "POST" and c[1] == "/reg/api/upload"][0][2]
    assert base64.b64decode(req["package"]) == open(d / "dist" / "test-blocks-0.1.0.blk", "rb").read()
    assert req["publisher"] == "someone" and req["media"] == []
    # a published version is not uploaded again
    (tmp_path / "x").mkdir()
    publish(fake, tmp_path / "x", "0.1.0")
    with pytest.raises(vanilla.ConfigError, match="already published"):
        blocks.upload(str(d / "dist"))
    # an API key from the account page works the same, and is checked first
    assert blocks.login("key-someone-2") == "someone"
    with pytest.raises(vanilla.ConfigError, match="refused the key"):
        blocks.login("bad")
    assert blocks.signup("newbie", "a long password") == "newbie" and blocks.whoami()[0] == "newbie"
    with pytest.raises(vanilla.ConfigError, match="taken"):
        blocks.signup("newbie", "a long password")
    blocks.logout()
    assert blocks.whoami() is None


def test_rate(fake, tmp_path):
    _store.save_key("someone", "key-someone-1")
    publish(fake, tmp_path, "0.1.0")
    assert blocks.rate("other/pkg", 4, "Fast.", quiet=True)["ok"]
    req = [c for c in fake.calls if c[1] == "/reg/api/rate"][0][2]
    assert req == {"package": "other/pkg", "stars": 4, "review": "Fast."}
    with pytest.raises(vanilla.ConfigError, match="their own packages"):
        blocks.rate("someone/test-blocks", 5, quiet=True)
    with pytest.raises(vanilla.ConfigError, match="not a rating"):
        blocks.rate("other/pkg", 6, quiet=True)


def test_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli(["init", "my-blocks"]) == 0 and (tmp_path / "blocks.yml").exists()
    assert cli(["build"]) == 0 and (tmp_path / "dist" / "my-blocks-0.1.0.blk").exists()
    assert cli(["pull", "dist/my-blocks-0.1.0.blk"]) == 0
    assert cli(["list"]) == 0 and "local/my-blocks@0.1.0" in capsys.readouterr().out
    assert cli(["pull", "not a spec"]) == 1 and "is not a package" in capsys.readouterr().err
    assert cli(["whoami"]) == 1 and "ERR! not logged in" in capsys.readouterr().err
    assert cli(["pull", "dist/my-blocks-0.1.0.blk", "not a spec"]) == 1
    out = capsys.readouterr()
    assert "Successfully installed local/my-blocks@0.1.0" in out.out and "blocks pulled 1/2 packages." in out.out and "ERR!" in out.err
    assert sys.modules["vanilla.blocks"].ConvBlock


# -- the old name (scoop, pyvanilla 0.3.0) still works -------------------------------------------------------------------------

OLD_BLOCKS = BLOCKS.replace("import vanilla.blocks as blocks", "import vanilla.scoop as scoop").replace("blocks.nn.", "scoop.nn.")


def test_old_import_name_is_the_same_module():
    import vanilla.scoop as scoop
    from vanilla.scoop import nn as old_nn
    assert scoop is blocks and old_nn is blocks.nn


def test_packages_written_for_scoop_build_pull_and_run(tmp_path):
    # every package published with vanilla 0.3 imports vanilla.scoop
    d = project(tmp_path, code=OLD_BLOCKS)
    (d / "blocks.yml").rename(d / "scoop.yml")
    out = blocks.build(str(d), quiet=True)
    sop = out[:-4] + ".sop"
    os.rename(out, sop)                 # as vanilla 0.3 named it
    pkg = blocks.pull(sop, quiet=True)
    assert set(pkg.blocks) == {"ConvBlock", "Residual"}
    y = blocks.ConvBlock(3, 8, stride=2)(vanilla.randn(1, 3, 16, 16))
    assert y.shape == (1, 8, 8, 8)


def test_old_variables_and_folders(tmp_path, monkeypatch):
    from vanilla.blocks import _net
    monkeypatch.setenv("SCOOP_REGISTRY", "https://old.example/")
    assert _net.registry() == "https://old.example/"
    monkeypatch.setenv("BLOCKS_REGISTRY", "https://new.example")
    assert _net.registry() == "https://new.example/"            # the new name wins
    monkeypatch.delenv("VANILLA_BLOCKS_HOME")
    monkeypatch.setenv("VANILLA_SCOOP_HOME", str(tmp_path / "old-home"))
    assert _store.home() == str(tmp_path / "old-home")
    # the default folder: an old one moves to the new name, with what is in it
    monkeypatch.delenv("VANILLA_SCOOP_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user" / "share"))
    if sys.platform not in ("win32", "darwin"):
        old = tmp_path / "user" / "share" / "vanilla" / "scoop"
        old.mkdir(parents=True)
        (old / "index.json").write_text("{}")
        assert _store.home() == str(tmp_path / "user" / "share" / "vanilla" / "blocks")
        assert (tmp_path / "user" / "share" / "vanilla" / "blocks" / "index.json").exists() and not old.exists()


def test_old_command_says_its_new_name(capsys):
    from vanilla.blocks.cli import old_main
    assert old_main([]) == 0
    assert "scoop is now called blocks" in capsys.readouterr().err


def test_every_way_of_naming_the_old_module_passes_the_check():
    for head, use in (("import vanilla.scoop as scoop", "scoop.nn"), ("from vanilla import scoop", "scoop.nn"),
                      ("from vanilla.scoop import nn", "nn")):
        code = f"{head}\n\n\nclass B({use}.Block):\n    def __init__(self):\n        super().__init__()\n        self.c = {use}.Conv2D(3, 3, kernel_size=1)\n\n    def forward(self, x):\n        return self.c(x)\n"
        assert [b["name"] for b in _blk.check_source(code, "b.py", set())] == ["B"], head


# -- updates, pictures, organizations --------------------------------------------------------------------------------------------
def png(w=64, h=64):
    import struct
    import zlib

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    raw = b"".join(b"\0" + b"\x80\x40\x20" * w for _ in range(h))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def test_update_pulls_the_newest_version(fake, tmp_path, capsys):
    publish(fake, tmp_path, "0.1.0")
    blocks.pull("someone/test-blocks", quiet=True)
    assert blocks.outdated() == {}
    assert blocks.update(quiet=True) == {}
    (tmp_path / "b").mkdir()
    publish(fake, tmp_path / "b", "0.2.0")
    (tmp_path / "c").mkdir()
    publish(fake, tmp_path / "c", "0.3.0rc1")
    assert blocks.outdated() == {"someone/test-blocks": ("0.1.0", "0.2.0")}
    assert blocks.outdated(pre=True) == {"someone/test-blocks": ("0.1.0", "0.3.0rc1")}
    assert blocks.update("someone/test-blocks", quiet=True) == {"someone/test-blocks": ("0.1.0", "0.2.0")}
    assert blocks.installed() == {"someone/test-blocks": "0.2.0"}
    with pytest.raises(vanilla.ConfigError, match="is not pulled"):
        blocks.update("someone/other", quiet=True)
    # going back needs no download: the old version stays on disk
    n = len(fake.calls)
    blocks.pull("someone/test-blocks@0.1.0", quiet=True)
    assert not [c for c in fake.calls[n:] if c[1].endswith(".blk")]
    assert cli(["outdated"]) == 0 and "0.2.0" in capsys.readouterr().out
    assert cli(["update"]) == 0 and "someone/test-blocks: 0.1.0 -> 0.2.0" in capsys.readouterr().out


def test_pictures_are_checked_and_uploaded_beside_the_package(fake, tmp_path, monkeypatch):
    d = project(tmp_path, extra="logo: logo.png\nimages: [media/one.png, media/two.png]\n")
    (d / "media").mkdir()
    (d / "logo.png").write_bytes(png())
    (d / "media" / "one.png").write_bytes(png(320, 200))
    (d / "media" / "two.png").write_bytes(b"not a picture")
    with pytest.raises(vanilla.ConfigError, match="not a PNG, JPEG or WebP"):
        blocks.build(str(d), quiet=True)
    (d / "media" / "two.png").write_bytes(png(17, 4097))
    with pytest.raises(vanilla.ConfigError, match="16 to 4096 pixels"):
        blocks.build(str(d), quiet=True)
    (d / "media" / "two.png").write_bytes(png(640, 400))
    out = blocks.build(str(d), quiet=True)
    assert sorted(os.listdir(d / "dist" / "test-blocks-0.1.0.media")) == ["image-1.png", "image-2.png", "logo.png"]
    info, _ = _blk.unpack(open(out, "rb").read())
    assert "logo" not in info and "images" not in info, "pictures stay out of the package: the same .blk with or without them"
    assert _blk.picture(png(320, 200)) == ("png", 320, 200)
    _store.save_key("someone", "key-someone-1")
    blocks.upload(str(d / "dist"), quiet=True)
    req = [c for c in fake.calls if c[1] == "/reg/api/upload"][0][2]
    assert {m["file"] for m in req["media"]} == {"logo.png", "image-1.png", "image-2.png"}
    assert base64.b64decode([m for m in req["media"] if m["file"] == "logo.png"][0]["data"]) == png()
    for bad in ("logo: ../logo.png\n", "logo: logo.gif\n", "images: [" + ", ".join(f"m{i}.png" for i in range(7)) + "]\n"):
        (tmp_path / "bad").mkdir()
        with pytest.raises(vanilla.ConfigError):
            blocks.build(str(project(tmp_path / "bad", extra=bad)), quiet=True)
        import shutil
        shutil.rmtree(tmp_path / "bad")


def test_upload_as_an_organization(fake, tmp_path, monkeypatch):
    d = project(tmp_path)
    blocks.build(str(d), quiet=True)
    _store.save_key("someone", "key-someone-1")
    with pytest.raises(vanilla.ConfigError, match="cannot publish under other-team"):
        blocks.upload(str(d / "dist"), org="other-team", quiet=True)
    blocks.upload(str(d / "dist"), org="Team", quiet=True)
    req = [c for c in fake.calls if c[1] == "/reg/api/upload"][-1][2]
    assert req["publisher"] == "team"


def test_thumbnails_from_a_folder(tmp_path):
    d = project(tmp_path, extra="logo: icon.png\nthumbnails: shots/\n")
    (d / "icon.png").write_bytes(png())
    (d / "shots").mkdir()
    for n in ("b-results.png", "a-diagram.png"):
        (d / "shots" / n).write_bytes(png(320, 200))
    (d / "shots" / "notes.txt").write_text("not a picture")
    blocks.build(str(d), quiet=True)
    assert sorted(os.listdir(d / "dist" / "test-blocks-0.1.0.media")) == ["image-1.png", "image-2.png", "logo.png"]
    meta = _blk.metadata(_blk.parse_yml((d / "blocks.yml").read_text()))
    assert meta["thumbnail_folder"] == "shots"
    for i in range(5):
        (d / "shots" / f"c{i}.png").write_bytes(png())
    with pytest.raises(vanilla.ConfigError, match="has 7 pictures; at most 6"):
        blocks.build(str(d), quiet=True)
    (tmp_path / "e").mkdir()
    with pytest.raises(vanilla.ConfigError, match="not a folder"):
        blocks.build(str(project(tmp_path / "e", extra="thumbnails: nowhere/\n")), quiet=True)
    with pytest.raises(_blk.PackageError, match="both `thumbnails` and `images`"):
        _blk.metadata(dict(_blk.parse_yml((d / "blocks.yml").read_text()), images=["x.png"]))
