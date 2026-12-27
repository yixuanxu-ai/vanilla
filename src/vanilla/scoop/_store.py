"""Where scoop keeps pulled packages and the saved login, and how a pulled package becomes importable."""

import importlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import types

from ..errors import ConfigError, FormatError
from . import _sop

KEY_LIFETIME = 14 * 24 * 3600          # a saved key is forgotten after two weeks


def _base(kind):
    if kind == "data" and os.environ.get("VANILLA_SCOOP_HOME"):
        return os.environ["VANILLA_SCOOP_HOME"]
    if kind == "config" and os.environ.get("VANILLA_SCOOP_CONFIG"):
        return os.environ["VANILLA_SCOOP_CONFIG"]
    home = os.path.expanduser("~")
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA" if kind == "data" else "APPDATA") or os.path.join(home, "AppData", "Local")
    elif sys.platform == "darwin":
        root = os.path.join(home, "Library", "Application Support")
    else:
        root = os.environ.get("XDG_DATA_HOME" if kind == "data" else "XDG_CONFIG_HOME") or \
            os.path.join(home, ".local", "share" if kind == "data" else ".config")
    return os.path.join(root, "vanilla", "scoop")


def home():
    return _base("data")


def _write_json(path, obj, private=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o644)
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except ValueError:
        raise FormatError(f"{path} is damaged.", None, f"delete it: {path}") from None


# -- the saved login ------------------------------------------------------------------------------------------------------------
def _cred_path():
    return os.path.join(_base("config"), "credentials.json")


def save_key(user, key):
    now = int(time.time())
    _write_json(_cred_path(), {"user": user, "key": key, "saved": now, "expires": now + KEY_LIFETIME}, private=True)
    return now + KEY_LIFETIME


def saved_key():
    """(user, key, expires) or None. An expired key is deleted."""
    c = _read_json(_cred_path(), None)
    if not c:
        return None
    if time.time() >= c.get("expires", 0):
        forget_key()
        return "expired"
    return c["user"], c["key"], c["expires"]


def forget_key():
    try:
        os.remove(_cred_path())
        return True
    except FileNotFoundError:
        return False


# -- pulled packages ------------------------------------------------------------------------------------------------------------
def split_spec(spec):
    """'publisher/package@version' -> (publisher, package, version or None)."""
    m = re.fullmatch(r"\s*([A-Za-z0-9-]+)/([a-z0-9-]+)(?:@([0-9a-z.]+))?\s*", spec or "")
    if not m:
        raise ConfigError(f"{spec!r} is not a package.", "packages are written publisher/package, optionally @version.",
                          "for example: scoop pull yixuanxu-ai/conv-blocks@0.1.0")
    pub, name, ver = m.group(1).lower(), m.group(2), m.group(3)
    if not _sop.PUBLISHER.fullmatch(pub) and pub != "local":
        raise ConfigError(f"{pub!r} is not a publisher name.")
    if ver:
        try:
            _sop.version_key(ver)
        except _sop.SopError as e:
            raise ConfigError(e.message, e.why, e.fix) from None
    return pub, name, ver


def _dir(pub, name, ver):
    return os.path.join(home(), "packages", pub, name, ver)


def _index_path():
    return os.path.join(home(), "installed.json")


def installed():
    """{'publisher/package': version} of the versions scoop.<Block> uses."""
    return _read_json(_index_path(), {})


def install(pub, name, ver, data):
    """Check a .sop and unpack it into the store; it becomes the version in use."""
    info, files = _sop.unpack(data)
    if info["name"] != name or info["version"] != ver:
        raise FormatError(f"the file is {info['name']}@{info['version']}, not {name}@{ver}.")
    target = _dir(pub, name, ver)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = tempfile.mkdtemp(dir=os.path.dirname(target), prefix=".pull-")
    try:
        for n, b in files.items():
            p = os.path.join(tmp, *n.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(b)
        with open(os.path.join(tmp, "sop.json"), "w") as f:
            json.dump(info, f, indent=1, sort_keys=True)
        if os.path.exists(target):
            shutil.rmtree(target)
        os.replace(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    idx = installed()
    idx[f"{pub}/{name}"] = ver
    _write_json(_index_path(), idx)
    _blocks_cache.clear()
    return info


def remove(pub, name, ver=None):
    idx = installed()
    key = f"{pub}/{name}"
    root = os.path.join(home(), "packages", pub, name)
    if ver:
        shutil.rmtree(os.path.join(root, ver), ignore_errors=True)
        if idx.get(key) == ver:
            left = sorted((v for v in (os.listdir(root) if os.path.isdir(root) else []) if not v.startswith(".")), key=_sop.version_key)
            if left:
                idx[key] = left[-1]
            else:
                idx.pop(key)
    else:
        shutil.rmtree(root, ignore_errors=True)
        idx.pop(key, None)
    _write_json(_index_path(), idx)
    _blocks_cache.clear()


def info_of(pub, name, ver):
    return _read_json(os.path.join(_dir(pub, name, ver), "sop.json"), None)


_blocks_cache = {}


def block_owners(block):
    """The installed packages (in use) that define `block`: [(pub, name, ver)]."""
    if not _blocks_cache:
        for key, ver in installed().items():
            pub, name = key.split("/")
            info = info_of(pub, name, ver)
            for b in (info or {}).get("blocks", []):
                _blocks_cache.setdefault(b["name"], []).append((pub, name, ver))
        _blocks_cache.setdefault("", [])
    return _blocks_cache.get(block, [])


class Package(types.SimpleNamespace):
    """A pulled package: its blocks are attributes."""

    def __repr__(self):
        return f"<scoop package {self.publisher}/{self.name}@{self.version}: {', '.join(self.blocks)}>"


_loaded = {}


def load(pub, name, ver):
    key = (pub, name, ver)
    if key in _loaded:
        return _loaded[key]
    root = _dir(pub, name, ver)
    info = info_of(pub, name, ver)
    if info is None:
        raise ConfigError(f"{pub}/{name}@{ver} is not pulled.", None, f"scoop pull {pub}/{name}@{ver}")
    for n, h in info["files"].items():                       # the files are as pulled
        with open(os.path.join(root, *n.split("/")), "rb") as f:
            if _sop.sha256(f.read()) != h:
                raise FormatError(f"{pub}/{name}@{ver}: {n} was changed after it was pulled.", None, f"pull it again: scoop pull {pub}/{name}@{ver}")
    return _loaded.setdefault(key, import_sources(os.path.join(root, "src"), info, f"{pub}/{name}@{ver}", (pub, name, ver)))


def import_sources(src, info, label, ident):
    """Import a package's sources as one Python package, so `from . import x` works between them."""
    from .. import nn
    base = "vanilla.scoop._pkg_" + re.sub(r"\W", "_", "__".join(ident))
    pkg = types.ModuleType(base, f"scoop package {label}")
    pkg.__path__, pkg.__package__ = [src], base
    sys.modules[base] = pkg
    classes = {}
    try:
        for b in info["blocks"]:
            mod = importlib.import_module(f"{base}.{b['file'][:-3].replace('/', '.')}")
            cls = getattr(mod, b["name"], None)
            if not (isinstance(cls, type) and issubclass(cls, nn.Block)) or issubclass(cls, nn.Model):
                raise FormatError(f"{label}: {b['name']} is not a scoop.nn.Block.")
            classes[b["name"]] = cls
    except FormatError:
        raise
    except Exception as e:
        for m in [m for m in sys.modules if m == base or m.startswith(base + ".")]:
            del sys.modules[m]
        raise ConfigError(f"{label} could not be imported: {type(e).__name__}: {e}", None, None) from e
    pub, name, ver = ident
    return Package(publisher=pub, name=name, version=ver, blocks=list(classes), **classes)
