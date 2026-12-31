"""blocks: vanilla's package manager for blocks (layers), with a registry at https://yixuanxu-ai.github.io/blocks/.

Make a package:

    import vanilla.blocks as blocks

    class ConvBlock(blocks.nn.Block):
        def __init__(self, in_ch, out_ch): ...
        def forward(self, x): ...

then `blocks build` and `blocks upload dist/`. Use one:

    blocks pull publisher/package@version          # in a terminal, once
    block = blocks.ConvBlock(3, 16)                 # in a script
"""

import getpass
import json
import os
import shutil
import subprocess
import sys
import time

from .._version import __version__
from ..errors import ConfigError, FormatError, suggest
import contextlib

from . import _net, _out, _blk, _store, nn
from ._out import say
from ._store import Package

__all__ = ["nn", "pull", "get", "installed", "outdated", "update", "rate", "remove", "search", "init", "build", "upload", "login", "logout", "whoami",
           "Package"]

KEY_URL = "https://github.com/settings/tokens/new?scopes=gist,public_repo&description=blocks"


@contextlib.contextmanager
def _quiet(on):
    before, _out.quiet = _out.quiet, bool(on) or _out.quiet
    try:
        yield
    finally:
        _out.quiet = before


def _home_short(path):
    h = os.path.expanduser("~")
    return "~" + path[len(h):] if path.startswith(h) else path


def _blk_error(e, kind=ConfigError):
    return kind(e.message, e.why, e.fix)


# -- using packages -------------------------------------------------------------------------------------------------------------
class _NoBlock(ConfigError, AttributeError):
    pass


def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(name)
    owners = _store.block_owners(name)
    if len(owners) == 1:
        return getattr(_store.load(*owners[0]), name)
    if owners:
        which = ", ".join(f"{p}/{n}" for p, n, _ in owners)
        raise _NoBlock(f"{name} is in more than one pulled package: {which}.", "blocks.<Block> needs one owner.",
                       f"say which: blocks.get(\"{owners[0][0]}/{owners[0][1]}\").{name}")
    known = sorted({b for b in _store._blocks_cache if b} | set(__all__))
    s = suggest(name, known)
    raise _NoBlock(f"no pulled package has a block {name!r}.", "blocks.<Block> finds blocks in the packages you pulled.",
                   f"did you mean blocks.{s}?" if s else f"find one at {_net.registry()}search.html?q={name}, then: blocks pull publisher/package")


def get(spec):
    """A pulled package by 'publisher/package' (the version in use) or 'publisher/package@version'."""
    pub, name, ver = _store.split_spec(spec)
    ver = ver or _store.installed().get(f"{pub}/{name}")
    if not ver or _store.info_of(pub, name, ver) is None:
        raise ConfigError(f"{spec} is not pulled.", None, f"blocks pull {spec}")
    return _store.load(pub, name, ver)


def installed():
    """{'publisher/package': version} of the pulled packages in use."""
    return dict(_store.installed())


def _versions(pub, name):
    try:
        return json.loads(_net.fetch(f"{_net.registry()}api/{pub}/{name}.json"))
    except _net.NetError as e:
        if e.status == 404:
            return None
        raise


def _check_requirement(info):
    req = info.get("vanilla")
    if not req:
        return
    op, want = req[:2], tuple(int(x) for x in req[2:].split("."))
    have = tuple(int(x) for x in __version__.split("b")[0].split("rc")[0].split("a")[0].split(".")[: len(want)])
    ok = {">=": have >= want, "==": have == want, "~=": have >= want and have[:len(want) - 1] == want[:len(want) - 1]}[op]
    if not ok:
        raise ConfigError(f"{info['name']}@{info['version']} needs vanilla {req}; this is {__version__}.", None, "pip install -U pyvanilla")


def pull(spec, quiet=False):
    """Download, check and install a package: 'publisher/package', 'publisher/package@version', or a .blk file for testing.
    Returns the package; its blocks are then blocks.<Block> too."""
    with _quiet(quiet):
        return _pull(spec)


def _pull(spec):
    if str(spec).endswith((".blk", ".sop")) and os.path.exists(spec):
        say(f"Processing {spec}")
        with open(spec, "rb") as f:
            data = f.read()
        try:
            info, _ = _blk.unpack(data)
        except _blk.PackageError as e:
            raise _blk_error(e, FormatError) from None
        pub, name, ver = "local", info["name"], info["version"]
    else:
        pub, name, ver = _store.split_spec(spec)
        meta = _versions(pub, name)
        if meta is None:
            raise ConfigError(f"the registry has no package {pub}/{name}.", None, f"search it: {_net.registry()}search.html?q={name}")
        vs = meta.get("versions", {})
        if ver is None:
            ver = _newest(meta)
            if ver is None:
                raise ConfigError(f"{pub}/{name} has no version to pull.")
        elif ver not in vs:
            have = ", ".join(sorted(vs, key=_blk.version_key, reverse=True)[:8])
            raise ConfigError(f"{pub}/{name} has no version {ver}.", f"it has {have}." if have else None, f"blocks pull {pub}/{name}")
        rec = vs[ver]
        old = _store.info_of(pub, name, ver)
        if old is not None and old.get("_sha256") == rec["sha256"]:
            idx = _store.installed()
            if idx.get(f"{pub}/{name}") != ver:
                idx[f"{pub}/{name}"] = ver
                _store._write_json(_store._index_path(), idx)
                _store._blocks_cache.clear()
            say(f"Requirement already satisfied: {pub}/{name}@{ver} in {_home_short(_store.home())}")
            return _store.load(pub, name, ver)
        say(f"Collecting {pub}/{name}@{ver}")
        say(f"  Downloading {os.path.basename(rec['file'])} ({_out.size(rec['size'])})")
        bar = _out.Bar(rec["size"])
        data = None
        # the registry's copy on GitHub's releases counts downloads (the registry's top and trending lists); the checksum below is
        # what makes any copy safe, so the website's copy is the fallback
        dl = rec.get("download") or ""
        if dl.startswith(f"https://github.com/{_net.repo()}/releases/download/"):
            try:
                data = _net.fetch(dl, limit=_blk.MAX_PACKAGE, progress=bar.update)
            except _net.NetError:
                data = None
            if data is not None and (len(data) != rec["size"] or _blk.sha256(data) != rec["sha256"]):
                data = None
        if data is None:
            data = _net.fetch(_net.registry() + rec["file"], limit=_blk.MAX_PACKAGE, progress=bar.update)
        bar.close()
        if len(data) != rec["size"] or _blk.sha256(data) != rec["sha256"]:
            raise FormatError(f"the download of {pub}/{name}@{ver} does not match the registry's checksum.", "it was damaged or changed on the way.",
                              "try again; if it keeps failing, open an issue at github.com/" + _net.repo())
        say(f"  Verifying sha256 {dim_ok()}")
    try:
        checked = _blk.unpack(data)[0]
        n = len(checked["blocks"])
        say(f"  Checking the code {dim_ok(str(n) + ' block' + ('s' if n != 1 else ''))}")
        _check_requirement(checked)
        say(f"Installing collected packages: {pub}/{name}")
        info = _store.install(pub, name, ver, data)
    except _blk.PackageError as e:
        raise _blk_error(e, FormatError) from None
    info["_sha256"] = _blk.sha256(data)
    _store._write_json(os.path.join(_store._dir(pub, name, ver), "sop.json"), info)
    pkg = _store.load(pub, name, ver)
    say(_out.green(f"Successfully installed {pub}/{name}@{ver}"))
    say(_out.dim("  use: ") + ", ".join(f"blocks.{b}" for b in pkg.blocks))
    return pkg


def _newest(meta, pre=False):
    """The version `blocks pull publisher/package` picks: the newest stable one that is not yanked (or pre-release, if `pre`)."""
    vs = meta.get("versions", {})
    live = [v for v in vs if not vs[v].get("yanked")]
    pick = live if pre else ([v for v in live if not _blk.is_pre(v)] or live)
    return max(pick, key=_blk.version_key) if pick else None


def outdated(pre=False):
    """{'publisher/package': (version in use, newest version)} of the pulled packages the registry has a newer version of.
    Packages pulled from a file (local/...) are left out."""
    out = {}
    for k, have in sorted(_store.installed().items()):
        pub, name = k.split("/")
        if pub == "local":
            continue
        meta = _versions(pub, name)
        new = _newest(meta, pre) if meta else None
        if new and _blk.version_key(new) > _blk.version_key(have):
            out[k] = (have, new)
    return out


def update(spec=None, pre=False, quiet=False):
    """Pull the newest version of pulled packages: all of them, or `spec` ('publisher/package', or a list of them). The old version stays
    on disk, so `blocks pull publisher/package@<old>` goes back without a download. Returns {'publisher/package': (old, new)} of what changed."""
    with _quiet(quiet):
        want = None if spec is None else {_store.split_spec(s)[0] + "/" + _store.split_spec(s)[1] for s in ([spec] if isinstance(spec, str) else spec)}
        have = _store.installed()
        if want:
            missing = sorted(want - set(have))
            if missing:
                raise ConfigError(f"{missing[0]} is not pulled.", None, f"pull it: blocks pull {missing[0]}")
        todo = {k: v for k, v in outdated(pre).items() if want is None or k in want}
        if not todo:
            say("Everything is up to date.")
        for k, (old, new) in todo.items():
            say(f"Updating {k}: {old} -> {new}")
            _pull(f"{k}@{new}")
        return todo


def dim_ok(note=None):
    return "... " + _out.green("ok") + (_out.dim(f" ({note})") if note else "")


def remove(spec):
    """Remove a pulled package (every version, or the one given)."""
    pub, name, ver = _store.split_spec(spec)
    if f"{pub}/{name}" not in _store.installed() and not ver:
        raise ConfigError(f"{pub}/{name} is not pulled.")
    _store.remove(pub, name, ver)


def search(text=""):
    """Packages in the registry whose name, description or blocks contain `text`."""
    rows = json.loads(_net.fetch(f"{_net.registry()}api/index.json"))
    t = text.lower()
    return [r for r in rows if not t or t in r["name"] or t in f"{r['publisher']}/{r['name']}" or t in r.get("description", "").lower()
            or any(t in b.lower() for b in r.get("blocks", []))]


# -- making packages --------------------------------------------------------------------------------------------------------------
_YML = """# blocks.yml: what `blocks build` puts in the package. https://yixuanxu-ai.github.io/blocks/help.html
name: {name}
version: 0.1.0
description: A convolution, batch normalisation and SiLU in one block.
author: Your Name
source: blocks.py           # or a list:  source: [blocks.py, more.py]
license: MIT
repo: https://github.com/you/{name}
# whitepaper: https://arxiv.org/abs/...
# keywords: [conv, detection]
# logo: logo.png            # shown beside the package in the registry's lists (PNG, JPEG or WebP, square, at most 512 KiB)
# images: [media/diagram.png, media/results.png]   # up to 6 pictures for the package's page
"""

_BLOCKS = '''import vanilla.blocks as blocks


class ConvBlock(blocks.nn.Block):
    """A 3x3 convolution, batch normalisation and SiLU."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = blocks.nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride, bias=False)
        self.bn = blocks.nn.BatchNorm(out_ch)
        self.act = blocks.nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
'''


def init(name, path="."):
    """Start a package: blocks.yml, blocks.py and README.md in `path` (nothing is overwritten)."""
    if not _blk.NAME.fullmatch(name):
        raise ConfigError(f"{name!r} is not a package name.", "names are lower case letters, digits and dashes.", "for example: conv-blocks")
    os.makedirs(path, exist_ok=True)
    made = []
    for f, text in (("blocks.yml", _YML.format(name=name)), ("blocks.py", _BLOCKS),
                    ("README.md", f"# {name}\n\nWhat the blocks are for, and an example.\n\n```python\nimport vanilla.blocks as blocks\n\n"
                                  f"block = blocks.ConvBlock(3, 16)\n```\n")):
        p = os.path.join(path, f)
        if not os.path.exists(p):
            with open(p, "w") as fh:
                fh.write(text)
            made.append(f)
    return made


def _read_project(path):
    yml = os.path.join(path, "blocks.yml")
    if not os.path.exists(yml) and os.path.exists(os.path.join(path, "scoop.yml")):
        # a package started in vanilla 0.3, when the tool was called scoop
        yml = os.path.join(path, "scoop.yml")
        _out.warn("scoop.yml is read as blocks.yml (the tool is called blocks now); rename it: mv scoop.yml blocks.yml")
    if not os.path.exists(yml):
        raise ConfigError(f"there is no blocks.yml in {os.path.abspath(path)}.", "blocks build packs the folder that has one.",
                          "start one: blocks init <name>")
    with open(yml, encoding="utf-8") as f:
        text = f.read()
    try:
        meta = _blk.metadata(_blk.parse_yml(text))
    except _blk.PackageError as e:
        raise _blk_error(e) from None
    root = os.path.realpath(path)
    sources = {}
    for s in meta["source"]:
        p = os.path.realpath(os.path.join(root, *s.split("/")))
        if not p.startswith(root + os.sep):
            raise ConfigError(f"source {s} is outside the package folder.")
        if not os.path.isfile(p):
            raise ConfigError(f"source {s} does not exist.", f"blocks.yml lists it; looked in {root}.")
        with open(p, "rb") as f:
            sources[s] = f.read()

    def optional(name):
        p = os.path.join(root, name)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                return f.read()
        return None

    readme = meta.get("readme")
    if readme and not os.path.isfile(os.path.join(root, readme)):
        raise ConfigError(f"readme {readme} does not exist.")
    # the logo and the pictures for the package's page, checked now as the registry will check them
    media = {}
    for name, rel in _blk.media_names(meta).items():
        p = os.path.realpath(os.path.join(root, *rel.split("/")))
        if not p.startswith(root + os.sep) or not os.path.isfile(p):
            raise ConfigError(f"{rel} does not exist.", f"blocks.yml lists it; looked in {root}.")
        with open(p, "rb") as f:
            media[name] = f.read()
        try:
            _blk.picture(media[name], rel)
        except _blk.PackageError as e:
            raise _blk_error(e) from None
    meta["_media"] = media
    return meta, sources, optional(readme or "README.md"), optional("LICENSE")


def build(path=".", quiet=False):
    """Check and pack the package in `path`: build/<name>-<version>/ holds the files, dist/<name>-<version>.blk the package.
    Returns the .blk's path."""
    with _quiet(quiet):
        return _build(path)


def _build(path):
    meta, sources, readme, lic = _read_project(path)
    media = meta.pop("_media")
    say(f"Building {meta['name']}@{meta['version']} from {os.path.join(path, 'blocks.yml')}")
    try:
        data, info = _blk.pack(meta, sources, readme, lic)
    except _blk.PackageError as e:
        raise _blk_error(e) from None
    # import it, as `blocks pull` will: the blocks must be real blocks.nn.Blocks
    try:
        _store.import_sources(os.path.realpath(path), info, meta["name"], ("build", meta["name"], meta["version"]))
    finally:
        for m in [m for m in sys.modules if m.startswith("vanilla.blocks._pkg_build__")]:
            del sys.modules[m]
    stem = f"{meta['name']}-{meta['version']}"
    tree = os.path.join(path, "build", stem)
    if os.path.isdir(tree):
        shutil.rmtree(tree)
    for n, b in [*((f"src/{s}", c) for s, c in sources.items()), ("sop.json", json.dumps(info, indent=1, sort_keys=True).encode()),
                 *((("README.md", readme),) if readme is not None else ()), *((("LICENSE", lic),) if lic is not None else ())]:
        p = os.path.join(tree, *n.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b)
    os.makedirs(os.path.join(path, "dist"), exist_ok=True)
    out = os.path.join(path, "dist", stem + ".blk")
    with open(out + ".tmp", "wb") as f:
        f.write(data)
    os.replace(out + ".tmp", out)
    # the pictures go beside the package (dist/<name>-<version>.media/), uploaded with it
    pics = os.path.join(path, "dist", stem + ".media")
    if os.path.isdir(pics):
        shutil.rmtree(pics)
    if media:
        os.makedirs(pics)
        for n, b in media.items():
            with open(os.path.join(pics, n), "wb") as f:
                f.write(b)
    files = {f"src/{s}": c for s, c in sources.items()}
    files.update({k: v for k, v in (("README.md", readme), ("LICENSE", lic)) if v is not None})
    files["sop.json"] = json.dumps(info, indent=1, sort_keys=True).encode()
    say(f"  Checking the code {dim_ok()}")
    say(f"  Importing the blocks {dim_ok()}")
    say()
    _out.report(f"{meta['name']}@{meta['version']}", info, files, out, len(data), _blk.sha256(data))
    say()
    if media:
        say(f"  Pictures {dim_ok(', '.join(sorted(media)))} in {pics}")
    say(_out.green(f"Successfully built {out}"))
    say(_out.dim(f"  try it: blocks pull {out}    publish it: blocks upload {os.path.dirname(out)}"))
    return out


# -- the login ------------------------------------------------------------------------------------------------------------------
def _check_key(key):
    user, headers = _net.github("GET", "/user", key)
    scopes = headers.get("X-OAuth-Scopes") or headers.get("x-oauth-scopes")
    if scopes is not None:
        have = {s.strip() for s in scopes.split(",")}
        missing = [s for s in ("gist", "public_repo") if s not in have and not (s == "public_repo" and "repo" in have)]
        if missing:
            raise ConfigError(f"the key lacks the {' and '.join(missing)} permission.", "blocks upload stores the package in a gist and asks the "
                              "registry to publish it with an issue.", f"make a key with both: {KEY_URL}")
    return user["login"].lower()


def login(key=None, use_gh=None):
    """Save a GitHub key (an API key) for uploads. It is forgotten after two weeks. Returns the user name."""
    if key is None:
        gh = shutil.which("gh")
        if gh and use_gh is not False:
            try:
                token = subprocess.run([gh, "auth", "token"], capture_output=True, text=True, timeout=20).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                token = ""
            if token and (use_gh or (sys.stdin.isatty() and input("Use your GitHub CLI login? [Y/n] ").strip().lower() in ("", "y", "yes"))):
                key = token
        if key is None:
            if not sys.stdin.isatty():
                raise ConfigError("no key was given.", "blocks login asks for it in a terminal.", "set BLOCKS_API_KEY, or pipe it: blocks login --key-stdin")
            print(f"Accounts are GitHub accounts. Make a key with the gist and public_repo scopes:\n  {KEY_URL}")
            key = getpass.getpass("API key: ").strip()
    if not key:
        raise ConfigError("the key is empty.")
    user = _check_key(key)
    expires = _store.save_key(user, key)
    say(f"Logged in as {_out.bold(user)} on https://github.com.")
    say(_out.dim(f"The key is saved for your user until {time.strftime('%Y-%m-%d', time.localtime(expires))} (two weeks)."))
    return user


def logout():
    """Forget the saved key."""
    return _store.forget_key()


def whoami():
    """(user, expiry time) of the saved key, or None."""
    k = _store.saved_key()
    return None if k in (None, "expired") else (k[0], k[2])


def _key():
    env = _net.env("API_KEY")
    if env:
        return _check_key(env), env
    k = _store.saved_key()
    if k == "expired":
        _out.warn("the saved key was two weeks old and has been forgotten: log in again.")
    if k in (None, "expired"):
        if not sys.stdin.isatty():
            raise ConfigError("you are not logged in.", "uploads need a GitHub key.", "blocks login, or set BLOCKS_API_KEY")
        login()
        k = _store.saved_key()
    return k[0], k[1]


# -- uploading --------------------------------------------------------------------------------------------------------------------
MARK = "<!-- blocks:upload -->"
RESULT = "<!-- blocks:result "
OLD_RESULT = "<!-- scoop:result "      # what the registry answers with, so that vanilla 0.3 understands it too


def upload(dist="dist", wait=300, quiet=False, org=None):
    """Publish every .blk in `dist` (a folder or one file) under your GitHub name, or under the GitHub organization `org` (you must be
    a public member of it). Its pictures (dist/<name>-<version>.media/) go with it. Waits up to `wait` seconds for the registry."""
    with _quiet(quiet):
        return _upload(dist, wait, org)


def _org_member(org, user, key):
    """Is `user` a public member of the GitHub organization `org`? (What the registry checks; public, so it can.)"""
    try:
        _net.github("GET", f"/orgs/{org}/public_members/{user}", key)
        return True
    except _net.NetError as e:
        if e.status == 404:
            return False
        raise


def _upload(dist, wait, org=None):
    import base64
    if os.path.isdir(dist):
        files = sorted(os.path.join(dist, f) for f in os.listdir(dist) if f.endswith((".blk", ".sop")))
    elif os.path.isfile(dist):
        files = [dist]
    else:
        raise ConfigError(f"{dist} does not exist.", None, "build first: blocks build")
    if not files:
        raise ConfigError(f"{dist} has no .blk files.", None, "build first: blocks build")
    checked = []
    for p in files:
        with open(p, "rb") as f:
            data = f.read()
        try:
            info, _ = _blk.unpack(data)
        except _blk.PackageError as e:
            raise ConfigError(f"{p}: {e.message}", e.why, e.fix) from None
        media = {}
        pics = p[: -len(".blk")] + ".media" if p.endswith(".blk") else p[: -len(".sop")] + ".media"
        if os.path.isdir(pics):
            for n in sorted(os.listdir(pics)):
                with open(os.path.join(pics, n), "rb") as f:
                    media[n] = f.read()
                try:
                    _blk.picture(media[n], os.path.join(pics, n))
                except _blk.PackageError as e:
                    raise _blk_error(e) from None
        checked.append((p, data, info, media))
    user, key = _key()
    publisher = user
    if org:
        publisher = str(org).lower()
        if not _blk.PUBLISHER.fullmatch(publisher):
            raise ConfigError(f"{org!r} is not a GitHub organization name.")
        if not _org_member(publisher, user, key):
            raise ConfigError(f"{user} is not a public member of {publisher}.", "the registry publishes under an organization only for its public members.",
                              f"make your membership public at https://github.com/orgs/{publisher}/people, then upload again.")
    say(f"Uploading distributions to {_net.registry()} as {_out.bold(publisher)}" + (f" ({user})" if publisher != user else ""))
    results = []
    for p, data, info, media in checked:
        spec = f"{publisher}/{info['name']}@{info['version']}"
        meta = _versions(publisher, info["name"])
        if meta and info["version"] in meta.get("versions", {}):
            raise ConfigError(f"{spec} is already published.", "a published version never changes.", "raise version in blocks.yml and build again.")
        say(f"Uploading {os.path.basename(p)}")
        bar = _out.Bar(len(data))
        stem = f"{info['name']}-{info['version']}"
        gfiles = {f"{stem}.blk.b64": {"content": base64.b64encode(data).decode()}}
        gfiles.update({f"{stem}.{n}.b64": {"content": base64.b64encode(b).decode()} for n, b in media.items()})
        gist, _ = _net.github("POST", "/gists", key, {"description": f"blocks upload {spec} (deleted once published)", "public": False, "files": gfiles})
        bar.n = len(data)
        bar.close()
        body = {"blocks": 1, "package": info["name"], "version": info["version"], "sha256": _blk.sha256(data), "size": len(data), "gist": gist["id"],
                "media": [{"file": n, "sha256": _blk.sha256(b), "size": len(b)} for n, b in media.items()]}
        issue, _ = _net.github("POST", f"/repos/{_net.repo()}/issues", key, {
            "title": f"publish {spec}",
            "body": f"{MARK}\n`blocks upload` asks the registry to publish **{spec}**. The registry's workflow checks it and answers here.\n\n"
                    f"```json\n{json.dumps(body)}\n```\n"})
        say(f"  Waiting for the registry's checks {_out.dim('(' + issue['html_url'] + ')')}")
        results.append(_wait(issue["number"], key, gist["id"], spec, wait))
    return results


RATE_MARK, RATED = "<!-- blocks:rate -->", "<!-- blocks:rated "


def rate(spec, stars, review="", wait=120, quiet=False):
    """Rate a package on the registry: 1 to 5 stars, with an optional review (at most 1000 characters). One rating per GitHub account
    and package: a new one replaces yours, and 0 stars takes it back. Publishers do not rate their own packages."""
    with _quiet(quiet):
        pub, name, _ = _store.split_spec(spec)
        if not isinstance(stars, int) or not 0 <= stars <= 5:
            raise ConfigError(f"{stars!r} is not a rating.", "ratings are 1 to 5 stars; 0 takes yours back.")
        if len(review) > 1000:
            raise ConfigError(f"the review is {len(review)} characters; at most 1000.")
        if _versions(pub, name) is None:
            raise ConfigError(f"the registry has no package {pub}/{name}.")
        user, key = _key()
        body = f"{RATE_MARK}\nstars: {stars}\nreview:\n{review}\n"
        issue, _ = _net.github("POST", f"/repos/{_net.repo()}/issues", key, {"title": f"rate {pub}/{name}", "body": body})
        say(f"Rating {pub}/{name} as {_out.bold(user)} {_out.dim('(' + issue['html_url'] + ')')}")
        deadline = time.time() + wait
        while time.time() < deadline:
            time.sleep(5)
            comments, _ = _net.github("GET", f"/repos/{_net.repo()}/issues/{issue['number']}/comments", key)
            for c in comments or []:
                b = c.get("body", "")
                if c.get("user", {}).get("login") == "github-actions[bot]" and b.startswith(RATED):
                    res = json.loads(b[len(RATED):b.index("-->")])
                    if not res.get("ok"):
                        raise ConfigError(f"the registry refused the rating: {res.get('error')}", res.get("why"), res.get("fix"))
                    say(_out.green("Rating taken back." if stars == 0 else f"Rated {pub}/{name} {'★' * stars}{'☆' * (5 - stars)}"))
                    return res
        _out.warn(f"no answer from the registry yet; it may still record it. See {issue['html_url']}")
        return {"ok": None, "issue": issue["number"]}


def _wait(number, key, gist, spec, wait):
    deadline = time.time() + wait
    while time.time() < deadline:
        time.sleep(5)
        comments, _ = _net.github("GET", f"/repos/{_net.repo()}/issues/{number}/comments", key)
        for c in comments or []:
            b = c.get("body", "")
            mark = next((m for m in (RESULT, OLD_RESULT) if b.startswith(m)), None)
            if c.get("user", {}).get("login") == "github-actions[bot]" and mark:
                res = json.loads(b[len(mark):b.index("-->")])
                try:
                    _net.github("DELETE", f"/gists/{gist}", key)
                except _net.NetError:
                    pass
                if not res.get("ok"):
                    raise ConfigError(f"the registry refused {spec}: {res.get('error')}", res.get("why"), res.get("fix"))
                say(f"  Checks passed {dim_ok()}")
                say(_out.green(f"+ {spec}"))
                say(f"View at:\n{res['url']}")
                return res
    _out.warn(f"no answer from the registry yet for {spec}; it may still publish it. See https://github.com/{_net.repo()}/issues/{number}")
    return {"ok": None, "issue": number}
