"""The .sop package format, scoop.yml, and the static check of a package's code.

Standard library only: the registry (github.com/yixuanxu-ai/scoop) runs this same file, without vanilla, to check every upload.
Keep the two copies identical; the registry's CI compares them.

A .sop file is a zip archive, written so that the same sources always give the same bytes:

    sop.json        the metadata: scoop.yml's fields, the blocks, and the SHA-256 of every other file
    src/<file>.py   the sources
    README.md       optional, shown on the registry
    LICENSE         optional

The check is a filter, not a sandbox: it keeps a block's code to vanilla.nn, vanilla.scoop and a few pure standard modules, and
refuses what reaches outside (files, processes, the network, eval, dunder tricks). Pull only packages you trust, as with any package
manager.
"""

import ast
import hashlib
import importlib
import io
import json
import re
import types
import zipfile

FORMAT = 1
MAX_SOP = 1 << 20                 # 1 MiB per package
MAX_FILE = 256 << 10
MAX_FILES = 64

NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")                      # package names: lower case, digits, dashes
PUBLISHER = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?")                 # GitHub logins, lower-cased
VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?")
BLOCK = re.compile(r"[A-Z][A-Za-z0-9_]{0,63}")
SOURCE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:/[A-Za-z_][A-Za-z0-9_]*)*\.py")
URL = re.compile(r"https://[^\s<>\"'`]{1,300}")

# what a block may import; `from . import x` within the package is always allowed
ALLOWED_IMPORTS = {"vanilla.scoop", "vanilla.nn", "math", "typing", "functools", "itertools", "collections", "collections.abc",
                   "dataclasses", "enum", "numbers", "abc"}
ALLOWED_FROM_VANILLA = {"nn", "scoop"}
# the public names of vanilla.nn (= scoop.nn) a block may use; vanilla's tests keep this in step with vanilla.nn
NN_NAMES = {"Block", "Sequential", "Parameter", "Conv2D", "DepthwiseConv2D", "SeparableConv2D", "GroupConv2D", "TransposedConv2D",
            "DeformableConv2D", "BatchNorm", "ReLU", "ReLU6", "LeakyReLU", "SiLU", "Sigmoid", "Tanh", "GELU", "Activation", "MaxPool2D",
            "AvgPool2D", "GlobalAvgPool2D", "Upsample2D", "Flatten", "Dense", "Dropout", "Backbone", "Neck", "FPN", "PAN", "concat", "add",
            "DetectionHead", "Convolution2D", "DepthwiseConvolution2D", "MaxPooling2D", "AveragePooling2D", "GlobalAveragePooling2D",
            "BatchNormalization", "UpSampling2D", "Conv2DTranspose", "Concatenate", "Add"}
BANNED_ATTRS = {"gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame", "ag_code", "f_globals", "f_locals",
                "f_builtins", "f_back", "f_code", "tb_frame", "tb_next", "func_globals", "mro", "format_map"}
BANNED_NAMES = {"exec", "eval", "compile", "__import__", "open", "input", "breakpoint", "globals", "locals", "vars", "memoryview",
                "__builtins__", "__loader__", "__spec__", "help", "exit", "quit", "setattr", "delattr"}
ALLOWED_DUNDERS = {"__init__", "__name__", "__doc__", "__call__", "__repr__", "__len__", "__iter__", "__getitem__", "__all__"}
# names a block may not have: they are scoop's own
RESERVED = {"Block", "Sequential", "nn", "pull", "build", "upload", "login", "logout", "whoami", "get", "installed", "remove", "search",
            "init", "Package", "ScoopError"}
FIELDS = {"name", "version", "ver", "description", "author", "whitepaper", "repo", "source", "license", "readme", "keywords", "homepage",
          "vanilla"}
DATE = (1980, 1, 1, 0, 0, 0)


class SopError(Exception):
    def __init__(self, message, why=None, fix=None):
        self.message, self.why, self.fix = message, why, fix
        super().__init__(message)

    def __str__(self):
        return "\n".join(f"{k:<8}{v}" for k, v in (("error", self.message), ("why", self.why), ("fix", self.fix)) if v)


def version_key(v):
    m = VERSION.fullmatch(v)
    if not m:
        raise SopError(f"{v!r} is not a version.", "versions are MAJOR.MINOR.PATCH, optionally with a1, b1 or rc1.", "for example 0.1.0 or 1.2.0b1")
    stage = {"a": 0, "b": 1, "rc": 2, None: 3}[m.group(4)]
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), stage, int(m.group(5) or 0)


def is_pre(v):
    return version_key(v)[3] < 3


def sha256(b):
    return hashlib.sha256(b).hexdigest()


# -- scoop.yml ----------------------------------------------------------------------------------------------------------------
def _strip(line):
    out, q = [], None
    for i, c in enumerate(line):
        if q:
            q = None if c == q else q
        elif c in "\"'":
            q = c
        elif c == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(c)
    return "".join(out).rstrip()


def _scalar(s, no):
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    if s.startswith(("\"", "'")):
        raise SopError(f"scoop.yml line {no}: a quote is not closed.", None, f"close it: {s}{s[0]}")
    return s


def parse_yml(text):
    """The subset of YAML scoop.yml uses: `key: value`, `key: [a, b]` and `key:` followed by `  - item` lines."""
    out, key = {}, None
    for no, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise SopError(f"scoop.yml line {no} is indented with a tab.", "YAML indentation is spaces.", "indent with two spaces.")
        line = _strip(raw)
        if not line.strip():
            continue
        if line.startswith((" ", "-")):
            item = line.strip()
            if not item.startswith("- ") or key is None or not isinstance(out[key], list):
                raise SopError(f"scoop.yml line {no}: {item!r} is not part of a list.", "list items go under a `key:` line, as `  - item`.")
            out[key].append(_scalar(item[2:], no))
            continue
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_-]*)\s*:(.*)", line)
        if not m:
            raise SopError(f"scoop.yml line {no}: {line.strip()!r} is not `key: value`.", None, "write each field as  name: value")
        key, value = m.group(1), m.group(2).strip()
        if key in out:
            raise SopError(f"scoop.yml line {no}: {key!r} is given twice.")
        if not value:
            out[key] = []
        elif value.startswith("["):
            if not value.endswith("]"):
                raise SopError(f"scoop.yml line {no}: the list is not closed.", None, "end it with ]")
            out[key] = [_scalar(v, no) for v in value[1:-1].split(",") if v.strip()]
        else:
            out[key] = _scalar(value, no)
    return out


def metadata(fields):
    """Check scoop.yml's fields; returns them normalised."""
    unknown = sorted(set(fields) - FIELDS)
    if unknown:
        raise SopError(f"scoop.yml has unknown field {unknown[0]!r}.", f"the fields are {', '.join(sorted(FIELDS - {'ver'}))}.")
    if "ver" in fields and "version" in fields:
        raise SopError("scoop.yml has both `ver` and `version`.", None, "keep one.")
    f = dict(fields)
    if "ver" in f:
        f["version"] = f.pop("ver")
    for k in ("name", "version", "description", "author", "source"):
        if not f.get(k):
            raise SopError(f"scoop.yml has no {k!r}.", "name, version, description, author and source are required.", f"add  {k}: ...")
    for k in ("name", "version", "description", "author", "whitepaper", "repo", "license", "readme", "homepage", "vanilla"):
        if k in f and not isinstance(f[k], str):
            raise SopError(f"scoop.yml: {k!r} must be one value, not a list.")
    if not NAME.fullmatch(f["name"]):
        raise SopError(f"{f['name']!r} is not a package name.", "names are lower case letters, digits and dashes, at most 64.", "for example: conv-blocks")
    version_key(f["version"])
    if len(f["description"]) > 200:
        raise SopError("the description is longer than 200 characters.", "it is the one-line summary; the README holds the rest.")
    if len(f["author"]) > 100:
        raise SopError("the author is longer than 100 characters.")
    for k in ("whitepaper", "repo", "homepage"):
        if f.get(k) and not URL.fullmatch(f[k]):
            raise SopError(f"scoop.yml: {k} {f[k]!r} is not an https:// link.")
    src = f["source"]
    f["source"] = [src] if isinstance(src, str) else list(src)
    for s in f["source"]:
        if not SOURCE.fullmatch(s):
            raise SopError(f"source {s!r} is not a Python file inside the package folder.", "sources are paths like blocks.py or layers/conv.py.")
    kw = f.get("keywords", [])
    f["keywords"] = [kw] if isinstance(kw, str) else list(kw)
    if len(f["keywords"]) > 20 or any(len(k) > 40 for k in f["keywords"]):
        raise SopError("too many or too long keywords.", "at most 20, each at most 40 characters.")
    if f.get("vanilla") and not re.fullmatch(r"(>=|==|~=)\d+\.\d+(\.\d+)?", f["vanilla"]):
        raise SopError(f"vanilla: {f['vanilla']!r} is not a requirement.", None, "for example  vanilla: >=0.3")
    return f


# -- the code check -----------------------------------------------------------------------------------------------------------
def check_source(code, path, modules):
    """The blocks a source file defines, after checking it only uses what a block may use.
    `modules` are the package's own module names (for relative imports)."""
    try:
        tree = ast.parse(code, filename=path)
    except SyntaxError as e:
        raise SopError(f"{path}:{e.lineno}: {e.msg}.") from None

    def public(module):
        """What a block may take from a standard module: its public names that are not modules."""
        m = importlib.import_module(module)
        return {n for n in dir(m) if not n.startswith("_") and not isinstance(getattr(m, n), types.ModuleType)}

    modvars = {}                                           # name bound by an import -> what it may be followed by
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def bad(node, what, fix=None):
        raise SopError(f"{path}:{getattr(node, 'lineno', '?')}: {what}", "scoop packages hold layers only: vanilla.nn, vanilla.scoop, and "
                       "the pure standard modules " + ", ".join(sorted(m for m in ALLOWED_IMPORTS if not m.startswith("vanilla"))) + ".", fix)

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.Assign, ast.AnnAssign)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        bad(node, f"`{ast.unparse(node).splitlines()[0][:60]}` at the top level runs when the package is imported.",
            "keep the top level to imports, classes, functions and constants.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    bad(node, f"`import {a.name}` is not allowed.", "a block builds on scoop.nn: import vanilla.scoop as scoop" if a.name == "vanilla" else None)
                if a.asname:
                    modvars[a.asname] = a.name
                else:
                    modvars[a.name.split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                if node.level > 1 or (mod and mod.split(".")[0] not in modules) or (not mod and any(a.name not in modules for a in node.names)):
                    bad(node, f"`from {'.' * node.level}{mod} import ...` is not a module of this package.")
            elif mod == "vanilla":
                for a in node.names:
                    if a.name not in ALLOWED_FROM_VANILLA:
                        bad(node, f"`from vanilla import {a.name}` is not allowed.",
                            "scoop packages hold blocks, not models." if a.name == "Model" else "use scoop.nn.")
                    modvars[a.asname or a.name] = f"vanilla.{a.name}"
            elif mod not in ALLOWED_IMPORTS:
                bad(node, f"`from {mod} import ...` is not allowed.")
            else:
                allowed = NN_NAMES if mod == "vanilla.nn" else {"nn"} if mod == "vanilla.scoop" else public(mod)
                for a in node.names:
                    if a.name != "*" and a.name not in allowed and not (mod == "vanilla.scoop" and BLOCK.fullmatch(a.name)):
                        bad(node, f"`from {mod} import {a.name}` is not allowed.")
                    if a.name == "nn":
                        modvars[a.asname or a.name] = "vanilla.nn"
            for a in node.names:
                if a.name == "*":
                    bad(node, "`import *` hides what the code uses.", "import the names you use.")
                if a.name == "Model":
                    bad(node, "scoop packages hold blocks, not models: there is no scoop.nn.Model.", "subclass scoop.nn.Block.")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            bad(node, f"`{node.id}` is not allowed in a scoop package.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr not in ALLOWED_DUNDERS:
                bad(node, f"`.{node.attr}` reaches into Python's internals.")
            if node.attr in BANNED_ATTRS:
                bad(node, f"`.{node.attr}` reaches into Python's internals.")
            if node.attr.startswith("_") and not node.attr.startswith("__") and not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")):
                bad(node, f"`.{node.attr}` is private to another object.", "private attributes are for self._name only.")
            if node.attr == "Model":
                bad(node, "scoop packages hold blocks, not models: there is no scoop.nn.Model.", "subclass scoop.nn.Block.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr"):
            name = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str) and not name.value.startswith("_")):
                bad(node, f"{node.func.id}() needs a plain attribute name in quotes.", "to choose an activation by name, use scoop.nn.Activation(name).")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and \
                (re.search(r"__(builtins|globals|subclasses|import|class|bases|mro|code|dict|getattribute|loader|spec)__", node.value) or
                 any(a in node.value for a in BANNED_ATTRS - {"mro"})):
            bad(node, "this string names Python's internals.")
        elif isinstance(node, ast.Name) and node.id in modvars:
            # a module may only be used as `module.name`, with a name it allows
            chain, n, p = [modvars[node.id]], node, parents.get(node)
            while isinstance(p, ast.Attribute) and p.value is n:
                chain.append(p.attr)
                n, p = p, parents.get(p)
            if isinstance(node.ctx, ast.Store) or len(chain) == 1:
                bad(node, f"the module `{node.id}` may only be used as {node.id}.<name>.")
            full = chain[0]
            for i, attr in enumerate(chain[1:], 1):
                if full == "vanilla":
                    ok, nxt = attr in ("scoop", "nn"), f"vanilla.{attr}"
                elif full == "vanilla.scoop":
                    ok, nxt = attr == "nn" or bool(BLOCK.fullmatch(attr)), ("vanilla.nn" if attr == "nn" else None)
                elif full == "vanilla.nn":
                    ok, nxt = attr in NN_NAMES, None
                elif full in ALLOWED_IMPORTS:
                    ok, nxt = attr in public(full), None
                else:
                    break
                if not ok:
                    bad(node, f"`{'.'.join([node.id, *chain[1:i + 1]])}` is not something a block may use.",
                        "scoop packages hold blocks, not models: there is no scoop.nn.Model." if attr == "Model" else
                        "use the layers of scoop.nn and the public functions of the allowed modules.")
                if nxt is None:
                    break
                full = nxt
                if i == len(chain) - 1:
                    bad(node, f"the module `{'.'.join([node.id, *chain[1:]])}` may only be used as <module>.<name>.")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bad(node, f"`{type(node).__name__.lower()}` is not allowed.", "keep state on the block: self.name = ...")

    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    blocks = {}

    def is_block_base(b):
        if isinstance(b, ast.Attribute) and b.attr in ("Block", "Sequential"):
            return True
        return isinstance(b, ast.Name) and (b.id in ("Block", "Sequential") or b.id in blocks)

    changed = True
    while changed:                                       # classes may build on blocks defined further down
        changed = False
        for name, c in classes.items():
            if name not in blocks and any(is_block_base(b) for b in c.bases):
                blocks[name] = c
                changed = True
    out = []
    for name, c in blocks.items():
        if name.startswith("_"):
            continue
        if not BLOCK.fullmatch(name):
            raise SopError(f"{path}:{c.lineno}: block {name!r} must start with a capital letter (CapWords, like ConvBlock).")
        if name in RESERVED:
            raise SopError(f"{path}:{c.lineno}: {name!r} is one of scoop's own names.", f"scoop.{name} already means something.", f"rename it, e.g. My{name}")
        k, init = c, None
        while k is not None and init is None:            # a block without __init__ takes its base's options
            init = next((n for n in k.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
            base = next((b.id for b in k.bases if isinstance(b, ast.Name) and b.id in blocks), None)
            k = blocks.get(base) if init is None else None
        sig = "..." if init is None and any(isinstance(b, ast.Attribute) and b.attr != "Block" for b in c.bases) else ""
        if init is not None:
            init = ast.parse(ast.unparse(init)).body[0]      # a copy: a base may be listed twice
            a = init.args
            if a.posonlyargs:
                a.posonlyargs = a.posonlyargs[1:]       # drop self
            else:
                a.args = a.args[1:]
            sig = ast.unparse(a)
        out.append({"name": name, "file": path, "signature": f"{name}({sig})", "doc": (ast.get_docstring(c) or "").strip()[:2000]})
    return out


# -- packing --------------------------------------------------------------------------------------------------------------------
def _zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, files[name])
    return buf.getvalue()


def pack(meta, sources, readme=None, license_text=None):
    """meta: scoop.yml's fields (checked); sources: {path: bytes}. Returns (sop bytes, sop.json dict)."""
    modules = {p[:-3].split("/")[0] for p in sources}
    blocks = []
    for path, code in sources.items():
        if len(code) > MAX_FILE:
            raise SopError(f"{path} is larger than {MAX_FILE >> 10} KiB.")
        try:
            text = code.decode("utf-8")
        except UnicodeDecodeError:
            raise SopError(f"{path} is not UTF-8 text.") from None
        blocks += check_source(text, path, modules)
    if not blocks:
        raise SopError("the package defines no blocks.", "a scoop package is one or more classes that subclass scoop.nn.Block.",
                       "class ConvBlock(scoop.nn.Block): ...")
    seen = {}
    for b in blocks:
        if b["name"] in seen:
            raise SopError(f"block {b['name']} is defined in {seen[b['name']]} and {b['file']}.", "each block name is used once per package.")
        seen[b["name"]] = b["file"]
    files = {f"src/{p}": c for p, c in sources.items()}
    if readme is not None:
        files["README.md"] = readme
    if license_text is not None:
        files["LICENSE"] = license_text
    info = {"format": FORMAT, **{k: meta[k] for k in sorted(meta) if k != "readme"}, "blocks": blocks,
            "files": {n: sha256(c) for n, c in sorted(files.items())}}
    files["sop.json"] = json.dumps(info, indent=1, sort_keys=True).encode()
    if len(files) > MAX_FILES:
        raise SopError(f"the package has more than {MAX_FILES} files.")
    data = _zip(files)
    if len(data) > MAX_SOP:
        raise SopError(f"the package is {len(data) >> 10} KiB; the limit is {MAX_SOP >> 10} KiB.", "packages hold source code, not weights.")
    return data, info


def unpack(data):
    """Check a .sop completely (archive, metadata, hashes, code). Returns (sop.json dict, {name: bytes})."""
    if len(data) > MAX_SOP:
        raise SopError(f"the package is larger than {MAX_SOP >> 10} KiB.")
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        infos = z.infolist()
    except (zipfile.BadZipFile, ValueError) as e:
        raise SopError(f"not a .sop file: {e}.") from None
    if len(infos) > MAX_FILES + 1:
        raise SopError("the package has too many files.")
    files = {}
    for i in infos:
        n = i.filename
        ok = n in ("sop.json", "README.md", "LICENSE") or (n.startswith("src/") and SOURCE.fullmatch(n[4:]))
        if not ok or i.is_dir() or n in files:
            raise SopError(f"the package holds an unexpected entry {n!r}.")
        if i.file_size > MAX_FILE or i.flag_bits & 0x1:
            raise SopError(f"{n} is too large or encrypted.")
        with z.open(i) as f:
            b = f.read(MAX_FILE + 1)
        if len(b) > MAX_FILE:
            raise SopError(f"{n} is too large.")
        files[n] = b
    if "sop.json" not in files:
        raise SopError("the package has no sop.json.")
    try:
        info = json.loads(files.pop("sop.json"))
    except ValueError:
        raise SopError("sop.json is not JSON.") from None
    if not isinstance(info, dict) or info.get("format") != FORMAT:
        raise SopError(f"sop.json has format {info.get('format') if isinstance(info, dict) else '?'}; this vanilla reads format {FORMAT}.",
                       None, "update vanilla: pip install -U pyvanilla")
    meta = metadata({k: v for k, v in info.items() if k in FIELDS})
    if set(info.get("files", {})) != set(files):
        raise SopError("sop.json's file list does not match the archive.")
    for n, h in info["files"].items():
        if sha256(files[n]) != h:
            raise SopError(f"{n} does not match its checksum.", "the package was changed after it was built.")
    if sorted(f"src/{s}" for s in meta["source"]) != sorted(n for n in files if n.startswith("src/")):
        raise SopError("sop.json's sources do not match the archive.")
    # build it again from its parts: the same bytes, or it was not made by `scoop build`
    _, again_info = pack(meta, {n[4:]: c for n, c in files.items() if n.startswith("src/")}, files.get("README.md"), files.get("LICENSE"))
    if again_info["blocks"] != info.get("blocks"):
        raise SopError("sop.json's list of blocks does not match the code.")
    return info, files
