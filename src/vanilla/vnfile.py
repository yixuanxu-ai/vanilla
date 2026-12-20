"""The .vn file: vanilla-core's own model format, with vanilla's model inside.

A .vn file is the engine's container (see vanilla-core, src/graph/vn.rs):

    header  "VANILLA\x1a" | u16 1 | u16 0 | u32 chunks | u64 file length | u32 0 | u32 CRC-32
    chunk   tag[4] | u32 0 | u64 length | u32 CRC-32 | u32 0 | payload (64-byte aligned)

vanilla writes these chunks:

    META                        name, version, classes, strides... as text, for anyone
    VALS WTAB IOMP PROG DATA    the optimized program, so that the engine runs the file as it is
    vmdl                        vanilla's model; lower-case, so the engine skips it

`vmdl` is "VNL1" | u32 header length | u32 header CRC-32 | header (JSON) | padding | tensors.
Its header holds the layers, the traced flow, a table of tensors (each with its own CRC-32)
and, in checkpoints, the training state. Files from vanilla 0.1 (.vnl) are this payload alone.

The program is left out of checkpoints and quantized models (where it would be most of the file:
the engine keeps its weights in float32), and of models with a layer the engine has no kernel for.
"""

import json
import os
import struct
import tempfile
import zlib
from array import array

from . import _native as N
from .errors import ConfigError, FormatError
from .tensor import grad_mode

MAGIC = b"VNL1"
ENGINE = b"VANILLA\x1a"
PROGRAM = (b"VALS", b"WTAB", b"IOMP", b"PROG", b"DATA")
FORMATS = {"int8": "int8", "q8": "int8", "int4": "int4", "q4": "int4", "fp16": "fp16", "half": "fp16", "bf16": "bf16"}
LEVELS = {"int8": 127, "int4": 7, "fp16": -1, "bf16": -2}


def quant_name(q):
    if q is None:
        return None
    if str(q).lower() not in FORMATS:
        raise ConfigError(f"there is no weight format {q!r}.", "the formats are int8 (q8), int4 (q4), fp16 (half) and bf16.", 'e.g. "int8"')
    return FORMATS[str(q).lower()]


def round_(t, axis, fmt):
    """Round a tensor in place to a format; returns its scales (integer formats)."""
    s = (N.F * t.shape[axis])()
    N.check(N.lib.vn_round(t._h, axis, LEVELS[fmt], s))
    return s


def _encode(t, fmt):
    """(bytes, extra table fields) of a weight in its storage format."""
    if fmt == "fp16":
        return struct.pack(f"<{t.size}e", *t._buffer()), {}
    if fmt == "bf16":
        raw = t.tobytes()
        out = bytearray(len(raw) // 2)
        out[0::2], out[1::2] = raw[2::4], raw[3::4]
        return bytes(out), {}
    c = t.detach()
    scales = list(round_(c, t.round_axis, fmt))
    inner = 1
    for d in t.shape[t.round_axis + 1:]:
        inner *= d
    n, v = t.shape[t.round_axis], c._buffer()
    codes = array("b", (round(x / scales[i // inner % n]) if x else 0 for i, x in enumerate(v)))
    if fmt == "int4":
        if len(codes) % 2:
            codes.append(0)
        codes = bytes((a & 15) | (b & 15) << 4 for a, b in zip(codes[::2], codes[1::2]))
    return struct.pack(f"<{n}f", *scales) + bytes(codes), {"axis": t.round_axis}


def _decode(raw, r):
    """float32 bytes from a stored tensor."""
    fmt, size = r["dtype"], 1
    for d in r["shape"]:
        size *= d
    if fmt == "f32":
        return raw
    if fmt == "fp16":
        return struct.pack(f"<{size}f", *struct.unpack(f"<{size}e", raw))
    if fmt == "bf16":
        out = bytearray(size * 4)
        out[2::4], out[3::4] = raw[0::2], raw[1::2]
        return bytes(out)
    n, inner = r["shape"][r["axis"]], 1
    for d in r["shape"][r["axis"] + 1:]:
        inner *= d
    scales, body = struct.unpack(f"<{n}f", raw[:4 * n]), raw[4 * n:]
    if fmt == "int8":
        codes = memoryview(body).cast("b")
    elif fmt == "int4":
        signed = [i - 16 if i > 7 else i for i in range(16)]
        codes = [signed[v] for b in body for v in (b & 15, b >> 4)][:size]
    else:
        raise FormatError(f"unknown tensor type {fmt!r}.", None, "update vanilla: pip install -U pyvanilla")
    return bytes(array("f", (codes[i] * scales[i // inner % n] for i in range(size))))


def _layers(model):
    from .nn.layers import DetectionHead
    rows = []
    for p, b in model.named_layers():
        r = {"path": p, "type": getattr(b, "_kind", None) or type(b).__name__, "label": b.label()}
        if b._leaf or isinstance(b, DetectionHead):
            r["config"] = b.config()
        if isinstance(b, DetectionHead):
            r.update(levels=len(b.levels), strides=b.strides)
        rows.append(r)
    return rows


def to_bytes(model, training=None):
    """`training`: {"state": JSON-able dict, "tensors": {name: Tensor or bytes with shape}}"""
    blobs, table, at = [], [], 0

    def put(name, raw, shape, dtype, extra):
        nonlocal at
        pad = -at % 64
        blobs.append(bytes(pad) + raw)
        at += pad
        table.append({"name": name, "shape": list(shape), "dtype": dtype, "offset": at, "bytes": len(raw), "crc": zlib.crc32(raw), **extra})
        at += len(raw)

    q, state = model.quantization, dict(model._state())
    for name, t in state.items():
        fmt = q if q and getattr(t, "round_axis", None) is not None else "f32"
        raw, extra = (t.tobytes(), {}) if fmt == "f32" else _encode(t, fmt)
        put(name, raw, t.shape, fmt, extra)
    if training:
        for name, t in training["tensors"].items():
            put("train/" + name, t.tobytes(), t.shape, "f32", {})
    from . import __version__
    header = {"vanilla": __version__,
              "meta": {"name": model.name, "version": model.version, "task": model.task, "input": list(model.input), "epochs": model.epochs,
                       "classes": model.class_names, "quantization": q, "history": model.history},
              "layers": _layers(model), "graph": model._graph, "params": [[n, list(t.shape)] for n, t in state.items()], "tensors": table,
              "training": training["state"] if training else None}
    h = json.dumps(header, separators=(",", ":")).encode()
    start = 12 + len(h)
    return b"".join([MAGIC, struct.pack("<II", len(h), zlib.crc32(h)), h, bytes(-start % 64), *blobs])


def _start(end):
    """Where a chunk header goes so that its payload is 64-byte aligned."""
    return -(-(end + 24) // 64) * 64 - 24


def container(chunks):
    out = bytearray(32)
    for tag, payload in chunks:
        out += bytes(_start(len(out)) - len(out))
        out += tag + bytes(4) + struct.pack("<QII", len(payload), zlib.crc32(payload), 0) + payload
    out[:28] = ENGINE + struct.pack("<HHIQI", 1, 0, len(chunks), len(out), 0)
    out[28:32] = struct.pack("<I", zlib.crc32(out[:28]))
    return bytes(out)


def chunks(data, name):
    """{tag: payload} of an engine container, every checksum checked."""
    if len(data) < 32 or zlib.crc32(data[:28]) != struct.unpack("<I", data[28:32])[0]:
        raise FormatError(f"{name} is damaged.", "its header does not match its checksum.", "copy or download it again, or use an earlier checkpoint.")
    major, _, n, total = struct.unpack("<HHIQ", data[8:24])
    if major != 1:
        raise FormatError(f"{name} is a .vn file of format {major}, this vanilla reads format 1.", None, "update vanilla: pip install -U pyvanilla")
    if total != len(data):
        raise FormatError(f"{name} is damaged.", f"it is {len(data)} bytes, its header says {total}: it was cut short or added to.", "copy or download it again.")
    out, at = {}, 32
    for _ in range(n):
        at = _start(at)
        if at + 24 > len(data):
            raise FormatError(f"{name} is damaged.", "it ends inside a chunk.", "copy or download it again.")
        tag = data[at:at + 4]
        size, crc = struct.unpack("<QI", data[at + 8:at + 20])
        payload = data[at + 24:at + 24 + size]
        if len(payload) != size or zlib.crc32(payload) != crc:
            raise FormatError(f"{name} is damaged.", f"its {tag.decode('latin-1')} chunk does not match its checksum.", "copy or download it again, or use an earlier checkpoint.")
        out[tag] = payload
        at += 24 + size
    if at != len(data):
        raise FormatError(f"{name} is damaged.", "it has bytes after its last chunk.", "copy or download it again.")
    return out


def _meta(model):
    """The META chunk: plain text about the model, for programs that use the engine alone."""
    h = model._head
    pairs = {"name": model.name, "version": model.version, "task": model.task, "input": "x".join(map(str, model.input)),
             "classes": "\n".join(model.class_names or []), "strides": ",".join(f"{s:g}" for s in h.strides) if h else "",
             "outputs": "per level: x, y, w, h, objectness, one score per class (see docs/layers.md)", "quantization": model.quantization or "fp32"}
    from . import __version__
    pairs["written by"] = f"pyvanilla {__version__}"
    out = struct.pack("<I", len(pairs))
    for k, v in pairs.items():
        for t in (k.encode(), v.encode()[:65535]):
            out += struct.pack("<H", len(t)) + t
    return out


def file_bytes(model, training=None, engine="auto"):
    """A complete .vn file. engine: include the program ("auto": unless quantized or training)."""
    from . import _plan
    parts = [(b"META", _meta(model))]
    if engine is True or (engine == "auto" and not model.quantization and not training):
        program = _plan.engine_bytes(model)
        if program is None and engine is True:
            raise ConfigError(f"{model.name} cannot be run by the engine alone.", _plan.unsupported(model), "save it with engine=False (vanilla still runs it).")
        if program is not None:
            got = chunks(program, "the engine's program")
            parts += [(t, got[t]) for t in PROGRAM]
    return container(parts + [(b"vmdl", to_bytes(model, training))])


def write_atomic(path, data):
    """The file is either the old one or the complete new one, never half of it."""
    path = os.fspath(path)
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix="." + os.path.basename(path))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "posix":
            mask = os.umask(0)
            os.umask(mask)
            os.chmod(tmp, 0o666 & ~mask)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def check_path(path):
    p = str(path)
    if not p.endswith(".vn"):
        fix = p[:-1] if p.endswith(".vnl") else p + ".vn"
        raise ConfigError(f"cannot save to {p!r}.", "model files end in .vn.", f"model.save({fix!r})")


def save(model, path, training=None, engine="auto"):
    check_path(path)
    write_atomic(path, file_bytes(model, training, engine))


def _payload(data, name):
    """vanilla's part of a file: the vmdl chunk of a .vn, or a whole .vnl from vanilla 0.1."""
    if data[:8] == ENGINE:
        c = chunks(data, name)
        if b"vmdl" not in c:
            raise FormatError(f"{name} is an engine graph without a vanilla model in it.", "it was written by vanilla-core itself (or model.export_engine), so it has no layers to train.",
                              "load the model's own file, written by model.save().")
        return c[b"vmdl"]
    return data


def _header(data, name):
    if data[:4] != MAGIC or len(data) < 12:
        raise FormatError(f"{name} is not a vanilla model.", None, "pass a .vn file written by model.save().")
    n, crc = struct.unpack("<II", data[4:12])
    h = data[12:12 + n]
    if len(h) != n or zlib.crc32(h) != crc:
        raise FormatError(f"{name} is damaged.", "its header does not match its checksum.", "copy or download it again, or use an earlier checkpoint.")
    start = 12 + n
    return json.loads(h), start + -start % 64


def from_bytes(data, name):
    from .model import LoadedModel
    data = _payload(data, name)
    header, base = _header(data, name)
    model = LoadedModel(header)
    state, train = dict(model._state()), {}
    for r in header["tensors"]:
        raw = data[base + r["offset"]:base + r["offset"] + r["bytes"]]
        if len(raw) != r["bytes"] or zlib.crc32(raw) != r["crc"]:
            raise FormatError(f"{name} is damaged.", f"the data of {r['name']} does not match its checksum.", "copy or download it again, or use an earlier checkpoint.")
        if r["name"].startswith("train/"):
            train[r["name"][6:]] = Raw(raw, tuple(r["shape"]))
            continue
        t = state.pop(r["name"], None)
        if t is None or t.shape != tuple(r["shape"]):
            raise FormatError(f"{name}: tensor {r['name']} does not fit the model in the file.")
        t._load(_decode(raw, r))
    if state:
        raise FormatError(f"{name} has no data for {', '.join(list(state)[:3])}.")
    if header["training"]:
        # the averaged weights are the model itself, so they are stored only once
        for n, t in model._state():
            train.setdefault(f"ema/{n}", Raw(t.tobytes(), t.shape))
        model._resume = {"state": header["training"], "tensors": train}
    return model


class Raw:
    """Tensor bytes kept as they came from the file."""

    def __init__(self, raw, shape):
        self.raw, self.shape = raw, shape

    def tobytes(self):
        return self.raw


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise FormatError(f"cannot read {str(path)!r}.", e.strerror, "check the path.") from None


def load(path):
    """Read a model written by model.save() or by training."""
    with grad_mode(False):
        return from_bytes(_read(path), os.fspath(path))


def inspect_model(path):
    """Metadata, size and training state of a .vn file, without loading its weights."""
    data = _read(path)
    size = len(data)
    c = chunks(data, os.fspath(path)) if data[:8] == ENGINE else {}
    data = _payload(data, os.fspath(path))
    h, _ = _header(data, os.fspath(path))
    t = h["training"]
    n = sum(_size(s) for p, s in h["params"] if not p.endswith(("running_mean", "running_var")))
    return {**{k: v for k, v in h["meta"].items() if k != "history"}, "parameters": n, "bytes": size, "vanilla": h["vanilla"],
            "epochs_trained": len(h["meta"]["history"]), "engine": b"PROG" in c, "training": {k: t[k] for k in ("epoch", "batch", "step", "epochs", "finished")} if t else None}


def _size(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def quantize(model, to):
    """A copy of `model` with its weights rounded to int8, int4, fp16 or bf16."""
    fmt = quant_name(to)
    if fmt is None:
        raise ConfigError("quantize needs a format.", None, 'vanilla.quantize(model, "int8")')
    m = from_bytes(to_bytes(model), model.name)
    for p in m.parameters():
        if p.round_axis is not None:
            round_(p, p.round_axis, fmt)
    m.quantization = fmt
    return m
