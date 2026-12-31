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

Reading and writing are done by the engine (vanilla-core, graph::vmdl): every checksum, the decoding and
encoding of each format, in parallel, straight between the file and the tensors; files are written atomically.
Each reader checks every byte it uses: vanilla checks its own chunk and the file's structure, the engine checks
its program when it runs the file.

The program is left out of checkpoints and quantized models (where it would be most of the file:
the engine keeps its weights in float32), and of models with a layer the engine has no kernel for.
"""

import ctypes as C
import json
import os
import struct
import tempfile
import zlib

from . import _native as N
from .errors import ConfigError, EngineError, FormatError
from .tensor import Tensor, grad_mode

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


CODES = {"f32": 0, "fp16": 1, "bf16": 2, "int8": 3, "int4": 4}


def _header_obj(model, training, state):
    from . import __version__
    q = model.quantization
    return {"vanilla": __version__,
            "meta": {"name": model.name, "version": model.version, "task": model.task, "input": list(model.input), "epochs": model.epochs,
                     "classes": model.class_names, "quantization": q, "history": model.history},
            "layers": _layers(model), "graph": model._graph, "params": [[n, list(t.shape)] for n, t in state.items()],
            "training": training["state"] if training else None}


class _Writer:
    """A file put together by the engine: chunks before the model, then the model's tensors."""

    def __init__(self, model, training=None, before=()):
        self.w = N.lib.vn_writer_new()
        self.keep = []
        for tag, payload in before:
            N.check(N.lib.vn_writer_chunk(self.w, tag, payload, len(payload)))
        q, state = model.quantization, dict(model._state())
        for name, t in state.items():
            fmt = q if q and getattr(t, "round_axis", None) is not None else "f32"
            if fmt in ("int8", "int4"):
                c = t.detach()
                scales = round_(c, t.round_axis, fmt)
                self._tensor(name, c, fmt, t.round_axis, scales)
            else:
                self._tensor(name, t, fmt)
        if training:
            for name, t in training["tensors"].items():
                self._tensor("train/" + name, t, "f32")
        self.header = json.dumps(_header_obj(model, training, state), separators=(",", ":")).encode()

    def _tensor(self, name, t, fmt, axis=0, scales=None):
        n = name.encode()
        self.keep.append(t)
        N.check(N.lib.vn_writer_tensor(self.w, n, len(n), t._h, CODES[fmt], axis, scales, len(scales) if scales is not None else 0))

    def save(self, path):
        N.check(N.lib.vn_writer_save(self.w, self.header, os.fsencode(path)))

    def bytes(self):
        n = N.Z()
        p = N.lib.vn_writer_bytes(self.w, self.header, C.byref(n))
        if not p:
            raise EngineError(N.last_error())
        try:
            return C.string_at(p, n.value)
        finally:
            N.lib.vn_image_free(p, n.value)

    def __del__(self):
        if getattr(self, "w", None) and N.lib is not None:
            N.lib.vn_writer_free(self.w)
            self.w = None


def to_bytes(model, training=None):
    """vanilla's part of a file alone (the vmdl payload; a whole .vnl file of vanilla 0.1)."""
    b = _Writer(model, training).bytes()
    return b[64:]      # one chunk: its payload starts at byte 64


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


def _before(model, training, engine):
    """The chunks before vanilla's: META, and the engine's program unless left out."""
    from . import _plan
    parts = [(b"META", _meta(model))]
    if engine is True or (engine == "auto" and not model.quantization and not training):
        program = _plan.engine_bytes(model)
        if program is None and engine is True:
            raise ConfigError(f"{model.name} cannot be run by the engine alone.", _plan.unsupported(model), "save it with engine=False (vanilla still runs it).")
        if program is not None:
            got = chunks(program, "the engine's program")
            parts += [(t, got[t]) for t in PROGRAM]
    return parts


def file_bytes(model, training=None, engine="auto"):
    """A complete .vn file. engine: include the program ("auto": unless quantized or training)."""
    return _Writer(model, training, _before(model, training, engine)).bytes()


def save_many(model, paths, training=None, engine="auto"):
    """Write the file to every path, each atomically; encoded once."""
    for p in paths:
        check_path(p)
    w = _Writer(model, training, _before(model, training, engine))
    first = os.fspath(paths[0])
    os.makedirs(os.path.dirname(os.path.abspath(first)), exist_ok=True)
    w.save(first)
    for p in paths[1:]:
        with open(first, "rb") as f:
            write_atomic(p, f.read())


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
    save_many(model, [path], training, engine)


def _fail(name, msg):
    """The engine's reason a file was refused, as vanilla says it."""
    if "without a vanilla model" in msg:
        return FormatError(f"{name} is an engine graph without a vanilla model in it.", "it was written by vanilla-core itself (or model.export_engine), so it has no layers to train.",
                           "load the model's own file, written by model.save().")
    if "not a vanilla model" in msg or "not a .vn model file" in msg:
        return FormatError(f"{name} is not a vanilla model.", None, "pass a .vn file written by model.save().")
    if "is not supported" in msg:
        return FormatError(f"{name} is a .vn file of a newer format.", msg, "update vanilla: pip install -U pyvanilla")
    if "(os error" in msg:
        return FormatError(f"cannot read {name!r}.", msg.split(" (os error")[0], "check the path.")
    return FormatError(f"{name} is damaged.", msg, "copy or download it again, or use an earlier checkpoint.")


def _open(path=None, data=None, name=None):
    """(header, [(name, Tensor)]) of a model file, read and checked by the engine."""
    m = N.lib.vn_model_read(os.fsencode(path) if path is not None else None, data, len(data) if data is not None else 0)
    if not m:
        raise _fail(name if name is not None else os.fspath(path), N.last_error()) from None
    try:
        n = N.Z()
        header = json.loads(C.string_at(N.lib.vn_model_header(m, C.byref(n)), n.value))
        out = []
        for i in range(N.lib.vn_model_count(m)):
            k = C.string_at(N.lib.vn_model_name(m, i, C.byref(n)), n.value).decode()
            out.append((k, Tensor._wrap(N.lib.vn_model_take(m, i))))
        return header, out
    finally:
        N.lib.vn_model_free(m)


def _model(header, tensors, name):
    from .model import LoadedModel
    from .tensor import _filled_later
    with _filled_later():
        model = LoadedModel(header)
    state, train = dict(model._state()), {}
    for k, t in tensors:
        if k.startswith("train/"):
            train[k[6:]] = t
            continue
        dst = state.pop(k, None)
        if dst is None or dst.shape != t.shape:
            raise FormatError(f"{name}: tensor {k} does not fit the model in the file.")
        dst._take(t)
    if state:
        raise FormatError(f"{name} has no data for {', '.join(list(state)[:3])}.")
    if header["training"]:
        # the averaged weights are the model itself, so they are stored only once
        for n, t in model._state():
            train.setdefault(f"ema/{n}", t.detach())
        model._resume = {"state": header["training"], "tensors": train}
    return model


def from_bytes(data, name):
    with grad_mode(False):
        return _model(*_open(data=bytes(data), name=name), name)


def load(path):
    """Read a model written by model.save() or by training."""
    name = os.fspath(path)
    if not os.path.isfile(name):
        raise FormatError(f"cannot read {name!r}.", "there is no such file." if not os.path.exists(name) else "it is not a file.", "check the path.")
    with grad_mode(False):
        return _model(*_open(path=name), name)


def _peek(path):
    """(chunk tags, vanilla's header) of a .vn file, reading only the file's headers."""
    name = os.fspath(path)
    try:
        f = open(name, "rb")
    except OSError as e:
        raise FormatError(f"cannot read {name!r}.", e.strerror, "check the path.") from None
    with f:
        size = os.fstat(f.fileno()).st_size
        first = f.read(32)
        tags, at = [], 0
        if first[:8] == ENGINE:
            if len(first) < 32 or zlib.crc32(first[:28]) != struct.unpack("<I", first[28:32])[0]:
                raise _fail(name, "header checksum mismatch")
            n, at = struct.unpack("<I", first[12:16])[0], 32
            vm = None
            for _ in range(n):
                at = _start(at)
                f.seek(at)
                h = f.read(24)
                if len(h) < 24:
                    raise _fail(name, "it ends inside a chunk")
                size_ = struct.unpack("<Q", h[8:16])[0]
                tags.append(h[:4])
                if h[:4] == b"vmdl":
                    vm = at + 24
                at += 24 + size_
            if vm is None:
                raise _fail(name, "an engine graph without a vanilla model")
            at = vm
        f.seek(at)
        pre = f.read(12)
        if pre[:4] != MAGIC or len(pre) < 12:
            raise _fail(name, "not a vanilla model")
        n, crc = struct.unpack("<II", pre[4:12])
        h = f.read(n)
        if len(h) != n or zlib.crc32(h) != crc:
            raise _fail(name, "its header does not match its checksum")
        return tags, json.loads(h), size


def inspect_model(path):
    """Metadata, size and training state of a .vn file, without loading its weights."""
    tags, h, size = _peek(path)
    t = h["training"]
    n = sum(_size(s) for p, s in h["params"] if not p.endswith(("running_mean", "running_var")))
    return {**{k: v for k, v in h["meta"].items() if k != "history"}, "parameters": n, "bytes": size, "vanilla": h["vanilla"],
            "epochs_trained": len(h["meta"]["history"]), "engine": b"PROG" in tags, "training": {k: t[k] for k in ("epoch", "batch", "step", "epochs", "finished")} if t else None}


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
