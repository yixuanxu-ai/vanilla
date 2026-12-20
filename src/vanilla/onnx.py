"""ONNX export (opset 17) without the onnx package: a small protobuf writer and a mapping."""

import math
import os
import struct

from . import _plan
from .errors import ConfigError
from .vnfile import write_atomic

ACTS = {"ReLU": "Relu", "Sigmoid": "Sigmoid", "Tanh": "Tanh", "LeakyReLU": "LeakyRelu"}


# -- protobuf ---------------------------------------------------------------

def _varint(n):
    n &= (1 << 64) - 1
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _int(field, v):
    return _varint(field << 3) + _varint(v)


def _raw(field, v):
    v = v.encode() if isinstance(v, str) else v
    return _varint(field << 3 | 2) + _varint(len(v)) + v


def _float(field, v):
    return _varint(field << 3 | 5) + struct.pack("<f", v)


def _attr(name, v):
    b = _raw(1, name)
    if isinstance(v, float):
        return b + _float(2, v) + _int(20, 1)
    if isinstance(v, int):
        return b + _int(3, v) + _int(20, 2)
    if isinstance(v, str):
        return b + _raw(4, v) + _int(20, 3)
    return b + b"".join(_int(8, i) for i in v) + _int(20, 7)


def _tensor(name, dims, raw, kind):
    """kind: 1 float32, 7 int64"""
    return b"".join(_int(1, d) for d in dims) + _int(2, kind) + _raw(8, name) + _raw(9, raw)


def _value(name, dims):
    shape = b"".join(_raw(1, _raw(2, d) if isinstance(d, str) else _int(1, d)) for d in dims)
    return _raw(1, name) + _raw(2, _raw(1, _int(1, 1) + _raw(2, shape)))


# -- the model --------------------------------------------------------------

def to_bytes(model):
    g, layers, state = model._graph, dict(model.named_layers()), dict(model._state())
    nodes, inits, sizes = [], {}, {}

    def node(op, ins, outs, name, **attrs):
        nodes.append(b"".join(_raw(1, i) for i in ins) + b"".join(_raw(2, o) for o in outs) + _raw(3, name) + _raw(4, op)
                     + b"".join(_raw(5, _attr(k, v)) for k, v in attrs.items()))

    def weight(name, t):
        inits.setdefault(name, _tensor(name, t.shape, t.tobytes(), 1))
        return name

    def ints(name, v):
        inits.setdefault(name, _tensor(name, [len(v)], struct.pack(f"<{len(v)}q", *v), 7))
        return name

    def floats(name, v, dims=None):
        inits.setdefault(name, _tensor(name, [len(v)] if dims is None else dims, struct.pack(f"<{len(v)}f", *v), 1))
        return name

    names = {g["input"]: "images"}
    for i, o in enumerate(g["outputs"]):
        names[o] = f"level{i}" if g["list"] else "output"

    def ref(r):
        if isinstance(r, int):
            return names.get(r, f"v{r}")
        if "scalar" in r:
            return floats(f"scalar_{r['scalar']!r}", [r["scalar"]], [])
        if "param" in r:
            return weight(r["param"], state[r["param"]])
        return weight(f"const_{r['const']}", _plan.const(g, r["const"]))

    for i, (n, xs, y) in enumerate(_plan._walk(model)):
        sizes[n["out"]] = y.shape
        x, out, op = ref(n["in"][0]), ref(n["out"]), n["op"]
        name = f"{n.get('layer', op)}#{i}"
        if op in ("add", "sub", "mul", "div"):
            node(op.capitalize(), [ref(r) for r in n["in"]], [out], name)
        elif op == "concat":
            node("Concat", [ref(r) for r in n["in"]], [out], name, axis=n["axis"])
        elif op == "reshape":
            node("Reshape", [x, ints(f"{name}.shape", n["dims"])], [out], name)
        elif op == "slice":
            node("Slice", [x, ints(f"{name}.from", [n["start"]]), ints(f"{name}.to", [n["stop"]]), ints(f"{name}.axis", [n["axis"]])], [out], name)
        else:
            p, b = n["layer"], layers[n["layer"]]
            k = type(b).__name__
            part = lambda s: weight(f"{p}.{s}", state[f"{p}.{s}"])
            wb = lambda: [part("weight")] + ([part("bias")] if b.use_bias else [])
            if k in ("Conv2D", "GroupConv2D", "DepthwiseConv2D"):
                node("Conv", [x, *wb()], [out], name, kernel_shape=b.kernel_size, strides=b.stride, dilations=b.dilation, group=b.groups, pads=b.pads(*xs[0].shape[2:]))
            elif k == "TransposedConv2D":
                t, l, bo, r = b.pads(0, 0)
                node("ConvTranspose", [x, *wb()], [out], name, kernel_shape=b.kernel_size, strides=b.stride, dilations=b.dilation,
                     pads=[t, l, max(bo, 0), max(r, 0)], output_padding=[max(-bo, 0), max(-r, 0)])
            elif k == "BatchNorm":
                node("BatchNormalization", [x, part("weight"), part("bias"), part("running_mean"), part("running_var")], [out], name, epsilon=b.eps)
            elif k in ACTS:
                node(ACTS[k], [x], [out], name, **({"alpha": b.alpha} if k == "LeakyReLU" else {}))
            elif k == "ReLU6":
                node("Clip", [x, floats("scalar_0.0", [0.0], []), floats("scalar_6.0", [6.0], [])], [out], name)
            elif k == "SiLU":
                node("Sigmoid", [x], [out + ".s"], name + ".s")
                node("Mul", [x, out + ".s"], [out], name)
            elif k == "GELU":
                node("Mul", [x, floats("gelu_a", [1 / math.sqrt(2)], [])], [out + ".a"], name + ".a")
                node("Erf", [out + ".a"], [out + ".b"], name + ".b")
                node("Add", [out + ".b", floats("gelu_b", [1.0], [])], [out + ".c"], name + ".c")
                node("Mul", [x, out + ".c"], [out + ".d"], name + ".d")
                node("Mul", [out + ".d", floats("gelu_c", [0.5], [])], [out], name)
            elif k in ("MaxPool2D", "AvgPool2D"):
                ph, pw, ceil = b.geometry()
                node("MaxPool" if k == "MaxPool2D" else "AveragePool", [x], [out], name, kernel_shape=b.kernel_size, strides=b.stride, pads=[ph, pw, ph, pw],
                     ceil_mode=ceil, **({} if k == "MaxPool2D" else {"count_include_pad": 0}))
            elif k == "GlobalAvgPool2D":
                node("GlobalAveragePool", [x], [out + ".m"], name + ".m")
                node("Flatten", [out + ".m"], [out], name, axis=1)
            elif k == "Upsample2D":
                node("Resize", [x, "", floats(f"{name}.scale", [1.0, 1.0, *map(float, b.scale)])], [out], name, mode="nearest", nearest_mode="floor",
                     coordinate_transformation_mode="asymmetric")
            elif k == "Flatten":
                node("Flatten", [x], [out], name, axis=1)
            elif k == "Dense":
                node("Gemm", [x, *wb()], [out], name, transB=1)
            elif k == "Dropout":
                node("Identity", [x], [out], name)
            else:
                raise ConfigError(f"{b.label()} ({p}) cannot be exported to ONNX.", "opset 17 has no deformable convolution.", "use nn.Conv2D there, or keep the model as .vn.")
    graph = (b"".join(_raw(1, n) for n in nodes) + _raw(2, "vanilla") + b"".join(_raw(5, t) for t in inits.values())
             + _raw(11, _value("images", ["batch", *model.input])) + b"".join(_raw(12, _value(names[o], ["batch", *sizes[o][1:]])) for o in g["outputs"]))
    h = model._head
    meta = {"name": model.name, "version": model.version, "task": model.task, "classes": "\n".join(model.class_names or []),
            "strides": ",".join(f"{s:g}" for s in h.strides) if h else ""}
    from . import __version__
    return (_int(1, 8) + _raw(2, "vanilla") + _raw(3, __version__) + _raw(7, graph) + _raw(8, _raw(1, "") + _int(2, 17))
            + b"".join(_raw(14, _raw(1, k) + _raw(2, v)) for k, v in meta.items()))


def export(model, path):
    path = os.fspath(path)
    if not path.endswith(".onnx"):
        raise ConfigError(f"cannot export to {path!r}.", "ONNX files end in .onnx.", f"model.onnx({path + '.onnx'!r})")
    write_atomic(path, to_bytes(model))
