"""Reading a traced model: shapes, FLOPs, and the engine's fused inference plan."""

import os

from . import _native as N
from .errors import EngineError
from .tensor import Tensor, full, grad_mode, zeros


def const(graph, i):
    c = graph["consts"][i]
    t = full(tuple(c["shape"]), 0.0)
    t._load(bytes.fromhex(c["data"]))
    return t


def _walk(model):
    """Run the trace on zeros, yielding (node, inputs, output)."""
    from .model import run_node
    g = model._graph
    layers, state = dict(model.named_layers()), dict(model._state())
    vals = {g["input"]: zeros(1, *model.input)}
    with grad_mode(False):
        for n in g["nodes"]:
            xs = [vals[r] if isinstance(r, int) else r["scalar"] if "scalar" in r else state[r["param"]] if "param" in r else const(g, r["const"])
                  for r in n["in"]]
            vals[n["out"]] = run_node(n, xs, layers)
            yield n, xs, vals[n["out"]]


def shapes(model):
    """path -> output shapes (without the batch) of every layer and block."""
    g = model._graph
    by_id, made, read_after = {g["input"]: model.input}, {}, {}
    nodes = list(g["nodes"])
    for n, _, y in _walk(model):
        by_id[n["out"]] = tuple(y.shape[1:])
        if n["op"] == "layer":
            parts = n["layer"].split(".")
            for i in range(1, len(parts) + 1):
                made.setdefault(".".join(parts[:i]), set()).add(n["out"])
    # a block's outputs are the values it made that something outside it reads. An add or concat is not a layer:
    # it is placed in the deepest block that holds all its inputs (a residual's sum belongs to the residual's parent)
    maker = {}

    def common(paths):
        parts = [p.split(".") if p else [] for p in paths]
        out = []
        for level in zip(*parts) if parts else ():
            if len(set(level)) != 1:
                break
            out.append(level[0])
        return ".".join(out)

    for n in nodes:
        if n["op"] == "layer":
            who = n["layer"]
        else:
            who = common([maker.get(r, "") for r in n["in"] if isinstance(r, int)])
        maker[n["out"]] = who
        for r in n["in"]:
            if isinstance(r, int):
                read_after.setdefault(r, []).append(who)
    out = {}
    for path, ids in made.items():
        inside = lambda w: w is not None and (w == path or w.startswith(path + "."))
        last = [i for i in sorted(ids) if i in g["outputs"] or any(not inside(w) for w in read_after.get(i, []))]
        # sums inside a pyramid are not layers, so fall back to the last value made
        out[path] = [by_id[i] for i in last] or [by_id[max(ids)]]
        kind = path.split(".")[0]
    for p, b in model.named_layers():
        if type(b).__name__ in ("FPN", "PAN") or getattr(b, "_label", "").startswith(("FPN(", "PAN(")):
            ends = [q for q in out if q.startswith(p + ".") and q.count(".") == p.count(".") + 2 and (".smooth." in q or ".fuse." in q)]
            if ends:
                got = [out[q][-1] for q in ends]
                if "PAN" in b.label():
                    first = got[0]
                    got = [(first[0], first[1] * 2, first[2] * 2)] + got
                out[p] = got
    return out


def flops(model):
    """Multiply-adds x 2 of every convolution and dense layer, for one picture."""
    layers, total = dict(model.named_layers()), 0
    for n, xs, y in _walk(model):
        if n["op"] != "layer":
            continue
        b, k = layers[n["layer"]], type(layers[n["layer"]]).__name__
        if k in ("Conv2D", "GroupConv2D", "DepthwiseConv2D", "DeformableConv2D"):
            kh, kw = b.kernel_size
            area = y.shape[2] * y.shape[3] * kh * kw * b.in_ch // b.groups
            total += 2 * area * b.out_ch
            if k == "DeformableConv2D":
                total += 2 * area * 2 * kh * kw
        elif k == "TransposedConv2D":
            total += 2 * xs[0].shape[2] * xs[0].shape[3] * b.kernel_size[0] * b.kernel_size[1] * b.in_ch * b.out_ch
        elif k == "Dense":
            total += 2 * b.in_features * b.out_features
    return total


class _Unsupported(Exception):
    pass


def _spec(model, tensors=None):
    """The model as the engine's plan text plus its weights. `tensors` overrides weights."""
    g, layers = model._graph, dict(model.named_layers())
    state = {**dict(model._state()), **(tensors or {})}
    lines, weights, sh = [], {}, {g["input"]: (1, *model.input)}
    c, h, w = model.input
    lines.append(f"input\tx\t\tv{g['input']}\t-1;{c};{h};{w}")

    def weight(name, t):
        weights.setdefault(name, t)
        return name

    def ref(r):
        if isinstance(r, int):
            return f"v{r}"
        if "param" in r:
            return weight(r["param"], state[r["param"]])
        if "scalar" in r:
            return weight(f"scalar:{r['scalar']!r}", full((1,), r["scalar"]))
        return weight(f"const:{r['const']}", const(g, r["const"]))

    acts = {"ReLU": "relu", "ReLU6": "relu6", "LeakyReLU": "leaky", "Sigmoid": "sigmoid", "Tanh": "tanh", "GELU": "gelu", "SiLU": "silu"}
    for i, (n, xs, y) in enumerate(_walk(model)):
        out, x = f"v{n['out']}", ref(n["in"][0])
        name, op = f"{n.get('layer', n['op'])}#{i}", n["op"]
        emit = lambda kind, ins, o=out, attrs="", nm=name: lines.append(f"{kind}\t{nm}\t{','.join(ins)}\t{o}\t{attrs}")
        join = lambda v: ";".join(map(str, v))
        if op in ("add", "sub", "mul", "div"):
            emit(op, [ref(r) for r in n["in"]])
        elif op == "concat":
            emit("concat", [ref(r) for r in n["in"]], attrs=str(n["axis"]))
        elif op == "reshape":
            emit("reshape", [x], attrs=join(n["dims"]))
        elif op != "layer":
            raise _Unsupported(op)
        else:
            p, b = n["layer"], layers[n["layer"]]
            k = type(b).__name__
            part = lambda s: weight(f"{p}.{s}", state[f"{p}.{s}"])
            if k in ("Conv2D", "GroupConv2D", "DepthwiseConv2D"):
                emit("conv", [x, part("weight")] + ([part("bias")] if b.use_bias else []),
                     attrs=join([*b.stride, *b.dilation, b.groups, *b.pads(*xs[0].shape[2:])]))
            elif k == "TransposedConv2D":
                emit("convt", [x, part("weight")] + ([part("bias")] if b.use_bias else []), attrs=join([*b.stride, *b.dilation, *b.pads(0, 0)]))
            elif k == "BatchNorm":
                emit("bn", [x, *map(part, ("weight", "bias", "running_mean", "running_var"))], attrs=repr(b.eps))
            elif k in acts:
                emit(acts[k], [x], attrs=repr(b.alpha) if k == "LeakyReLU" else "")
            elif k in ("MaxPool2D", "AvgPool2D"):
                emit("maxpool" if k == "MaxPool2D" else "avgpool", [x], attrs=join([*b.kernel_size, *b.stride, *b.geometry()]))
            elif k == "GlobalAvgPool2D":
                emit("gap", [x], out + "_m")
                emit("reshape", [out + "_m"], attrs=f"0;{y.shape[1]}", nm=name + "r")
            elif k == "Flatten":
                emit("reshape", [x], attrs="0;-1")
            elif k == "Dense":
                emit("gemm", [x, part("weight")] + ([part("bias")] if b.use_bias else []))
            elif k == "Dropout":
                emit("identity", [x])
            elif k == "Upsample2D":
                # (n,c,h,1,w,1) * ones(1,1,1,f,1,f) repeats each pixel f x f times
                _, ch, hh, ww = xs[0].shape
                fh, fw = b.scale
                emit("reshape", [x], out + "_a", f"-1;{ch};{hh};1;{ww};1", name + "a")
                emit("mul", [out + "_a", weight(f"ones:{fh}x{fw}", full((1, 1, 1, fh, 1, fw), 1.0))], out + "_b", nm=name + "b")
                emit("reshape", [out + "_b"], attrs=f"-1;{ch};{hh * fh};{ww * fw}", nm=name + "c")
            else:
                raise _Unsupported(k)
    lines.append(f"output\t\t{','.join(f'v{o}' for o in g['outputs'])}\t\t")
    return "\n".join(lines), weights


def _args(spec, weights):
    return spec.encode(), "\n".join(weights).encode(), N.handles([t._h for t in weights.values()]), len(weights)


class Plan:
    """The model compiled by the engine: BatchNorm folded, activations and sums fused."""

    def __init__(self, h, outputs):
        self._h, self.outputs = h, outputs

    @classmethod
    def build(cls, model, tensors=None):
        """None when a layer has no fused kernel (the model then runs layer by layer)."""
        if os.environ.get("VANILLA_PLAN") == "0":
            return None
        try:
            spec, weights = _spec(model, tensors)
        except _Unsupported:
            return None
        h = N.lib.vn_plan_new(*_args(spec, weights))
        if not h:
            raise EngineError("the inference plan could not be built.", N.last_error(), "run with VANILLA_PLAN=0, and please report this")
        return cls(h, len(model._graph["outputs"]))

    def run(self, x):
        ys = (N.H * self.outputs)()
        N.check(N.lib.vn_plan_run(self._h, x._h, ys, self.outputs))
        return [Tensor._wrap(y) for y in ys]

    def __del__(self):
        if getattr(self, "_h", None) and N is not None:
            N.lib.vn_plan_free(self._h)


def unsupported(model):
    """Why the engine cannot run the model, or None."""
    try:
        _spec(model)
    except _Unsupported as e:
        return f"{e} has no engine kernel yet."
    return None


def engine_bytes(model):
    """The engine's optimized program as .vn bytes, or None when a layer has no engine kernel."""
    import ctypes as C
    try:
        spec, weights = _spec(model)
    except _Unsupported:
        return None
    n = N.Z()
    p = N.lib.vn_plan_bytes(*_args(spec, weights), C.byref(n))
    if not p:
        raise EngineError("the engine could not write the model.", N.last_error(), "save it with engine=False, and please report this")
    try:
        return C.string_at(p, n.value)
    finally:
        N.lib.vn_image_free(p, n.value)


def save(model, path):
    try:
        spec, weights = _spec(model)
    except _Unsupported as e:
        raise EngineError(f"{e} has no engine kernel yet, so the engine cannot run this model on its own.", None, "save it with model.save(): vanilla runs it") from None
    N.check(N.lib.vn_plan_save(*_args(spec, weights), os.fsencode(path)))
