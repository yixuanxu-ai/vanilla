"""Measuring a model: size, speed, quality, and the same network in other runtimes."""

import csv
import json
import math
import os
import tempfile
import time

from . import _native as N
from . import _plan, _ui, device as devices, vnfile as vnl
from .data import Dataset, Split
from .errors import ConfigError, numpy_for, options
from .tensor import manual_seed, randn


class Report:
    """The numbers of a benchmark. Quality is None when no dataset was given."""

    def __init__(self, **k):
        self.map50 = self.map50_95 = self.precision_score = self.recall = self.f1 = None
        self.images, self.per_class, self.compare = 0, {}, {}
        self.__dict__.update(k)

    def to_dict(self):
        return dict(self.__dict__)

    def save(self, path):
        """Write .json or .csv."""
        path = os.fspath(path)
        if path.endswith(".json"):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=1)
        elif path.endswith(".csv"):
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["metric", "value"])
                for k, v in self.to_dict().items():
                    if not isinstance(v, dict):
                        w.writerow([k, v])
                for c, d in self.per_class.items():
                    w.writerow([f"map50/{c}", d["map50"]])
                for r, d in self.compare.items():
                    for k, v in d.items():
                        w.writerow([f"{r}/{k}", v])
        else:
            raise ConfigError(f"cannot save a report to {path!r}.", "reports are .json or .csv.", "ev.save('bench.json')")

    def __repr__(self):
        q = f", mAP50 {self.map50:.3f}" if self.map50 is not None else ""
        return f"<benchmark {self.model}: {self.fps:.1f} FPS{q}>" if getattr(self, "fps", None) else f"<evaluation {self.model}{q}>"


def _scored(dataset):
    if isinstance(dataset, Split):
        return dataset
    if isinstance(dataset, Dataset):
        return dataset.val if len(dataset.val) else dataset.all
    raise ConfigError(f"dataset is {type(dataset).__name__}.", None, "pass vanilla.data.load(...), or one of its splits.")


def _quality(model, dataset, batch):
    from .train import Pictures, _modes, measure
    split = _scored(dataset)
    split._items
    if model.class_names != split.classes:
        if model.history or model._head.classes not in (None, len(split.classes)):
            raise ConfigError(f"{model.name} and the dataset have different classes.", f"the model has {model.class_names}, the data {split.classes}.",
                              "measure it on data with the model's classes.")
        model._see_classes(split.classes)
    mode, chunk = _modes({"mode": "auto", "chunk_size": "auto"}, split, None, model.input[1:])
    p = Pictures(split, model.input[1:], "chunk" if mode == "fast" else mode, chunk)
    bar = _ui.Bar("eval", len(split))
    try:
        r = measure(model, p, batch, loss=False, progress=lambda n: bar.update(n=n))
    finally:
        p.close()
    if bar.live:
        bar.close()
    names = model.class_names
    return dict(map50=r["map50"], map50_95=r["map50_95"], precision_score=r["precision"], recall=r["recall"], f1=r["f1"], confidence=r["confidence"],
                images=r["images"], scored=f"{split._owner.name} {split.name}", per_class={names[c]: v for c, v in r["per_class"].items()})


def _time(fn, seconds, least=10):
    """(mean, std) in ms after warming up."""
    for _ in range(3):
        fn()
    t, end = [], time.perf_counter() + seconds
    while len(t) < least or time.perf_counter() < end:
        a = time.perf_counter()
        fn()
        t.append(1000 * (time.perf_counter() - a))
    m = sum(t) / len(t)
    return m, math.sqrt(sum((v - m) ** 2 for v in t) / len(t))


def _in_torch(model):
    """The traced network as a PyTorch function: same layers, same weights."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    g, layers = model._graph, dict(model.named_layers())
    # channels-last is PyTorch's fast layout for convolutions on CPUs
    conv = lambda t: t.to(memory_format=torch.channels_last) if t.ndim == 4 else t
    state = {n: conv(torch.from_numpy(np.array(t))) for n, t in model._state()}

    def layer(b, p, x):
        k, s = type(b).__name__, lambda n: state.get(f"{p}.{n}")
        if k in ("Conv2D", "GroupConv2D", "DepthwiseConv2D"):
            t, l, bo, r = b.pads(*x.shape[2:])
            pad = (t, l)
            if (t, l) != (bo, r):
                x, pad = F.pad(x, (l, r, t, bo)), 0
            return F.conv2d(x, s("weight"), s("bias"), b.stride, pad, b.dilation, b.groups)
        if k == "TransposedConv2D":
            t, l, bo, r = b.pads(0, 0)
            y = F.conv_transpose2d(x, s("weight"), s("bias"), b.stride, 0, 0, 1, b.dilation)
            y = F.pad(y, (-l, -r, -t, -bo))
            if s("bias") is not None and (bo < 0 or r < 0):     # what padding adds is bias, not zero
                h, w = y.shape[2] + min(bo, 0), y.shape[3] + min(r, 0)
                m = torch.ones_like(y, dtype=torch.bool)
                m[:, :, :h, :w] = False
                y = torch.where(m, s("bias").view(1, -1, 1, 1), y)
            return y
        if k == "DeformableConv2D":
            from torchvision.ops import deform_conv2d
            t, l, bo, r = b.pads(*x.shape[2:])
            if (t, l) != (bo, r):
                raise ConfigError("DeformableConv2D with an even kernel has no PyTorch equivalent here.")
            off = F.conv2d(x, s("offset_weight"), s("offset_bias"), b.stride, (t, l), b.dilation)
            return deform_conv2d(x, off, s("weight"), s("bias"), b.stride, (t, l), b.dilation)
        if k == "BatchNorm":
            return F.batch_norm(x, s("running_mean"), s("running_var"), s("weight"), s("bias"), False, 0.0, b.eps)
        if k in ("MaxPool2D", "AvgPool2D"):
            ph, pw, ceil = b.geometry()
            if k == "MaxPool2D":
                return F.max_pool2d(x, b.kernel_size, b.stride, (ph, pw), ceil_mode=bool(ceil))
            return F.avg_pool2d(x, b.kernel_size, b.stride, (ph, pw), ceil_mode=bool(ceil), count_include_pad=False)
        return {"ReLU": F.relu, "ReLU6": F.relu6, "LeakyReLU": lambda v: F.leaky_relu(v, b.alpha), "Sigmoid": torch.sigmoid, "Tanh": torch.tanh, "GELU": F.gelu,
                "SiLU": F.silu, "GlobalAvgPool2D": lambda v: v.mean((2, 3)), "Flatten": lambda v: v.flatten(1), "Dropout": lambda v: v,
                "Dense": lambda v: F.linear(v, s("weight"), s("bias")),
                "Upsample2D": lambda v: F.interpolate(v, scale_factor=tuple(map(float, b.scale)), mode="nearest")}[k](x)

    def run(x):
        vals = {g["input"]: conv(x)}
        get = lambda r: vals[r] if isinstance(r, int) else r["scalar"] if "scalar" in r else state[r["param"]] if "param" in r else consts[r["const"]]
        for n in g["nodes"]:
            xs = [get(r) for r in n["in"]]
            op = n["op"]
            if op == "layer":
                y = layer(layers[n["layer"]], n["layer"], xs[0])
            elif op == "concat":
                y = torch.cat(xs, n["axis"])
            elif op == "reshape":
                y = xs[0].reshape([xs[0].shape[i] if d == 0 else d for i, d in enumerate(n["dims"])])
            elif op == "slice":
                y = xs[0].narrow(n["axis"], n["start"], n["stop"] - n["start"])
            else:
                y = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div}[op](*[torch.as_tensor(v) for v in xs])
            vals[n["out"]] = y
        return [vals[i] for i in g["outputs"]]

    consts = [torch.from_numpy(np.array(_plan.const(g, i))) for i in range(len(g["consts"]))]
    return run


def _compare(model, name, x, ours, seconds):
    np = numpy_for("compare=")
    threads = N.lib.vn_num_threads()
    a = np.array(x)
    if name == "pytorch":
        try:
            import torch
        except ImportError:
            return {"error": "PyTorch is not installed"}
        try:
            torch.from_numpy(a)
        except RuntimeError:
            return {"error": f"PyTorch {torch.__version__} does not work with NumPy {np.__version__} (try numpy<2)"}
        before = torch.get_num_threads()
        if hasattr(torch.backends, "nnpack"):
            torch.backends.nnpack.set_flags(False)      # old CPUs: it only logs that it cannot run
        torch.set_num_threads(threads)
        f, t = _in_torch(model), torch.from_numpy(a)
        try:
            with torch.inference_mode():
                ys = [y.numpy() for y in f(t)]
                ms, std = _time(lambda: f(t), seconds)
        finally:
            torch.set_num_threads(before)
        version = torch.__version__
    else:
        try:
            import onnxruntime as ort
        except ImportError:
            return {"error": "onnxruntime is not installed"}
        from .onnx import export
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.onnx")
            export(model, p)
            o = ort.SessionOptions()
            o.intra_op_num_threads = threads
            s = ort.InferenceSession(p, o, providers=["CPUExecutionProvider"])
        ys = s.run(None, {"images": a})
        ms, std = _time(lambda: s.run(None, {"images": a}), seconds)
        version = ort.__version__
    diff = max(float(np.abs(np.array(o) - y).max()) for o, y in zip(ours, ys))
    return {"version": version, "latency_ms": ms, "latency_std": std, "fps": 1000 / ms, "max_difference": diff}


@options("vanilla.benchmark")
def benchmark(model, dataset=None, device="auto", compare=(), batch_size=8, seconds=2.0, verbose=True):
    """Size, FLOPs, latency and throughput; with a dataset also mAP, precision and recall."""
    devices.resolve(device)
    if not hasattr(model, "_outputs"):
        raise ConfigError(f"benchmark takes a model, got {type(model).__name__}.", None, "vanilla.benchmark(vanilla.load('model.vn'))")
    compare = [compare] if isinstance(compare, str) else list(compare)
    if compare:
        numpy_for("compare=")
    for c in compare:
        if c not in ("pytorch", "onnxruntime"):
            raise ConfigError(f"cannot compare with {c!r}.", "the runtimes are 'pytorch' and 'onnxruntime'.")
    q = _quality(model, dataset, batch_size) if dataset is not None else {}
    manual_seed(0)
    x1 = randn(1, *model.input)
    xn = randn(batch_size, *model.input)
    ours = model._outputs(x1)
    ms, std = _time(lambda: model._outputs(x1), seconds)
    many, _ = _time(lambda: model._outputs(xn), seconds, 3)
    r = Report(model=model.name, device=devices.describe(), input=list(model.input), format=model.quantization or "fp32", parameters=model.num_parameters,
               bytes=len(vnl.file_bytes(model)), flops=_plan.flops(model), latency_ms=ms, latency_std=std, fps=1000 / ms,
               throughput=batch_size * 1000 / many, batch_size=batch_size, **q)
    r.compare = {c: _compare(model, c, x1, ours, seconds) for c in compare}
    if verbose:
        _print(r)
    return r


def _print(r):
    print(f"eval    {r.device} | input {r.input[1]}x{r.input[2]} | {r.format}")
    rows = [("parameters", f"{r.parameters:,}"), ("model size", f"{r.bytes / 1e6:.2f} MB"), ("FLOPs", f"{r.flops / 1e9:.3f} G"),
            ("latency", f"{r.latency_ms:.2f} ± {r.latency_std:.2f} ms (batch 1, forward pass)"), ("FPS", f"{r.fps:.1f}"),
            ("throughput", f"{r.throughput:.1f} img/s (batch {r.batch_size})")]
    if r.map50 is not None:
        rows += [("images", f"{r.images}  ({r.scored})"), ("mAP50", f"{r.map50:.3f}"), ("mAP50-95", f"{r.map50_95:.3f}"), ("precision", f"{r.precision_score:.3f}"),
                 ("recall", f"{r.recall:.3f}"), ("F1", f"{r.f1:.3f}")]
        if len(r.per_class) > 1:
            rows += [(f"  {c}"[:22], f"mAP50 {d['map50']:.3f} ({d['objects']} objects)") for c, d in r.per_class.items()]
    for c, d in r.compare.items():
        rows.append((c, d["error"] if "error" in d else f"{d['latency_ms']:.2f} ± {d['latency_std']:.2f} ms, largest output difference {d['max_difference']:.1e}"))
    w = max(len(a) for a, _ in rows) + 2
    print(f"{'metric':<{w}}value")
    for a, b in rows:
        print(f"{a:<{w}}{b}")


@options("vanilla.evaluate")
def evaluate(model, dataset, device="auto", batch_size=8):
    """Only the quality: mAP50, mAP50-95, precision and recall."""
    devices.resolve(device)
    return Report(model=model.name, **_quality(model, dataset, batch_size))
