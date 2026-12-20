"""nn.Model: a detector you can train, measure, run, save and export."""

from . import _native as N
from . import _plan, _trace
from . import vnfile as vnl
from .errors import ConfigError, ShapeError, VanillaError, options
from .nn.blocks import Block, Group
from .nn.layers import LEAVES, DetectionHead
from .tensor import Tensor, grad_mode, zeros


class Model(Block):
    """Base class of models: layers in __init__, flow in forward()."""

    def __init__(self, name=None, version="1.0.0", task="detect", input=None, epochs=None):
        super().__init__()
        d = self.__dict__
        if task != "detect":
            raise ConfigError(f"task is {task!r}.", "vanilla trains object detectors only.", 'use task="detect".')
        if input is None:
            raise ConfigError(f"{type(self).__name__} has no input shape.", "layers are checked against it when the model is created.",
                              "super().__init__(input=[3, 320, 320])")
        if not isinstance(input, (list, tuple)) or len(input) != 3 or any(not isinstance(v, int) or v < 1 for v in input):
            raise ConfigError(f"input is {input!r}.", "it is [channels, height, width].", "input=[3, 320, 320]")
        if input[0] != 3:
            raise ConfigError(f"input has {input[0]} channels.", "pictures are read as 3-channel RGB.", f"input=[3, {input[1]}, {input[2]}]")
        d["name"], d["version"], d["task"] = name or type(self).__name__, str(version), task
        d["input"], d["epochs"] = tuple(input), epochs
        d["class_names"], d["quantization"], d["history"] = None, None, []
        d["_graph"], d["_compiled"], d["_resume"] = None, None, None

    # plain settings, not layers
    def __setattr__(self, k, v):
        if k in ("name", "version", "task", "input", "epochs", "class_names", "quantization", "history", "_graph", "_compiled", "_resume"):
            self.__dict__[k] = v
        else:
            super().__setattr__(k, v)

    def _finish(self):
        """Run forward() once on the declared input: checks every shape and records the flow."""
        if self._graph is not None:
            return
        x = zeros(1, *self.input)
        with _trace.Tracer() as t, grad_mode(False):
            first = t.new(x)
            try:
                y = self.forward(x)
            except VanillaError as e:
                path = next((p for p, b in self.named_layers() if b is getattr(e, "layer", None)), None)
                if path and e.message.startswith(e.layer.label()):
                    n = len(e.layer.label())
                    e.message = f"{e.message[:n]} ({path}){e.message[n:]}"
                raise
        outs = list(y) if isinstance(y, (list, tuple)) else [y]
        if not outs or any(not isinstance(o, Tensor) or o._ref is None or o._ref[0] is not t for o in outs):
            raise ConfigError(f"{type(self).__name__}.forward() did not return a tensor computed from its input.", None,
                              "end forward() with a return, e.g. return self.head(x)")
        paths = {}
        for p, b in self.named_layers():
            paths.setdefault(id(b), p)
        params = {}
        for p, v in self._state():
            params.setdefault(id(v), p)
        nodes = []
        for n in t.nodes:
            n = dict(n)
            if n["op"] == "layer":
                b = n["layer"]
                if id(b) not in paths:
                    raise ConfigError(f"{b.label()} is created inside forward().", "its weights would be new every time.",
                                      "create it in __init__ as self.something and use that in forward().")
                n["layer"] = paths[id(b)]
            n["in"] = [{"param": params[id(r["param"])]} if isinstance(r, dict) and "param" in r else r for r in n["in"]]
            nodes.append(n)
        self._graph = {"input": first, "outputs": [o._ref[1] for o in outs], "list": isinstance(y, (list, tuple)), "nodes": nodes,
                       "consts": [{"shape": list(c.shape), "data": c.tobytes().hex()} for c in t.consts]}
        h = self._head
        if h is not None:
            h.strides = [self.input[1] / o.shape[2] for o in outs]
            if h.classes is not None and self.class_names is None:
                self.class_names = [str(i) for i in range(h.classes)]

    @property
    def _head(self):
        return next((b for _, b in self.named_layers() if isinstance(b, DetectionHead)), None)

    def _need_head(self, what):
        h = self._head
        if h is None:
            raise ConfigError(f"{self.name} has no DetectionHead, so it cannot {what}.", "the head turns feature maps into boxes.",
                              "end the model with self.head = nn.DetectionHead(in_ch=...)")
        return h

    @property
    def classes(self):
        return list(self.class_names or [])

    def _see_classes(self, names):
        """Match the head to a dataset's classes, keeping what was learnt about shared ones."""
        head, names = self._need_head("detect"), list(names)
        if self.class_names == names:
            return
        placeholder = self.class_names is None or self.class_names == [str(i) for i in range(len(self.class_names))]
        if placeholder and head.classes in (None, len(names)):
            if head.classes is None:
                head._set_classes(len(names))
        elif placeholder and head.classes != len(names) and not self.history:
            raise ConfigError(f"the head has classes={head.classes}, the dataset has {len(names)}.", f"its classes are {', '.join(names[:8])}{'...' * (len(names) > 8)}.",
                              "leave classes= out: it is counted from the data.")
        else:
            old = self.class_names or []
            head._set_classes(len(names), [old.index(n) if n in old else None for n in names])
        self.class_names = names
        self._touched()

    def _touched(self):
        """Weights or layers changed: drop the inference plan."""
        self._compiled = None

    # -- running ----------------------------------------------------------
    def __call__(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if x.ndim != 4 or x.shape[1] != self.input[0]:
            raise ShapeError(f"{self.name} takes (batch, {self.input[0]}, height, width), got {x.shape}.")
        return self.forward(x)

    def _outputs(self, x, state=None):
        """Raw outputs as a list, through the fused plan when the layers allow it."""
        if tuple(x.shape[1:]) == self.input:
            if state is not None:
                plan = state
            else:
                if self._compiled is None:
                    self._compiled = _plan.Plan.build(self) or False
                plan = self._compiled
            if plan:
                return plan.run(x)
        with grad_mode(False):
            y = self(x)
        return list(y) if isinstance(y, (list, tuple)) else [y]

    def predict(self, x):
        """Raw outputs (one map per level) for a batch of shape (n, 3, height, width), values 0..1."""
        x = x if isinstance(x, Tensor) else Tensor(x)
        if x.ndim != 4 or x.shape[1] != self.input[0]:
            raise ShapeError(f"predict takes (batch, {self.input[0]}, height, width), got {x.shape}.", None, "use model.infer(...) for pictures.")
        return self._outputs(x)

    def summary(self):
        """Print the model's data sheet and one row per layer."""
        n = len(self.class_names) if self.class_names else None
        rows = [(f"PART   {self.name}", f"REV    {self.version}"),
                (f"TASK   {self.task} ({n} class{'es' * (n != 1)})" if n else f"TASK   {self.task} (classes: from the data)", f"EPOCHS {self.epochs or '-'}"),
                (f"INPUT  {' x '.join(map(str, self.input))}", f"PARAMS {self.num_parameters:,}")]
        for a, b in rows:
            print(f"| {a:<44}{b:<20} |")
        shapes = _plan.shapes(self)
        rows = [("path", "Layer", "Output shape", "Params")]
        for p, b in self._rows():
            s = shapes.get(p)
            rows.append((p, b.label(), "" if s is None else str(s[0] if len(s) == 1 else s), f"{b.num_parameters:,}"))
        w = [max(len(r[i]) for r in rows) + 2 for i in range(3)]
        print()
        for r in rows:
            print(f"{r[0]:<{w[0]}}{r[1]:<{w[1]}}{r[2]:<{w[2]}}{r[3]:>9}")
        print(f"\ntotal {self.num_parameters:,} parameters, {_plan.flops(self) / 1e9:.3f} GFLOPs at {self.input[1]}x{self.input[2]}")

    def _rows(self):
        from .nn.layers import Backbone, Neck
        for n, b in self._layers.items():
            kind = getattr(b, "_kind", None)
            if isinstance(b, (Backbone, Neck)) or kind in ("Backbone", "Neck"):
                for m, c in b._layers.items():
                    yield f"{n}.{m}", c
            else:
                yield n, b

    # -- the workflow, implemented in their own modules --------------------
    @options("train")
    def train(self, train, validation=None, epochs=None, device="auto", checkpoints=None, batch_size=16, learning_rate="auto", optimizer="adamw",
              weight_decay=5e-4, momentum=0.9, warmup=1, schedule="cosine", augment=True, ema=True, patience=30, save_every="auto", autosave=10,
              on_epoch_end=None, graph=False, qat=None, mode="auto", chunk_size="auto", seed=0, resume=True):
        """Train on a dataset split. Returns the history: one dict per epoch. See docs/training.md."""
        from .train import run
        k = {a: b for a, b in locals().items() if a not in ("self", "run")}
        return run(self, **k)

    @options("fineTune")
    def fine_tune(self, train, validation=None, epochs=30, freeze=(), device="auto", checkpoints=None, batch_size=16, learning_rate="auto", optimizer="adamw",
                  weight_decay=5e-4, momentum=0.9, warmup=1, schedule="cosine", augment=True, ema=True, patience=30, save_every="auto", autosave=10,
                  on_epoch_end=None, graph=False, qat=None, mode="auto", chunk_size="auto", seed=0, resume=True):
        """Train further on new data, optionally with layers frozen (paths from summary())."""
        from .train import run
        k = {a: b for a, b in locals().items() if a not in ("self", "run")}
        return run(self, fine_tuning=True, **k)

    fineTune = fine_tune

    @options("infer")
    def infer(self, source, output=None, conf=0.25, iou=0.45, max_det=300, limit=None, batch_size=8, device="auto"):
        """Detect objects in a picture, a folder, an array or a dataset. Returns a Run."""
        from .infer import run
        return run(self, source, output, conf, iou, max_det, limit, batch_size, device)

    @options("save")
    def save(self, path, training=True, engine="auto"):
        """Write a .vn file. training=False leaves out the training state (and makes the file
        runnable by vanilla-core on its own); engine=True/False forces the engine's program in or out."""
        if engine not in ("auto", True, False):
            raise ConfigError(f"engine is {engine!r}.", 'it is "auto", True or False.')
        vnl.save(self, path, self._resume if training else None, engine)

    @options("onnx")
    def onnx(self, source, output=None):
        """Write ONNX (opset 17, float32, any batch size): model.onnx("model.onnx") exports this
        model, model.onnx("model.vn", "model.onnx") exports a saved one."""
        from .onnx import export
        if output is None:
            return export(self, source)
        return export(vnl.load(source), output)

    @options("export_engine")
    def export_engine(self, path):
        """Write only the engine's program: a .vn file for vanilla-core, which vanilla cannot train."""
        vnl.check_path(path)
        _plan.save(self, path)

    def copy(self):
        return vnl.from_bytes(vnl.to_bytes(self), "copy")


class LoadedModel(Model):
    """A model read from a file: its flow is the saved trace, so no class is needed."""

    def __init__(self, header):
        m = header["meta"]
        super().__init__(m["name"], m["version"], m["task"], m["input"], m["epochs"])
        self.class_names, self.quantization, self.history = m["classes"], m["quantization"], m.get("history", [])
        self._graph = header["graph"]
        heads = []
        for r in header["layers"]:
            path, kind = r["path"], r["type"]
            if any(path.startswith(h + ".") for h in heads):
                continue
            *parents, name = path.split(".")
            at = self
            for p in parents:
                at = at._layers[p]
            if kind == "DetectionHead":
                b = DetectionHead(**r["config"])
                b._build(r["levels"])
                b.strides = r["strides"]
                heads.append(path)
            elif kind in LEAVES:
                b = LEAVES[kind](**r["config"])
            else:
                b = Group(r["label"])
                b.__dict__["_kind"] = kind
            setattr(at, name, b)
        from .tensor import constant_parameter
        have = dict(self._state())
        for path, shape in header["params"]:
            if path not in have:
                *parents, name = path.split(".")
                at = self
                for p in parents:
                    at = at._layers[p]
                setattr(at, name, constant_parameter(tuple(shape), 0.0))

    def label(self):
        return self.name

    def forward(self, x):
        g = self._graph
        layers, state = dict(self.named_layers()), dict(self._state())
        vals, left = {g["input"]: x}, {}
        for n in g["nodes"]:
            for r in n["in"]:
                if isinstance(r, int):
                    left[r] = left.get(r, 0) + 1
        for r in g["outputs"]:
            left[r] = left.get(r, 0) + 1

        def get(r):
            if isinstance(r, int):
                left[r] -= 1
                return vals[r] if left[r] else vals.pop(r)
            if "scalar" in r:
                return r["scalar"]
            if "param" in r:
                return state[r["param"]]
            return _plan.const(g, r["const"])

        for n in g["nodes"]:
            xs = [get(r) for r in n["in"]]
            vals[n["out"]] = run_node(n, xs, layers)
        ys = [get(r) for r in g["outputs"]]
        return ys if g["list"] else ys[0]


def run_node(n, xs, layers):
    from .nn.layers import concat
    op = n["op"]
    if op == "layer":
        return layers[n["layer"]](xs[0])
    if op in ("add", "sub", "mul", "div"):
        a, b = xs
        return {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "div": lambda: a / b}[op]()
    if op == "concat":
        return concat(*xs, axis=n["axis"])
    if op == "reshape":
        return xs[0].reshape([xs[0].shape[i] if d == 0 else d for i, d in enumerate(n["dims"])])
    if op == "slice":
        return xs[0][(slice(None),) * n["axis"] + (slice(n["start"], n["stop"]),)]
    raise ConfigError(f"unknown operation {op!r} in a saved model.", None, "update vanilla: pip install -U pyvanilla")
