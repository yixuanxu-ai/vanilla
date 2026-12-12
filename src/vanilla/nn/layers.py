"""The built-in layers."""

import math

from .. import _native as N
from .. import _trace
from ..errors import ConfigError, ShapeError, suggest
from ..tensor import Parameter, Tensor, constant_parameter, normal_parameter, zeros, ones
from .blocks import Block, LayerList, Sequential


def _pair(v, what, name):
    p = (v, v) if isinstance(v, int) else tuple(v) if isinstance(v, (list, tuple)) else ()
    if len(p) != 2 or any(not isinstance(a, int) or isinstance(a, bool) or a < 1 for a in p):
        raise ConfigError(f"{what}: {name} is {v!r}.", "it must be a positive whole number, or a pair of them.", f"e.g. {name}=3")
    return p


def _count(v, what, name):
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        raise ConfigError(f"{what}: {name} is {v!r}.", "it must be a positive whole number.", f"e.g. {name}=32")
    return v


def _show(p):
    return p[0] if p[0] == p[1] else p


def _maps(layer, x):
    if x.ndim != 4:
        raise ShapeError(f"{layer.label()} needs a (batch, channels, height, width) map, got {x.shape}.", None,
                         "use it before Flatten / GlobalAvgPool2D.")


def _need_channels(layer, x, example):
    _maps(layer, x)
    if x.shape[1] != layer.in_ch:
        raise ShapeError(f"{layer.label()}: in_ch is {layer.in_ch}, but the input has {x.shape[1]} channels.",
                         "the layer's in_ch must equal the channels of the tensor it receives.",
                         f"use {example(x.shape[1])}, or change the layer before it to output {layer.in_ch} channels.")


def same_pads(size, k, s, d):
    """(before, after) so that the output is ceil(size / s). Odd kernels pad evenly."""
    reach = d * (k - 1)
    if reach % 2 == 0:
        return reach // 2, reach // 2
    total = max((-(-size // s) - 1) * s + reach + 1 - size, 0)
    return total // 2, total - total // 2


class _Conv(Block):
    _leaf = True
    transposed = False

    def __init__(self, in_ch, out_ch, kernel_size, stride, dilation, padding, groups, bias):
        super().__init__()
        me = type(self).__name__
        self.in_ch, self.out_ch = _count(in_ch, me, "in_ch"), _count(out_ch, me, "out_ch")
        self.kernel_size = _pair(kernel_size, me, "kernel_size")
        self.stride, self.dilation = _pair(stride, me, "stride"), _pair(dilation, me, "dilation")
        self.groups = _count(groups, me, "groups")
        if padding not in ("same", "valid"):
            raise ConfigError(f"{me}: padding is {padding!r}.", 'it is "same" (output = ceil(size / stride)) or "valid" (no padding).',
                              'use padding="same" or padding="valid".')
        if in_ch % groups or out_ch % groups:
            raise ConfigError(f"{me}: {in_ch} -> {out_ch} channels cannot be split into {groups} groups.",
                              "in_ch and out_ch must both divide by groups.", f"use a multiple of {groups} for both.")
        self.padding = padding
        kh, kw = self.kernel_size
        fan = (out_ch if self.transposed else in_ch // groups) * kh * kw
        shape = (in_ch, out_ch, kh, kw) if self.transposed else (out_ch, in_ch // groups, kh, kw)
        self.weight = normal_parameter(shape, math.sqrt(2 / fan), round_axis=1 if self.transposed else 0)
        if bias:
            self.bias = constant_parameter((out_ch,), 0.0)
        self.use_bias = bool(bias)

    @property
    def _bias(self):
        return self.bias._h if self.use_bias else None

    def label(self):
        extra = "".join(f", {n}={_show(v)}" for n, v in (("stride", self.stride), ("dilation", self.dilation)) if v != (1, 1))
        if self.groups > 1 and not isinstance(self, DepthwiseConv2D):
            extra += f", groups={self.groups}"
        if self.padding != "same":
            extra += ', "valid"'
        k = self.kernel_size
        return f"{type(self).__name__}({self.in_ch}, {self.out_ch}, {k[0]}x{k[1]}{extra})"

    def config(self):
        return dict(in_ch=self.in_ch, out_ch=self.out_ch, kernel_size=list(self.kernel_size), stride=list(self.stride),
                    dilation=list(self.dilation), padding=self.padding, bias=self.use_bias)

    def pads(self, h, w):
        """top, left, bottom, right for an input of this size."""
        if self.padding == "valid":
            return (0, 0, 0, 0)
        (t, b), (l, r) = (same_pads(n, k, s, d) for n, k, s, d in zip((h, w), self.kernel_size, self.stride, self.dilation))
        return t, l, b, r

    def _check(self, x):
        _need_channels(self, x, lambda c: f"nn.{type(self).__name__}({c}, {self.out_ch}, ...)")
        pads = self.pads(*x.shape[2:])
        for n, k, d, p in zip(x.shape[2:], self.kernel_size, self.dilation, (pads[0] + pads[2], pads[1] + pads[3])):
            if n + p < d * (k - 1) + 1:
                raise ShapeError(f"{self.label()}: the filter reaches over {d * (k - 1) + 1} pixels, the input is {x.shape[2]}x{x.shape[3]}.",
                                 'padding="valid" needs an input at least as big as the filter.', 'use padding="same", or fewer strides before it.')
        return (N.C.c_int64 * 4)(*pads)

    def forward(self, x):
        p = self._check(x)
        return Tensor._wrap(N.lib.vn_conv(x._h, self.weight._h, self._bias, *self.stride, *self.dilation, self.groups, p))


class Conv2D(_Conv):
    """An ordinary convolution."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dilation=1, padding="same", bias=True):
        super().__init__(in_ch, out_ch, kernel_size, stride, dilation, padding, 1, bias)


class GroupConv2D(_Conv):
    """A convolution over `groups` independent sets of channels."""

    def __init__(self, in_ch, out_ch, kernel_size, groups, stride=1, dilation=1, padding="same", bias=True):
        super().__init__(in_ch, out_ch, kernel_size, stride, dilation, padding, groups, bias)

    def config(self):
        return {**super().config(), "groups": self.groups}


class DepthwiseConv2D(_Conv):
    """One filter per channel; the output has as many channels as the input."""

    def __init__(self, in_ch, kernel_size, stride=1, dilation=1, padding="same", bias=True):
        super().__init__(in_ch, in_ch, kernel_size, stride, dilation, padding, in_ch, bias)

    def config(self):
        c = super().config()
        del c["out_ch"]
        return c


class TransposedConv2D(_Conv):
    """Learned upsampling. "same" gives size * stride."""

    transposed = True

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dilation=1, padding="same", bias=True):
        super().__init__(in_ch, out_ch, kernel_size, stride, dilation, padding, 1, bias)

    def pads(self, h, w):
        """What is cropped from the full output: top, left, bottom, right (negative adds)."""
        if self.padding == "valid":
            return (0, 0, 0, 0)
        out = []
        for k, s, d in zip(self.kernel_size, self.stride, self.dilation):
            extra = d * (k - 1) + 1 - s
            out.append((extra // 2, extra - extra // 2) if extra >= 0 else (0, extra))
        (t, b), (l, r) = out
        return t, l, b, r

    def forward(self, x):
        _need_channels(self, x, lambda c: f"nn.TransposedConv2D({c}, {self.out_ch}, ...)")
        p = (N.C.c_int64 * 4)(*self.pads(0, 0))
        return Tensor._wrap(N.lib.vn_conv_transpose(x._h, self.weight._h, self._bias, *self.stride, *self.dilation, p))


class DeformableConv2D(_Conv):
    """A convolution whose filter taps move to offsets predicted from the input."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dilation=1, padding="same", bias=True):
        super().__init__(in_ch, out_ch, kernel_size, stride, dilation, padding, 1, bias)
        kh, kw = self.kernel_size
        # zero offsets: it starts as an ordinary convolution
        self.offset_weight = constant_parameter((2 * kh * kw, in_ch, kh, kw), 0.0)
        self.offset_bias = constant_parameter((2 * kh * kw,), 0.0)

    def forward(self, x):
        p = self._check(x)
        off = Tensor._wrap(N.lib.vn_conv(x._h, self.offset_weight._h, self.offset_bias._h, *self.stride, *self.dilation, 1, p))
        return Tensor._wrap(N.lib.vn_deform_conv(x._h, off._h, self.weight._h, self._bias, *self.stride, *self.dilation, p))


class SeparableConv2D(Block):
    """A depthwise convolution followed by a 1x1 convolution."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dilation=1, padding="same", bias=True):
        super().__init__()
        self.depthwise = DepthwiseConv2D(in_ch, kernel_size, stride, dilation, padding, bias)
        self.pointwise = Conv2D(in_ch, out_ch, 1, bias=bias)

    def label(self):
        d, p = self.depthwise, self.pointwise
        return f"SeparableConv2D({d.in_ch}, {p.out_ch}, {d.kernel_size[0]}x{d.kernel_size[1]}{'' if d.stride == (1, 1) else f', stride={_show(d.stride)}'})"

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class BatchNorm(Block):
    """Normalises each channel over the batch; uses running statistics outside training."""

    _leaf = True

    def __init__(self, ch, momentum=0.1, eps=1e-5):
        super().__init__()
        self.ch, self.momentum, self.eps = _count(ch, "BatchNorm", "ch"), float(momentum), float(eps)
        self.weight = constant_parameter((ch,), 1.0)
        self.bias = constant_parameter((ch,), 0.0)
        self._buffer("running_mean", zeros(ch))
        self._buffer("running_var", ones(ch))

    def label(self):
        return f"BatchNorm({self.ch})"

    def config(self):
        return dict(ch=self.ch, momentum=self.momentum, eps=self.eps)

    def forward(self, x):
        if x.ndim < 2 or x.shape[1] != self.ch:
            c = x.shape[1] if x.ndim > 1 else x.shape[0]
            raise ShapeError(f"BatchNorm({self.ch}): the input has {c} channels, not {self.ch}.", None, f"use nn.BatchNorm({c}).")
        return Tensor._wrap(N.lib.vn_batch_norm(x._h, self.weight._h, self.bias._h, self.running_mean._h, self.running_var._h,
                                                int(self._training), self.momentum, self.eps))


class _Act(Block):
    _leaf, kind, alpha = True, 0, 0.0

    def forward(self, x):
        return Tensor._wrap(N.lib.vn_act(x._h, self.kind, self.alpha))


class ReLU(_Act):
    """max(x, 0)"""
    kind = 0


class ReLU6(_Act):
    """min(max(x, 0), 6)"""
    kind = 1


class LeakyReLU(_Act):
    """x where positive, alpha * x where negative"""
    kind = 2

    def __init__(self, alpha=0.1):
        super().__init__()
        self.alpha = float(alpha)

    def config(self):
        return {"alpha": self.alpha}

    def label(self):
        return f"LeakyReLU({self.alpha:g})"


class Sigmoid(_Act):
    """1 / (1 + exp(-x))"""
    kind = 3


class Tanh(_Act):
    """tanh(x)"""
    kind = 4


class GELU(_Act):
    """x * Phi(x), the exact form"""
    kind = 5


class SiLU(_Act):
    """x * sigmoid(x)"""
    kind = 6


_ACTS = {"relu": ReLU, "relu6": ReLU6, "leaky_relu": LeakyReLU, "sigmoid": Sigmoid, "tanh": Tanh, "gelu": GELU, "silu": SiLU, "swish": SiLU}


def Activation(name):
    """An activation layer by name: nn.Activation("silu")."""
    key = str(name).lower()
    if key not in _ACTS:
        s = suggest(key, _ACTS)
        raise ConfigError(f"there is no activation {name!r}.", f"the names are {', '.join(_ACTS)}.", f"did you mean {s!r}?" if s else None)
    return _ACTS[key]()


class _Pool(Block):
    _leaf, maximum = True, 1

    def __init__(self, kernel_size=2, stride=None, padding="valid"):
        super().__init__()
        me = type(self).__name__
        self.kernel_size = _pair(kernel_size, me, "kernel_size")
        self.stride = self.kernel_size if stride is None else _pair(stride, me, "stride")
        if padding not in ("same", "valid"):
            raise ConfigError(f"{me}: padding is {padding!r}.", 'it is "same" or "valid".')
        if padding == "same" and any(k % 2 == 0 and k != s for k, s in zip(self.kernel_size, self.stride)):
            raise ConfigError(f'{me}: padding="same" with an even kernel {_show(self.kernel_size)} and stride {_show(self.stride)}.',
                              "an even window has no centre.", "use an odd kernel_size, or stride equal to it.")
        self.padding = padding

    def label(self):
        return f"{type(self).__name__}({self.kernel_size[0]}x{self.kernel_size[1]}, stride={_show(self.stride)})"

    def config(self):
        return dict(kernel_size=list(self.kernel_size), stride=list(self.stride), padding=self.padding)

    def geometry(self):
        """(pad_h, pad_w, ceil_mode)"""
        if self.padding == "valid":
            return 0, 0, 0
        ph, pw = (k // 2 if k % 2 else 0 for k in self.kernel_size)
        return ph, pw, int(any(k % 2 == 0 for k in self.kernel_size))

    def forward(self, x):
        _maps(self, x)
        ph, pw, ceil = self.geometry()
        if x.shape[2] + 2 * ph < self.kernel_size[0] or x.shape[3] + 2 * pw < self.kernel_size[1]:
            raise ShapeError(f"{self.label()}: the input is only {x.shape[2]}x{x.shape[3]}.", "the window does not fit.", "pool less, or start from a bigger input.")
        return Tensor._wrap(N.lib.vn_pool(x._h, self.maximum, *self.kernel_size, *self.stride, ph, pw, ceil))


class MaxPool2D(_Pool):
    """The largest value in each window."""


class AvgPool2D(_Pool):
    """The mean of each window (padding is not counted)."""
    maximum = 0


class GlobalAvgPool2D(Block):
    """The mean of each channel: (n, c, h, w) -> (n, c)."""

    _leaf = True

    def forward(self, x):
        _maps(self, x)
        y = Tensor._wrap(N.lib.vn_global_avg_pool(x._h))
        return y if y.ndim == 2 else Tensor._wrap(N.lib.vn_reshape(y._h, N.dims(x.shape[:2]), 2))


class Upsample2D(Block):
    """Repeats every pixel `scale` times in both directions."""

    _leaf = True

    def __init__(self, scale=2):
        super().__init__()
        self.scale = _pair(scale, "Upsample2D", "scale")

    def label(self):
        return f"Upsample2D({_show(self.scale)})"

    def config(self):
        return {"scale": list(self.scale)}

    def forward(self, x):
        _maps(self, x)
        return Tensor._wrap(N.lib.vn_upsample(x._h, *self.scale))


class Flatten(Block):
    """(n, ...) -> (n, everything else)."""

    _leaf = True

    def forward(self, x):
        d = (x.shape[0], x.size // x.shape[0])
        return Tensor._wrap(N.lib.vn_reshape(x._h, N.dims(d), 2))


class Dense(Block):
    """Multiplies a vector by a weight matrix and adds a bias."""

    _leaf = True

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features, self.out_features = _count(in_features, "Dense", "in_features"), _count(out_features, "Dense", "out_features")
        self.weight = normal_parameter((out_features, in_features), math.sqrt(2 / in_features))
        if bias:
            self.bias = constant_parameter((out_features,), 0.0)
        self.use_bias = bool(bias)

    def label(self):
        return f"Dense({self.in_features}, {self.out_features})"

    def config(self):
        return dict(in_features=self.in_features, out_features=self.out_features, bias=self.use_bias)

    def forward(self, x):
        if x.ndim != 2:
            raise ShapeError(f"{self.label()}: Dense needs a flat input, got {x.shape}.", "Dense multiplies a vector by a matrix.",
                             "put nn.Flatten() or nn.GlobalAvgPool2D() before it.")
        if x.shape[1] != self.in_features:
            raise ShapeError(f"{self.label()}: in_features is {self.in_features}, but the input has {x.shape[1]}.", None,
                             f"use nn.Dense({x.shape[1]}, {self.out_features}).")
        return Tensor._wrap(N.lib.vn_linear(x._h, self.weight._h, self.bias._h if self.use_bias else None))


class Dropout(Block):
    """Zeroes a random fraction `p` of the values while training."""

    _leaf = True

    def __init__(self, p=0.5):
        super().__init__()
        if not isinstance(p, (int, float)) or not 0 <= p < 1:
            raise ConfigError(f"Dropout: p is {p!r}.", "it is the fraction to drop, from 0 up to (not including) 1.", "e.g. nn.Dropout(0.1)")
        self.p = float(p)

    def label(self):
        return f"Dropout({self.p:g})"

    def config(self):
        return {"p": self.p}

    def forward(self, x):
        return Tensor._wrap(N.lib.vn_dropout(x._h, self.p, int(self._training)))


# ---------------------------------------------------------------------------
# composition
# ---------------------------------------------------------------------------

def concat(*xs, axis=1):
    """Join maps along their channels."""
    if len(xs) == 1 and isinstance(xs[0], (list, tuple)):
        xs = tuple(xs[0])
    if not xs or any(not isinstance(x, Tensor) for x in xs):
        raise ShapeError("concat needs tensors.", None, "nn.concat(a, b)")
    nd = xs[0].ndim
    if not isinstance(axis, int) or not -nd <= axis < nd:
        raise ShapeError(f"concat: axis {axis!r} does not exist in a tensor of shape {xs[0].shape}.", None, "use axis=1 for channels")
    axis %= nd
    for x in xs[1:]:
        if x.ndim != nd or any(i != axis and a != b for i, (a, b) in enumerate(zip(xs[0].shape, x.shape))):
            raise ShapeError(f"concat: {xs[0].shape} and {x.shape} cannot be joined.", "everything except the channels must be equal.",
                             "bring them to one size first, e.g. with nn.Upsample2D or a stride.")
    y = Tensor._wrap(N.lib.vn_concat(N.handles([x._h for x in xs]), len(xs), axis))
    _trace.op("concat", xs, y, axis=axis)
    return y


def add(*xs):
    """Sum maps of equal shape."""
    if len(xs) == 1 and isinstance(xs[0], (list, tuple)):
        xs = tuple(xs[0])
    if not xs:
        raise ShapeError("add needs tensors.", None, "nn.add(a, b)")
    y = xs[0]
    for x in xs[1:]:
        if x.shape != y.shape:
            raise ShapeError(f"add: {y.shape} and {x.shape} are different shapes.", "a sum needs equal maps.",
                             "match the channels with nn.Conv2D(..., kernel_size=1) and the size with a stride or nn.Upsample2D.")
        y = y + x
    return y


def _conv(i, o, k=3, s=1):
    return Sequential(Conv2D(i, o, k, s), BatchNorm(o), SiLU())


def _levels(layer, x, n=None):
    if not isinstance(x, (list, tuple)) or (n and len(x) != n):
        got = f"{len(x)} maps" if isinstance(x, (list, tuple)) else "one map"
        raise ShapeError(f"{layer.label()} needs a list of {n or 'several'} maps, got {got}.", None, "give nn.Backbone outputs=[...] with one index per map.")
    return list(x)


class Backbone(LayerList):
    """Layers run in order; `outputs` lists which of them are handed on, as a list of maps."""

    def __init__(self, *layers, outputs=None):
        super().__init__(layers)
        if outputs is not None:
            outputs = [outputs] if isinstance(outputs, int) else list(outputs)
            for o in outputs:
                if not isinstance(o, int) or not -len(layers) <= o < len(layers):
                    raise ConfigError(f"Backbone: outputs has {o!r}, but the layers are numbered 0 to {len(layers) - 1}.", None, "list indices of its layers.")
            outputs = [o % len(layers) for o in outputs]
        self.outputs = outputs

    def forward(self, x):
        maps = []
        for m in self:
            x = m(x)
            maps.append(x)
        return x if self.outputs is None else [maps[i] for i in self.outputs]


class Neck(Sequential):
    """Layers between backbone and head; each receives what the one before it returned."""


class FPN(Block):
    """Feature pyramid: carries coarse, meaningful maps down to the fine ones."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.in_ch = [_count(c, "FPN", "in_ch") for c in (in_ch if isinstance(in_ch, (list, tuple)) else [in_ch])]
        self.out_ch = _count(out_ch, "FPN", "out_ch")
        self.lateral = [Conv2D(c, out_ch, 1) for c in self.in_ch]
        self.smooth = [_conv(out_ch, out_ch) for _ in self.in_ch]
        self.up = Upsample2D(2)

    def label(self):
        return f"FPN({', '.join(map(str, self.in_ch))} -> {self.out_ch} ch)"

    def forward(self, x):
        x = _levels(self, x, len(self.in_ch))
        x = [m(v) for m, v in zip(self.lateral, x)]
        for i in range(len(x) - 2, -1, -1):
            x[i] = add(x[i], self.up(x[i + 1]))
        return [m(v) for m, v in zip(self.smooth, x)]


class PAN(Block):
    """Path aggregation: carries precise positions from the fine maps up to the coarse ones."""

    def __init__(self, ch, levels=3):
        super().__init__()
        self.ch, self.levels = _count(ch, "PAN", "ch"), _count(levels, "PAN", "levels")
        self.down = [_conv(ch, ch, 3, 2) for _ in range(levels - 1)] or None
        self.fuse = [_conv(ch, ch) for _ in range(levels - 1)] or None

    def label(self):
        return f"PAN({self.ch} ch)"

    def forward(self, x):
        x = _levels(self, x, self.levels)
        for i in range(1, len(x)):
            x[i] = self.fuse[i - 1](add(x[i], self.down[i - 1](x[i - 1])))
        return x


class DetectionHead(Block):
    """Predicts, for every cell of every level: a box (4), objectness (1), one score per class.

    `classes` may be left out: it is counted the first time the model meets a dataset.
    """

    def __init__(self, in_ch, classes=None):
        super().__init__()
        self.in_ch = [_count(c, "DetectionHead", "in_ch") for c in in_ch] if isinstance(in_ch, (list, tuple)) else _count(in_ch, "DetectionHead", "in_ch")
        if classes is not None:
            _count(classes, "DetectionHead", "classes")
        self.classes, self.strides = classes, None

    def label(self):
        c = self.in_ch if isinstance(self.in_ch, int) else ", ".join(map(str, self.in_ch))
        n = len(self.levels) if "levels" in self._layers else 0
        return f"DetectionHead({c} ch{f', {n} level' + 's' * (n != 1) if n else ''})"

    def config(self):
        return dict(in_ch=self.in_ch, classes=self.classes)

    def _build(self, n):
        chs = self.in_ch if isinstance(self.in_ch, list) else [self.in_ch] * n
        if len(chs) != n:
            raise ShapeError(f"DetectionHead has {len(chs)} in_ch values but receives {n} maps.", None, "give one in_ch per map.")
        self.levels = [Sequential(Conv2D(c, c, 3), BatchNorm(c), SiLU(), self._predictor(c, self.classes or 1)) for c in chs]

    @staticmethod
    def _predictor(c, classes):
        m = Conv2D(c, 5 + classes, 1)
        # start quiet: boxes at their default size, objects rare (p = 0.01)
        m.weight._load(bytes(4 * m.weight.size))
        m.bias._load(bytes(N.floats([0, 0, 0, 0, -4.6] + [0] * classes)))
        return m

    def _set_classes(self, classes, keep=None):
        """Resize the class outputs. `keep[i]` is the old index of new class i, or None."""
        for seq in self.levels:
            old = seq[3]
            new = self._predictor(old.in_ch, classes)
            width = old.in_ch * 4
            idx = list(range(5)) + [None if keep is None or k is None else 5 + k for k in (keep or [None] * classes)]
            for a, b, w in ((old.weight, new.weight, width), (old.bias, new.bias, 4)):
                src, dst = a.tobytes(), bytearray(b.tobytes())
                for i, j in enumerate(idx):
                    if j is not None:
                        dst[i * w:(i + 1) * w] = src[j * w:(j + 1) * w]
                b._load(bytes(dst))
            setattr(seq, "3", new)
        self.classes = classes

    def forward(self, x):
        single = isinstance(x, Tensor)
        x = [x] if single else _levels(self, x)
        if "levels" not in self._layers:
            self._build(len(x))
        if len(x) != len(self.levels):
            raise ShapeError(f"{self.label()} was built for {len(self.levels)} maps, got {len(x)}.")
        return [m(v) for m, v in zip(self.levels, x)]


LEAVES = {c.__name__: c for c in (Conv2D, GroupConv2D, DepthwiseConv2D, TransposedConv2D, DeformableConv2D, BatchNorm, ReLU, ReLU6, LeakyReLU,
                                  Sigmoid, Tanh, GELU, SiLU, MaxPool2D, AvgPool2D, GlobalAvgPool2D, Upsample2D, Flatten, Dense, Dropout)}
