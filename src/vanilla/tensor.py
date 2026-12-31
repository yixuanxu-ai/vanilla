"""Tensors: float32 arrays with automatic differentiation, held by the engine."""

import contextlib
import ctypes as C

from . import _native as N
from . import _trace
from .errors import ConfigError, EngineError, ShapeError, numpy_for

_grad = False


@contextlib.contextmanager
def grad_mode(on):
    """Record a graph for backward() inside the block (or don't)."""
    global _grad
    before, _grad = _grad, on
    N.lib.vn_set_grad(int(on))
    try:
        yield
    finally:
        _grad = before
        N.lib.vn_set_grad(int(before))


def enable_grad():
    """`with vanilla.enable_grad():` records operations so that `.backward()` works."""
    return grad_mode(True)


def no_grad():
    return grad_mode(False)


def _shape(dims):
    if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
        dims = dims[0]
    if not dims or len(dims) > 6 or any(not isinstance(d, int) or d < 1 for d in dims):
        raise ShapeError(f"{tuple(dims)} is not a tensor shape.", "a shape is 1 to 6 positive whole numbers.", "e.g. vanilla.zeros(1, 3, 64, 64)")
    return tuple(dims)


class Tensor:
    """A float32 array. `.shape` is a tuple; `+ - * /` broadcast; slices take parts of it."""

    __slots__ = ("_h", "shape", "_ref", "_owner", "__weakref__")

    def __init__(self, data, requires_grad=False):
        arr, shape = _floats(data)
        self._set(N.lib.vn_from(C.cast(arr, N.H), N.dims(shape), len(shape), int(requires_grad)))

    def _set(self, h):
        if not h:
            raise EngineError(N.last_error())
        d = (N.Z * 6)()
        n = N.lib.vn_dims(h, d)
        self._h, self.shape, self._ref, self._owner = h, tuple(d[:n]), None, None
        return self

    @classmethod
    def _wrap(cls, h):
        return cls.__new__(cls)._set(h)

    def __del__(self):
        h = getattr(self, "_h", None)
        if h and N is not None and N.lib is not None:
            N.lib.vn_free(h)

    # -- reading ----------------------------------------------------------
    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def _buffer(self):
        b = (N.F * self.size)()
        N.check(N.lib.vn_read(self._h, b, self.size))
        return b

    def tobytes(self):
        return bytes(self._buffer())

    @property
    def __array_interface__(self):
        return {"version": 3, "shape": self.shape, "typestr": "<f4", "data": memoryview(self._buffer()).cast("B")}

    def numpy(self):
        """A NumPy copy (needs numpy installed)."""
        return numpy_for("x.numpy()").array(self)

    def tolist(self):
        flat = list(self._buffer())
        for d in reversed(self.shape[1:]):
            flat = [flat[i:i + d] for i in range(0, len(flat), d)]
        return flat

    def item(self):
        if self.size != 1:
            raise ShapeError(f"item() needs one value, this tensor is {self.shape}.", None, "use .tolist() or .numpy()")
        return self._buffer()[0]

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        if self.size > 12:
            return f"Tensor(shape={self.shape})"
        return f"Tensor({self.tolist()}, shape={self.shape})"

    # -- autograd ---------------------------------------------------------
    @property
    def requires_grad(self):
        return bool(N.lib.vn_requires_grad(self._h))

    @property
    def grad(self):
        g = N.lib.vn_grad(self._h)
        return Tensor._wrap(g) if g else None

    def zero_grad(self):
        N.lib.vn_zero_grad(self._h)

    def backward(self):
        if self.size != 1:
            raise ShapeError(f"backward() needs a single number, this tensor is {self.shape}.", None, "reduce it first: loss.mean().backward()")
        if not self.requires_grad:
            raise ConfigError("backward() on a tensor without a graph.", "operations are only recorded inside vanilla.enable_grad().",
                              "compute the loss inside `with vanilla.enable_grad():`")
        N.check(N.lib.vn_backward(self._h))

    def detach(self):
        return Tensor._wrap(N.lib.vn_detach(self._h))

    def _assign(self, other):
        N.check(N.lib.vn_assign(self._h, other._h))

    def _take(self, other):
        """Take the values of `other` (a Tensor: storage shared until one of them is written; else its bytes)."""
        if isinstance(other, Tensor):
            if other.shape != self.shape:
                raise EngineError(f"cannot take a tensor of shape {other.shape} into one of shape {self.shape}")
            N.check(N.lib.vn_assign(self._h, other._h))
        else:
            self._load(other.tobytes())

    def _load(self, raw):
        """Replace the values from little-endian float32 bytes."""
        b = (C.c_char * len(raw)).from_buffer_copy(raw)
        N.check(N.lib.vn_write(self._h, C.cast(b, N.H), len(raw) // 4))

    # -- operations -------------------------------------------------------
    def _binary(self, op, other, swap=False):
        if isinstance(other, (int, float)):
            other, scalar = full((1,), float(other)), float(other)
        elif isinstance(other, Tensor):
            scalar = None
        else:
            return NotImplemented
        a, b = (other, self) if swap else (self, other)
        name = ("add", "sub", "mul", "div")[op]
        n = max(a.ndim, b.ndim)
        for x, y in zip((1,) * (n - a.ndim) + a.shape, (1,) * (n - b.ndim) + b.shape):
            if x != y and 1 not in (x, y):
                raise ShapeError(f"cannot {name} {a.shape} and {b.shape}.", "each axis must be equal, or 1 in one of them.",
                                 "change the layers before it so both maps have the same channels, height and width.")
        out = Tensor._wrap(N.lib.vn_binary(op, a._h, b._h))
        refs = [scalar if t is other and scalar is not None else t for t in (a, b)]
        _trace.op(name, refs, out)
        return out

    def __add__(self, o): return self._binary(0, o)
    def __radd__(self, o): return self._binary(0, o, True)
    def __sub__(self, o): return self._binary(1, o)
    def __rsub__(self, o): return self._binary(1, o, True)
    def __mul__(self, o): return self._binary(2, o)
    def __rmul__(self, o): return self._binary(2, o, True)
    def __truediv__(self, o): return self._binary(3, o)
    def __rtruediv__(self, o): return self._binary(3, o, True)
    def __neg__(self): return self._binary(2, -1.0)

    def reshape(self, *dims):
        d = list(dims[0]) if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else list(dims)
        if d.count(-1) > 1 or any(not isinstance(x, int) or x == 0 or x < -1 for x in d):
            raise ShapeError(f"cannot reshape to {tuple(d)}.", "dims are positive whole numbers, with at most one -1.", "e.g. x.reshape(x.shape[0], -1)")
        known = 1
        for x in d:
            known *= x if x != -1 else 1
        want = [self.size // known if x == -1 else x for x in d]
        n = 1
        for x in want:
            n *= x
        if n != self.size:
            raise ShapeError(f"cannot reshape {self.shape} to {tuple(d)}.", f"it holds {self.size} values.", "make the dims multiply to the same number.")
        out = Tensor._wrap(N.lib.vn_reshape(self._h, N.dims(want), len(want)))
        # the batch size is not baked into a traced model
        if want[0] == self.shape[0]:
            want[0] = 0
        _trace.op("reshape", [self], out, dims=want)
        return out

    def flatten(self):
        return self.reshape(self.shape[0], -1)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if Ellipsis in key:
            i = key.index(Ellipsis)
            key = key[:i] + (slice(None),) * (self.ndim - len(key) + 1) + key[i + 1:]
        if len(key) > self.ndim:
            raise ShapeError(f"{len(key)} indices for a tensor of shape {self.shape}.")
        x, drop = self, []
        for ax, k in enumerate(key):
            n = x.shape[ax]
            if isinstance(k, int):
                if not -n <= k < n:
                    raise ShapeError(f"index {k} is outside axis {ax} of {self.shape}.")
                k = k % n
                a, b = k, k + 1
                drop.append(ax)
            elif isinstance(k, slice):
                a, b, step = k.indices(n)
                if step != 1 or b <= a:
                    raise ShapeError(f"cannot take {k} of axis {ax} of {self.shape}.", "slices must be non-empty with step 1.")
            else:
                raise ConfigError(f"cannot index a tensor with {type(k).__name__}.", None, "use whole numbers and slices: x[:, :16]")
            if (a, b) != (0, n):
                y = Tensor._wrap(N.lib.vn_slice(x._h, ax, a, b))
                _trace.op("slice", [x], y, axis=ax, start=a, stop=b)
                x = y
        if drop:
            x = x.reshape([d for i, d in enumerate(x.shape) if i not in drop] or [1])
        return x

    def sum(self):
        return Tensor._wrap(N.lib.vn_sum(self._h))

    def mean(self):
        return Tensor._wrap(N.lib.vn_mean(self._h))


def _floats(data):
    """(ctypes float array, shape) from numbers, nested lists, tensors or any array."""
    if isinstance(data, Tensor):
        return data._buffer(), data.shape
    if hasattr(data, "__array_interface__"):
        numpy = numpy_for("making a tensor from an array")
        a = numpy.ascontiguousarray(numpy.asarray(data), dtype="<f4")
        return (N.F * a.size).from_buffer_copy(a.tobytes()), _shape(a.shape or (1,))
    shape, probe = [], data
    while isinstance(probe, (list, tuple)):
        shape.append(len(probe))
        if not probe:
            raise ShapeError("cannot make a tensor from an empty list.")
        probe = probe[0]
    flat = [data] if not shape else data
    for d in shape[1:]:
        if any(not isinstance(r, (list, tuple)) or len(r) != d for r in flat):
            raise ShapeError("cannot make a tensor from lists of different lengths.", None, "make every row the same length.")
        flat = [v for r in flat for v in r]
    try:
        return (N.F * len(flat))(*flat), _shape(shape or (1,))
    except TypeError:
        raise ConfigError(f"cannot make a tensor from {type(probe).__name__} values.", None, "use numbers, lists of numbers or arrays.") from None


def tensor(data, requires_grad=False):
    """A tensor from numbers, nested lists or a NumPy array."""
    return Tensor(data, requires_grad)


def full(shape, value):
    s = _shape(tuple(shape))
    return Tensor._wrap(N.lib.vn_full(value, N.dims(s), len(s), 0))


def zeros(*shape):
    return full(_shape(shape), 0.0)


def ones(*shape):
    return full(_shape(shape), 1.0)


def randn(*shape):
    s = _shape(shape)
    return Tensor._wrap(N.lib.vn_randn(1.0, N.dims(s), len(s), 0))


def manual_seed(seed):
    """Make weight initialisation and `randn` repeatable."""
    N.lib.vn_seed(seed & 0xFFFFFFFFFFFFFFFF)


class Parameter(Tensor):
    """A trainable tensor. Assigned to an attribute of a block, it is trained and saved."""

    __slots__ = ("decay", "round_axis")

    def __init__(self, data, decay=False, round_axis=None):
        super().__init__(data, requires_grad=True)
        self.decay, self.round_axis = decay, round_axis

    def _trainable(self, on):
        """Frozen parameters take no part in the graph, so they cost no backward pass."""
        if self.requires_grad != on:
            raw = self._buffer()
            h = N.lib.vn_from(C.cast(raw, N.H), N.dims(self.shape), self.ndim, int(on))
            N.lib.vn_free(self._h)
            self._h = h


_FILLED = [False]


@contextlib.contextmanager
def _filled_later():
    """Parameters made inside are zeros, not random: their values come from a file (and the random generator is
    left as it was)."""
    prev, _FILLED[0] = _FILLED[0], True
    try:
        yield
    finally:
        _FILLED[0] = prev


def normal_parameter(shape, std, decay=True, round_axis=0):
    p = Parameter.__new__(Parameter)
    if _FILLED[0]:
        p._set(N.lib.vn_full(0.0, N.dims(shape), len(shape), 1))
    else:
        p._set(N.lib.vn_randn(std, N.dims(shape), len(shape), 1))
    p.decay, p.round_axis = decay, round_axis
    return p


def constant_parameter(shape, value):
    p = Parameter.__new__(Parameter)
    p._set(N.lib.vn_full(value, N.dims(shape), len(shape), 1))
    p.decay, p.round_axis = False, None
    return p
