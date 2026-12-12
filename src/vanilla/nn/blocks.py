"""Block, Sequential and the machinery shared by every layer."""

import inspect

from .. import _trace
from ..errors import ConfigError, ShapeError, VanillaError, clean_options
from ..tensor import Parameter, Tensor


class _Meta(type):
    """Checks constructor options (with suggestions), accepts camelCase, and lets a model
    finish itself once its own __init__ has run."""

    def __call__(cls, *args, **kwargs):
        label = cls.__name__
        kwargs = clean_options(label, cls.__init__, kwargs)
        try:
            inspect.signature(cls.__init__).bind(None, *args, **kwargs)
        except TypeError as e:
            names = [n for n in inspect.signature(cls.__init__).parameters if n != "self"]
            raise ConfigError(f"{label}: {e}.", f"its options are {', '.join(names)}." if names else "it takes no options.",
                              f"write {label}({', '.join(names)})") from None
        self = super().__call__(*args, **kwargs)
        if "_layers" not in self.__dict__:
            raise ConfigError(f"{label}.__init__ never called super().__init__().", "that call sets the block up before layers are added.",
                              "make super().__init__() the first line of __init__.")
        self._finish()
        return self


class Block(metaclass=_Meta):
    """Base class of custom layers: create layers in __init__, use them in forward()."""

    _leaf = False          # leaves are recorded as one node; their settings are in `config`

    def __init__(self):
        d = self.__dict__
        d["_layers"], d["_params"], d["_buffers"], d["_training"] = {}, {}, {}, False

    def _finish(self):
        pass

    # -- attributes become named children ---------------------------------
    def __setattr__(self, name, value):
        if "_layers" not in self.__dict__:
            raise ConfigError(f"{type(self).__name__}: {name!r} was set before super().__init__().", None,
                              "make super().__init__() the first line of __init__.")
        for d in (self._layers, self._params, self._buffers):
            d.pop(name, None)
        if isinstance(value, (list, tuple)) and value and all(isinstance(v, Block) for v in value):
            value = LayerList(value)
        if isinstance(value, Block):
            self._layers[name] = value
        elif isinstance(value, Parameter):
            value._owner = True
            self._params[name] = value
        object.__setattr__(self, name, value)

    def _buffer(self, name, t):
        t._owner = True
        self._buffers[name] = t
        object.__setattr__(self, name, t)

    def forward(self, x):
        raise ConfigError(f"{type(self).__name__} has no forward().", "forward() says how the input flows through the layers.",
                          "add:  def forward(self, x): ...")

    def __call__(self, *xs):
        if not self._leaf:
            return self.forward(*xs)
        if len(xs) != 1 or not isinstance(xs[0], Tensor):
            got = ", ".join(type(x).__name__ for x in xs) or "nothing"
            raise ShapeError(f"{self.label()} takes one tensor, got {got}.", None,
                             "pass the maps one at a time, or join them with nn.concat." if len(xs) > 1 or isinstance(xs[0] if xs else None, (list, tuple)) else None)
        try:
            return _trace.layer(self, self.forward, xs[0])
        except VanillaError as e:
            e.__dict__.setdefault("layer", self)
            raise

    # -- walking ----------------------------------------------------------
    def named_layers(self, prefix=""):
        """(path, layer) for every layer below this one."""
        for n, c in self._layers.items():
            p = f"{prefix}{n}"
            yield p, c
            yield from c.named_layers(p + ".")

    def named_parameters(self, prefix=""):
        for n, p in self._params.items():
            yield prefix + n, p
        for n, c in self._layers.items():
            yield from c.named_parameters(f"{prefix}{n}.")

    def parameters(self):
        seen = {}
        for _, p in self.named_parameters():
            seen[id(p)] = p
        return list(seen.values())

    def _state(self, prefix=""):
        """Every parameter and buffer by path: what a saved model holds."""
        for n, p in (*self._params.items(), *self._buffers.items()):
            yield prefix + n, p
        for n, c in self._layers.items():
            yield from c._state(f"{prefix}{n}.")

    def _set_training(self, on, frozen=()):
        """`frozen` layers keep using their stored statistics while the rest trains."""
        self.__dict__["_training"] = on and self not in frozen
        for c in self._layers.values():
            c._set_training(on and self not in frozen, frozen)

    @property
    def num_parameters(self):
        return sum(p.size for p in self.parameters())

    # -- description ------------------------------------------------------
    def config(self):
        return {}

    def label(self):
        return getattr(self, "_label", None) or type(self).__name__

    def __repr__(self):
        return self.label()

    def __hash__(self):
        return id(self)

    def __eq__(self, o):
        return self is o


class LayerList(Block):
    """What a list of layers assigned to an attribute becomes: iterable, indexable."""

    def __init__(self, layers=()):
        super().__init__()
        for i, m in enumerate(layers):
            if not isinstance(m, Block):
                raise ConfigError(f"{type(self).__name__}: item {i} is {type(m).__name__}, not a layer.", None,
                                  "pass layers, e.g. nn.ReLU() with the brackets." if isinstance(m, type) else "pass layers.")
            setattr(self, str(i), m)

    def __getitem__(self, i):
        v = list(self._layers.values())
        try:
            return v[i]
        except IndexError:
            raise ConfigError(f"{self.label()} has no layer {i}.", f"it has {len(v)}, numbered from 0.") from None

    def __len__(self):
        return len(self._layers)

    def __iter__(self):
        return iter(self._layers.values())

    def label(self):
        return self.__dict__.get("_label") or f"{type(self).__name__}({len(self)} layer{'s' * (len(self) != 1)})"


class Sequential(LayerList):
    """Runs its layers in order."""

    def __init__(self, *layers):
        super().__init__(layers)

    def forward(self, x):
        for m in self:
            x = m(x)
        return x


class Group(Block):
    """A container in a loaded model: it names layers; the trace says how data flows."""

    def __init__(self, label=None):
        super().__init__()
        if label:
            self.__dict__["_label"] = label

    def forward(self, *_):
        raise VanillaError("a part of a loaded model cannot be called on its own.", "a saved model keeps its whole flow, not each block's.",
                           "call the whole model, or build the block from its class.")
