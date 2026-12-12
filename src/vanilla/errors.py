"""Errors that say what went wrong, why, how to fix it, and which line of your code did it."""

import difflib
import inspect
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _user_frame():
    """The innermost stack frame outside this package: (file, line, qualified function name)."""
    f = sys._getframe(1)
    while f is not None:
        name = f.f_code.co_filename
        if not os.path.abspath(name).startswith(_HERE) and not name.startswith("<frozen"):
            fn = getattr(f.f_code, "co_qualname", f.f_code.co_name)
            return name, f.f_lineno, "" if fn == "<module>" else fn
        f = f.f_back
    return None


class VanillaError(Exception):
    """Base of every error vanilla raises. `why`, `fix` and `at` are also attributes."""

    def __init__(self, message, why=None, fix=None, at=None):
        self.message, self.why, self.fix = message, why, fix
        if at is None:
            u = _user_frame()
            if u:
                at = f"{os.path.basename(u[0])}:{u[1]}" + (f"   ({u[2]})" if u[2] else "")
        self.at = at
        super().__init__(message)

    def __str__(self):
        rows = [("error", self.message), ("why", self.why), ("fix", self.fix), ("at", self.at)]
        return "\n".join(f"{k:<8}{v}" for k, v in rows if v)


class ShapeError(VanillaError):
    """Tensors or layers whose shapes do not fit together."""


class ConfigError(VanillaError):
    """A wrong option, name or value."""


class DataError(VanillaError):
    """A problem with a dataset, image or annotation."""


class FormatError(VanillaError):
    """A model file that cannot be read."""


class EngineError(VanillaError):
    """The compute engine refused or failed an operation."""


_previous_hook = sys.excepthook


def _hook(kind, value, tb):
    if issubclass(kind, VanillaError) and os.environ.get("VANILLA_TRACEBACK") != "1":
        print(value, file=sys.stderr)
    else:
        _previous_hook(kind, value, tb)


sys.excepthook = _hook


def numpy_for(what):
    """The numpy module, or an error that says why it is needed."""
    try:
        import numpy
    except ImportError:
        raise ConfigError(f"{what} needs NumPy.", "vanilla itself does not, so it was not installed with it.", "pip install numpy") from None
    return numpy


def suggest(name, options):
    """The closest option to a misspelt `name`, or None."""
    low = {o.lower().replace("_", ""): o for o in options}
    m = difflib.get_close_matches(name.lower().replace("_", ""), list(low), 1, 0.6)
    return low[m[0]] if m else None


def snake(name):
    """batchSize -> batch_size"""
    return re.sub(r"(?<=[a-z0-9])([A-Z])", lambda m: "_" + m.group(1).lower(), name)


def clean_options(what, fn, kwargs, skip=()):
    """Accept camelCase spellings of `fn`'s options and reject unknown ones by name."""
    ps = inspect.signature(fn).parameters
    if any(p.kind is p.VAR_KEYWORD for p in ps.values()):
        return kwargs
    names = [n for n, p in ps.items() if n != "self" and n not in skip and p.kind is not p.VAR_POSITIONAL]
    out = {}
    for k, v in kwargs.items():
        key = k if k in names else snake(k)
        if key not in names:
            s = suggest(key, names)
            raise ConfigError(f"{what} has no option {k!r}.",
                              f"its options are {', '.join(names)}." if names else "it takes no options.",
                              f"did you mean {s!r}?" if s else "remove it.")
        if key in out:
            raise ConfigError(f"{what} got {key!r} twice.", "camelCase and snake_case name the same option.", "keep one of them.")
        out[key] = v
    return out


def options(what):
    """Decorator: camelCase keyword arguments and helpful errors for a public function."""
    import functools

    def wrap(fn):
        @functools.wraps(fn)
        def call(*a, **k):
            k = clean_options(what, fn, k)
            try:
                inspect.signature(fn).bind(*a, **k)
            except TypeError as e:
                raise ConfigError(f"{what}: {e}.", None, f"its signature is {what}{inspect.signature(fn)}") from None
            return fn(*a, **k)
        return call
    return wrap
