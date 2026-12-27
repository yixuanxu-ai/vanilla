"""scoop.nn: vanilla.nn for building blocks. Everything is there except Model: scoop shares layers, not models."""

from ..errors import ConfigError, suggest
from ..nn import *  # noqa: F401,F403
from ..nn import __all__ as _all

del Model  # noqa: F821  (scoop shares blocks, not models)

__all__ = [n for n in _all if n != "Model"]


class _NoModel(ConfigError, AttributeError):
    pass


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    if name == "Model":
        raise _NoModel("scoop.nn has no Model.", "scoop packages share blocks (layers), not models: scoop is not a model marketplace.",
                       "subclass scoop.nn.Block; a model that uses your blocks is written with vanilla.nn.Model.")
    s = suggest(name, __all__)
    raise _NoModel(f"scoop.nn has no layer {name!r}.", "scoop.nn has every layer of vanilla.nn.", f"did you mean scoop.nn.{s}?" if s else None)
