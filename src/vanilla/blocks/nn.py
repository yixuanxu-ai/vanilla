"""blocks.nn: vanilla.nn for building blocks. Everything is there except Model: blocks shares layers, not models."""

from ..errors import ConfigError, suggest
from ..nn import *  # noqa: F401,F403
from ..nn import __all__ as _all

del Model  # noqa: F821  (blocks shares blocks, not models)

__all__ = [n for n in _all if n != "Model"]


class _NoModel(ConfigError, AttributeError):
    pass


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    if name == "Model":
        raise _NoModel("blocks.nn has no Model.", "blocks packages share blocks (layers), not models: blocks is not a model marketplace.",
                       "subclass blocks.nn.Block; a model that uses your blocks is written with vanilla.nn.Model.")
    s = suggest(name, __all__)
    raise _NoModel(f"blocks.nn has no layer {name!r}.", "blocks.nn has every layer of vanilla.nn.", f"did you mean blocks.nn.{s}?" if s else None)
