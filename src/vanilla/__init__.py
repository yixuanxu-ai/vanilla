"""vanilla: build, train, fine-tune, measure and run convolutional object detectors."""

from ._version import __version__
from . import _notice

_notice.show()

from . import data, nn
from .bench import benchmark, evaluate
from .errors import ConfigError, DataError, EngineError, FormatError, ShapeError, VanillaError
from .nn import Model
from .tensor import Tensor, enable_grad, manual_seed, no_grad, ones, randn, tensor, zeros
from .train import resume_training as train
from .vnfile import inspect_model, load, quantize

inspectModel = inspect_model

__all__ = ["nn", "data", "Model", "Tensor", "tensor", "zeros", "ones", "randn", "manual_seed", "enable_grad", "no_grad", "load", "inspect_model",
           "inspectModel", "quantize", "train", "benchmark", "evaluate", "VanillaError", "ShapeError", "ConfigError", "DataError", "FormatError",
           "EngineError"]
