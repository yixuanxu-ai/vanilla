"""Layers, blocks and models."""

from ..errors import ConfigError, suggest
from ..model import Model
from ..tensor import Parameter
from .blocks import Block, Sequential
from .layers import (FPN, GELU, PAN, Activation, AvgPool2D, Backbone, BatchNorm, Conv2D, DeformableConv2D, Dense, DepthwiseConv2D, DetectionHead,
                     Dropout, Flatten, GlobalAvgPool2D, GroupConv2D, LeakyReLU, MaxPool2D, Neck, ReLU, ReLU6, SeparableConv2D, Sigmoid, SiLU, Tanh,
                     TransposedConv2D, Upsample2D, add, concat)

# Keras-style names
Convolution2D, DepthwiseConvolution2D = Conv2D, DepthwiseConv2D
MaxPooling2D, AveragePooling2D, GlobalAveragePooling2D = MaxPool2D, AvgPool2D, GlobalAvgPool2D
BatchNormalization, UpSampling2D, Conv2DTranspose, Concatenate, Add = BatchNorm, Upsample2D, TransposedConv2D, concat, add

__all__ = ["Model", "Block", "Sequential", "Parameter", "Conv2D", "DepthwiseConv2D", "SeparableConv2D", "GroupConv2D", "TransposedConv2D",
           "DeformableConv2D", "BatchNorm", "ReLU", "ReLU6", "LeakyReLU", "SiLU", "Sigmoid", "Tanh", "GELU", "Activation", "MaxPool2D", "AvgPool2D",
           "GlobalAvgPool2D", "Upsample2D", "Flatten", "Dense", "Dropout", "Backbone", "Neck", "FPN", "PAN", "concat", "add", "DetectionHead"]


class _NoSuchLayer(ConfigError, AttributeError):
    pass


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    s = suggest(name, __all__)
    raise _NoSuchLayer(f"nn has no layer {name!r}.", "every layer is listed in docs/layers.md.", f"did you mean nn.{s}?" if s else None)
