# Layers

Every layer, with an example that runs. Shapes are `(batch, channels, height, width)`.

```python
import vanilla
import vanilla.nn as nn

x = vanilla.zeros(1, 32, 16, 16)
```

## Convolutions

All take `in_ch, out_ch, kernel_size, stride=1, dilation=1, padding="same", bias=True`. `kernel_size`, `stride` and
`dilation` are a number or a (height, width) pair.

`padding="same"` gives `ceil(size / stride)`. Odd kernels are padded evenly on both sides (as in PyTorch with
`padding=k//2`); even kernels get the extra pixel at the bottom and right. `"valid"` adds nothing.

| Layer | What it does |
|---|---|
| `Conv2D(in_ch, out_ch, kernel_size)` | An ordinary convolution. |
| `DepthwiseConv2D(in_ch, kernel_size)` | One filter per channel; the output has `in_ch` channels. |
| `SeparableConv2D(in_ch, out_ch, kernel_size)` | Depthwise, then a 1x1 convolution. |
| `GroupConv2D(in_ch, out_ch, kernel_size, groups)` | `groups` independent sets of channels; both channel counts must divide by it. |
| `TransposedConv2D(in_ch, out_ch, kernel_size)` | Learned upsampling: `"same"` gives `size * stride`, `"valid"` gives `(size - 1) * stride + dilation * (kernel_size - 1) + 1`. |
| `DeformableConv2D(in_ch, out_ch, kernel_size)` | The filter's taps move to offsets predicted from the input. Runs layer by layer rather than in the fused plan, and has no ONNX form. |

```python
assert nn.Conv2D(32, 64, kernel_size=3, stride=2)(x).shape == (1, 64, 8, 8)
assert nn.Conv2D(32, 64, kernel_size=(1, 7))(x).shape == (1, 64, 16, 16)
assert nn.DepthwiseConv2D(32, kernel_size=5)(x).shape == (1, 32, 16, 16)
assert nn.SeparableConv2D(32, 64, kernel_size=3)(x).shape == (1, 64, 16, 16)
assert nn.GroupConv2D(32, 64, kernel_size=3, groups=4)(x).shape == (1, 64, 16, 16)
assert nn.TransposedConv2D(32, 16, kernel_size=2, stride=2)(x).shape == (1, 16, 32, 32)
assert nn.DeformableConv2D(32, 32, kernel_size=3, stride=2)(x).shape == (1, 32, 8, 8)
assert nn.Conv2D(32, 32, kernel_size=3, dilation=2, padding="valid")(x).shape == (1, 32, 12, 12)
```

## Normalisation and activations

`BatchNorm(ch, momentum=0.1, eps=1e-5)` normalises with the batch while training and with running statistics
otherwise.

`ReLU()`, `ReLU6()`, `LeakyReLU(alpha=0.1)`, `SiLU()`, `Sigmoid()`, `Tanh()`, `GELU()` (the exact form), or
`Activation(name)` with `"relu"`, `"relu6"`, `"leaky_relu"`, `"silu"`, `"swish"`, `"sigmoid"`, `"tanh"`, `"gelu"`.

```python
block = nn.Sequential(nn.Conv2D(32, 32, 3), nn.BatchNorm(32), nn.Activation("silu"))
assert block(x).shape == x.shape
assert len(block) == 3 and isinstance(block[1], nn.BatchNorm)
```

## Pooling and shape

| Layer | |
|---|---|
| `MaxPool2D(kernel_size=2, stride=None, padding="valid")` | the largest value in each window; `stride` defaults to the kernel |
| `AvgPool2D(kernel_size=2, stride=None, padding="valid")` | the mean of each window; padding is not counted |
| `GlobalAvgPool2D()` | `(n, c, h, w)` to `(n, c)` |
| `Upsample2D(scale=2)` | repeats pixels; `scale` may be a pair |
| `Flatten()` | `(n, ...)` to `(n, features)` |
| `Dense(in_features, out_features, bias=True)` | a matrix product on flat input |
| `Dropout(p=0.5)` | zeroes a share `p` while training |

```python
assert nn.MaxPool2D(2)(x).shape == (1, 32, 8, 8)
assert nn.MaxPool2D(3, stride=2, padding="same")(x).shape == (1, 32, 8, 8)
assert nn.AvgPool2D(2)(x).shape == (1, 32, 8, 8)
assert nn.Upsample2D(2)(x).shape == (1, 32, 32, 32)
assert nn.Flatten()(x).shape == (1, 32 * 16 * 16)
assert nn.Dense(32, 10)(nn.GlobalAvgPool2D()(x)).shape == (1, 10)
assert nn.Dropout(0.1)(x).shape == x.shape
```

## Composition

| | |
|---|---|
| `Sequential(*layers)` | runs layers in order; `seq[0]`, `len(seq)` |
| `Backbone(*layers, outputs=[...])` | like `Sequential`, but returns the list of maps after the layers in `outputs` |
| `Neck(*layers)` | layers between backbone and head |
| `FPN(in_ch=[...], out_ch)` | coarse maps added to finer ones; each map must be half the size of the one before |
| `PAN(ch, levels=3)` | fine maps added back to coarser ones |
| `concat(a, b, ..., axis=1)` | joins channels |
| `add(a, b, ...)` or `a + b` | sums maps |

Tensors also support `+ - * /` with broadcasting, slicing (`x[:, :16]`), `.reshape(...)` and `.flatten()`. All of
them work inside `forward()`, and are kept when the model is saved or exported. `nn.Parameter(values)` makes a trainable tensor
of your own.

```python
maps = nn.Backbone(nn.Conv2D(32, 64, 3, stride=2), nn.Conv2D(64, 128, 3, stride=2), outputs=[0, 1])(x)
assert [m.shape for m in maps] == [(1, 64, 8, 8), (1, 128, 4, 4)]
maps = nn.Neck(nn.FPN(in_ch=[64, 128], out_ch=48), nn.PAN(ch=48, levels=2))(maps)
assert [m.shape for m in maps] == [(1, 48, 8, 8), (1, 48, 4, 4)]
assert nn.concat(x, x[:, :8]).shape == (1, 40, 16, 16)
```

`forward()` runs once when the model is created, and what it did then is what is saved and exported. So the flow
must not depend on the values in a tensor or on the batch size.

## The head

`DetectionHead(in_ch, classes=None)` takes one map, or a list of maps (`in_ch` may then be a list too). Per map it has a 3x3
convolution and a 1x1 convolution to `5 + classes` channels:

| Channels | Meaning, for the cell at column `gx`, row `gy` of a map with stride `s` |
|---|---|
| 0, 1 | centre: `(gx + 0.5 + t) * s`, `(gy + 0.5 + t) * s` |
| 2, 3 | width, height: `4 * s * exp(t)`, with `t` limited to ±6 |
| 4 | objectness, before the sigmoid |
| 5... | one per class, before the sigmoid |

A box's score is sigmoid(objectness) × sigmoid(class). Without `classes=` they are counted from the first dataset
the model meets.

```python
outputs = nn.DetectionHead(in_ch=48, classes=3)(maps)
assert [o.shape for o in outputs] == [(1, 8, 8, 8), (1, 8, 4, 4)]
```

## Keras-style names

`MaxPooling2D`, `AveragePooling2D`, `GlobalAveragePooling2D`, `BatchNormalization`, `UpSampling2D`, `Conv2DTranspose`,
`Convolution2D`, `DepthwiseConvolution2D`, `Concatenate` and `Add` are other names for the layers above (with
vanilla's arguments).
