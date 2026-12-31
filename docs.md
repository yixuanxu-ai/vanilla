<p align="center">
  <img src="https://raw.githubusercontent.com/yixuanxu-ai/vanilla/main/assets/vanilla-banner.png" alt="vanilla" width="420">
</p>

# vanilla and blocks: the complete documentation

This is everything about **vanilla** (the framework for object detectors) and **blocks** (its package manager, which shares blocks: layers) in one file,
in the order you need it: plain explanations first, then the guide, then every option.

This file describes **pyvanilla 0.3**. The blocks tool ships with vanilla from 0.3 (where it was first called *scoop*; that name still works, see [What blocks is](#15-what-blocks-is)); 0.3 is a beta for now (see [Install](#2-install)).

**Contents**

- Part 1, start here: [1. What vanilla is](#1-what-vanilla-is) · [2. Install](#2-install) · [3. Object detection, explained](#3-object-detection-explained) · [4. Quickstart](#4-quickstart)
- Part 2, the guide: [5. Models](#5-models) · [6. Layers](#6-layers) · [7. Data](#7-data) · [8. Training](#8-training) · [9. Fine-tuning](#9-fine-tuning) · [10. Quantization](#10-quantization) · [11. Measuring](#11-measuring) · [12. Inference](#12-inference) · [13. Saving, loading, ONNX](#13-saving-loading-onnx) · [14. Errors](#14-errors)
- Part 3, blocks: [15. What blocks is](#15-what-blocks-is) · [16. Using packages](#16-using-packages) · [17. Making a package](#17-making-a-package) · [18. blocks.yml](#18-blocksyml) · [19. Building](#19-building) · [20. Logging in](#20-logging-in-and-api-keys) · [21. Uploading](#21-uploading) · [22. What a block may use](#22-what-a-block-may-use) · [23. The registry and safety](#23-how-the-registry-works-and-how-safe-it-is) · [24. Commands, API and output](#24-blocks-commands-python-api-and-output)
- Part 4, reference: [25. API reference](#25-api-reference) · [26. Environment variables](#26-environment-variables) · [27. Tutorial: a pedestrian detector](#27-tutorial-a-pedestrian-detector) · [28. What is not here yet](#28-what-is-not-here-yet) · [29. Glossary](#29-glossary) · [30. Links and license](#30-links-and-license)

---

# Part 1: start here

## 1. What vanilla is

vanilla is a machine learning framework for **object detection**: finding things in pictures and drawing boxes around them. With it you
build a detector, train it on your pictures, measure how good it is, make it smaller, and use it.

- **No dependencies.** One wheel of about 1 MB. Reading and writing JPEG and PNG is built in; NumPy is optional.
- **Its own engine.** The maths runs in [vanilla-core](https://github.com/yixuanxu-ai/vanilla-core), written in Rust.
- **Models you can read.** A model is a Python class, as in PyTorch: the layers in `__init__`, the flow in `forward()`.
- **Training without tuning.** The learning rate, augmentation, averaged weights, early stopping and checkpoints are chosen for
  you, and every one can be changed by name.
- **Training that survives.** Stop it with Ctrl+C, `kill` or a crash, run the script again, and it continues at the same step with the
  same result, bit for bit.
- **No silent quality loss.** Everything is computed in float32, and the tests check gradients against float64 PyTorch.
- **Errors that tell you the fix:** what went wrong, why, what to change, and the line of *your* code.
- **One file to ship:** a `.vn` file, which vanilla-core can also run on its own, or ONNX for any other runtime.
- **Shared blocks.** `blocks pull` gets layers other people wrote; `blocks upload` shares yours.

This version trains on the **CPU**. GPUs, video and webcams are planned: see [What is not here yet](#28-what-is-not-here-yet).

## 2. Install

```bash
pip install pyvanilla
```

The package is called **pyvanilla**, and you import it as `vanilla`:

```python
import vanilla
import vanilla.nn as nn
import vanilla.blocks as blocks      # from 0.3
```

PyPI also has an unrelated package called `vanilla`, which uses the same import name. Don't install both.

**Platforms.** There are wheels for Linux (x86_64, aarch64), macOS (Apple silicon, Intel) and Windows (x86_64), for Python 3.9 and
later. Anywhere else, pip builds it from source, which needs [Rust](https://rustup.rs).

**Beta releases** (such as 0.3.0b1, the first with blocks) come from vanilla's own package index:

```bash
pip install --pre pyvanilla --index-url https://yixuanxu-ai.github.io/vanilla/
```

`pip install pyvanilla==0.3.0b1 --index-url https://yixuanxu-ai.github.io/vanilla/` installs one exact version. The index also has
every stable release. The [Releases page](https://yixuanxu-ai.github.io/vanilla/releases.html) lists them all.

**The `blocks` command** is installed with the package; `python -m vanilla.blocks` runs it too. Until the rename it was called
`scoop`: the `scoop` command, `import vanilla.scoop`, `scoop.yml`, `.sop` files and `SCOOP_*` variables all still work.

## 3. Object detection, explained

New to machine learning? This section explains the ideas in plain words. No maths needed.

### What a detector does

You give it a picture. It gives back a list of the things it found, each with:

- a **box**: a rectangle around the thing, as four numbers `x1, y1, x2, y2` (the top-left and bottom-right corners, in pixels),
- a **class**: what the thing is, such as `person` or `dog`,
- a **score**: how sure it is, from 0 to 1.

```text
photo.jpg  ->  person 0.91 at (120, 40, 260, 400)
               person 0.84 at (300, 60, 380, 410)
```

### Where its knowledge comes from

A new detector knows nothing: its answers are random. It learns from **examples**: pictures in which someone has already drawn the
boxes and written the classes. A folder of examples is a **dataset**.

**Training** means showing the detector those examples again and again. Each time, it compares its answer with the right one and
adjusts itself to be a little less wrong. One pass over all the examples is an **epoch**; training takes tens to hundreds of them. The
number that says "how wrong" is the **loss**, and you watch it go down.

### Why a dataset is split in three

A detector tested only on the pictures it learned from can look perfect just by memorising them. So vanilla splits every dataset:

| Part | Share | Used for |
|---|---|---|
| **train** | 70% | learning |
| **val** (validation) | 20% | checking progress after every epoch, and keeping the best version |
| **test** | 10% | one final, honest score on pictures it never saw |

### How good is it? mAP

A found box counts as **right** when its class is right and it covers the real object well. "Well" means the two boxes overlap by at
least half of the area they cover together, an **IoU** (intersection over union) of 0.5.

- **Precision**: of the boxes it found, the share that were right.
- **Recall**: of the real objects, the share it found.
- **mAP50** combines both into one number: 0 is useless, 1 is perfect. The quickstart's detector gets about 0.8.
- **mAP50-95** is stricter: it averages over IoU 0.5 to 0.95, so the boxes must also be tight.

### What a model is made of

A detector is a **model**: a chain of **layers**, each turning the picture into something more useful.

- A picture is three grids of numbers (red, green, blue): three **channels**. Layers make more channels, each a different pattern.
- A **convolution** (`nn.Conv2D`) slides small filters over the picture to find patterns: edges first, then shapes, then objects.
- A **stride** of 2 halves the width and height, so later layers see more of the picture at once.
- The **detection head** (`nn.DetectionHead`) turns the patterns into boxes, classes and scores.

A **block** is a group of layers used as one, such as "convolution, normalisation, activation". You write blocks yourself, or pull
other people's with [blocks](#15-what-blocks-is). The [Glossary](#29-glossary) has every word.

## 4. Quickstart

A whole detector in one file: data, model, training, measurement and use. On a laptop CPU it runs in about a minute. This is
[`examples/quickstart.py`](https://github.com/yixuanxu-ai/vanilla/blob/main/examples/quickstart.py), which vanilla's tests run:

```python
import vanilla
import vanilla.nn as nn

# 1. Data: 300 generated pictures of circles, squares and triangles, split 70 / 20 / 10.
data = vanilla.data.load("vn:shapes")


# 2. A model: layers in __init__, the flow in forward().
def conv(in_ch, out_ch, stride=1):
    return nn.Sequential(nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride), nn.BatchNorm(out_ch), nn.SiLU())


class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="shapes", input=[3, 128, 128])
        self.backbone = nn.Sequential(conv(3, 16, stride=2), conv(16, 32, stride=2), conv(32, 64, stride=2), conv(64, 64))
        self.head = nn.DetectionHead(in_ch=64)      # 3 classes, counted from the data

    def forward(self, x):
        return self.head(self.backbone(x))


model = Detector()

# 3. Train: the learning rate, augmentation and early stopping are chosen for you.
model.train(data.train, validation=data.val, epochs=30)

# 4. Measure on pictures it never saw.
print("test mAP50:", round(vanilla.evaluate(model, data.test).map50, 3))

# 5. Save, load and use.
model.save("shapes.vn", training=False)
run = vanilla.load("shapes.vn").infer(data, output="results", limit=4)
print(run[0].labels, run[0].scores)
```

What it printed on a 2-thread laptop CPU:

```text
data    preparing vn:shapes in ~/.cache/vanilla/datasets/shapes
lr      auto 0.0016 (range test 1e-05 -> 1 over 100 steps: learning starts at 0.00052, lowest loss at 0.031)
train   210 images, val 60 | cpu (x86_64, avx, 2 threads) | batch 16 | adamw lr 0.0016 | 98,440 trainable params
Epoch 1/30: 100%|████████████████████| 14/14 [00:01<00:00, 9.54it/s, train_loss=7.076, val_loss=7.164, mAP50=0.0254, mAP50-95=0.007309]
...
Epoch 30/30: 100%|████████████████████| 14/14 [00:01<00:00, 9.90it/s, train_loss=3.314, val_loss=2.901, mAP50=0.8194, mAP50-95=0.619]
best    epoch 29: val_loss=2.908, mAP50=0.8195, mAP50-95=0.6219 (the model has these weights)
test mAP50: 0.803
['triangle'] [0.9103356003761292]
```

Step by step:

1. **Data.** `vanilla.data.load("vn:shapes")` makes 300 pictures the first time and keeps them. `data.train`, `data.val` and
   `data.test` are the three parts. For your own pictures, see [Data](#7-data).
2. **The model.** `input=[3, 128, 128]` is the picture size it works on. `forward()` runs once when the model is created, so a mistake
   is reported straight away, at your line. See [Models](#5-models).
3. **Training.** A short test picks the learning rate, and the model keeps the weights of its best epoch. See [Training](#8-training).
4. **Measuring.** `vanilla.evaluate` gives the mAP on the test pictures. See [Measuring](#11-measuring).
5. **Using it.** One `.vn` file holds the model. `infer` with `output="results"` writes the pictures with their boxes drawn on, plus
   `predictions.json`. See [Inference](#12-inference).

---

# Part 2: the guide

## 5. Models

A model is a Python class that subclasses `nn.Model`:

- `__init__` creates the layers, like the parts of a kit,
- `forward()` says in which order the picture goes through them.

### Your first model

```python
import vanilla
import vanilla.nn as nn


class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="my-detector", input=[3, 128, 128])     # pictures are resized to 128 x 128
        self.layer1 = nn.Conv2D(3, 16, kernel_size=3, stride=2)       # 3 colours in, 16 patterns out
        self.layer2 = nn.Conv2D(16, 32, kernel_size=3, stride=2)      # 16 in, 32 out
        self.head = nn.DetectionHead(in_ch=32)                        # patterns -> boxes

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return self.head(x)


model = Detector()
model.summary()
```

Three things to notice:

1. **`input=[3, 128, 128]`** means 3 colour channels, 128 high and 128 wide. Any picture you give the model later is resized to fit,
   keeping its shape and padding the rest (letterboxing).
2. **Channels must match.** Each layer takes `in_ch` channels and makes `out_ch`, and the next layer's `in_ch` must be the previous
   `out_ch` (3 → 16, then 16 → 32). If they don't match, the error names the line to fix.
3. **The head counts the classes for you.** It finds out how many kinds of objects there are from the first dataset it trains on.
   `nn.DetectionHead(in_ch=32, classes=3)` fixes the number instead.

`model.summary()` prints a data sheet and one row per layer:

```text
| PART   my-detector                          REV    1.0.0         |
| TASK   detect (classes: from the data)      EPOCHS -             |
| INPUT  3 x 128 x 128                        PARAMS ...           |

path    Layer                          Output shape     Params
layer1  Conv2D...
```

`nn.Model(name=None, version="1.0.0", task="detect", input=None, epochs=None)`: `name` and `version` are written into saved files, and
`epochs` is the default for `train`.

### Seeing the shapes

Every tensor (grid of numbers) has a `.shape`: `(pictures, channels, height, width)`. Call a layer on a tensor to see what it does:

```python
x = vanilla.zeros(1, 3, 64, 64)                     # one picture, 3 channels, 64 x 64
print(x.shape)                                      # (1, 3, 64, 64)

x = nn.Conv2D(3, 32, kernel_size=3)(x)
print(x.shape)                                      # (1, 32, 64, 64): more channels, same size

x = nn.Conv2D(32, 64, kernel_size=3, stride=2)(x)
print(x.shape)                                      # (1, 64, 32, 32): stride 2 halves the size
```

`print(x.shape)` works inside `forward()` too.

### A better building block

On its own a convolution learns slowly. The usual recipe is convolution, then **BatchNorm** (keeps the numbers in a good range), then
an **activation** such as **SiLU** (lets the model learn curved rules, not just straight ones). `nn.Sequential` chains them:

```python
def conv(in_ch, out_ch, stride=1):
    return nn.Sequential(
        nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride),
        nn.BatchNorm(out_ch),
        nn.SiLU(),
    )


class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="shapes", input=[3, 64, 64])
        self.stage1 = conv(3, 16, stride=2)         # (16, 32, 32)
        self.stage2 = conv(16, 32, stride=2)        # (32, 16, 16)
        self.stage3 = conv(32, 64, stride=2)        # (64, 8, 8)
        self.head = nn.DetectionHead(in_ch=64)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)
```

This is a good model to start with. [blocks](#16-using-packages) has ready-made versions of such blocks (`blocks.ConvBlock`,
`blocks.CSPBlock`, ...).

### Small and large objects: several levels

Small objects are easiest to find in the early, detailed maps; big ones in the late, coarse maps. A detector can look at several
at once:

- `nn.Backbone` hands on the maps you list in `outputs=`,
- `nn.FPN` and `nn.PAN` mix them,
- `nn.DetectionHead` predicts on each.

```python
class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="face-detector", input=[3, 320, 320], epochs=150)

        self.backbone = nn.Backbone(
            conv(3, 16, stride=2),                        # 0: 160x160
            conv(16, 32, stride=2),                       # 1: 80x80
            conv(32, 64, stride=2), conv(64, 64),         # 2, 3: 40x40, small objects
            conv(64, 128, stride=2), conv(128, 128),      # 4, 5: 20x20
            conv(128, 192, stride=2), conv(192, 192),     # 6, 7: 10x10, big objects
            outputs=[3, 5, 7],
        )
        self.neck = nn.Neck(nn.FPN(in_ch=[64, 128, 192], out_ch=64), nn.PAN(ch=64))
        self.head = nn.DetectionHead(in_ch=64)

    def forward(self, x):
        x = self.backbone(x)       # a list of three maps
        x = self.neck(x)
        return self.head(x)
```

Layers are named after their attributes and positions (`backbone.3`, `neck.0`, `head`). `model.summary()` prints those names, and
[fine-tuning](#9-fine-tuning) uses them to freeze parts.

### Skips: using an earlier result again

`forward()` is ordinary Python, so you can keep a result in a variable and use it later. `nn.concat(a, b)` stacks two maps'
channels; `a + b` (or `nn.add(a, b)`) adds maps of the same shape.

```python
class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="skip-demo", input=(3, 256, 256))
        self.down1 = conv(3, 32, stride=2)
        self.down2 = conv(32, 64, stride=2)
        self.reduce = nn.Conv2D(64, 32, kernel_size=1)
        self.up = nn.Upsample2D(2)
        self.fuse = conv(64, 64)
        self.head = nn.DetectionHead(in_ch=64, classes=3)

    def forward(self, x):
        p3 = self.down1(x)                      # (1, 32, 128, 128)
        p4 = self.down2(p3)                     # (1, 64, 64, 64)
        up = self.up(self.reduce(p4))           # (1, 32, 128, 128): back to p3's size
        x = nn.concat(p3, up)                   # (1, 64, 128, 128)
        x = x + self.fuse(x)                    # a residual
        return self.head(x)
```

### Your own blocks

Write a block once as an `nn.Block` and use it like a built-in layer. It has the same two parts as a model, but no model settings
(no `input`, `name`, ...):

```python
class Refine(nn.Block):
    """Two 3x3 convolutions with the input added back."""

    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2D(ch, ch, kernel_size=3)
        self.bn = nn.BatchNorm(ch)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2D(ch, ch, kernel_size=3)

    def forward(self, x):
        y = self.act(self.bn(self.conv1(x)))
        return self.act(x + self.conv2(y))
```

To share a block with other people, put it in a [blocks package](#17-making-a-package).

### The rules of `forward()`

- **`forward()` runs once, when the model is created,** on an empty picture of the `input` size. That run is checked, and what it did
  is what is saved, exported and optimised. So a shape mistake shows up when the model is made, not hours into training.
- Because of that, **the flow must not depend on the values in a tensor or on the batch size**. `if x.shape[1] == 64:` is fine; it
  is the same every time. `if x.mean() > 0:` is not.
- `super().__init__()` must be the first line of `__init__`; vanilla says so if it isn't.
- Lists of layers (`self.blocks = [conv(8, 8), conv(8, 8)]`) are registered like attributes.
- **A saved model loads without your classes:** the file holds the layers and the order they run in.

### Tensors

`vanilla.zeros(*shape)`, `vanilla.ones(*shape)`, `vanilla.randn(*shape)` and `vanilla.tensor(data, requires_grad=False)` make
float32 tensors. `vanilla.manual_seed(n)` makes weight initialisation and `randn` repeatable.

- **Attributes and conversions:** `x.shape`, `x.ndim`, `x.size`, `x.tolist()`, `x.item()`, `x.numpy()` (also `numpy.asarray(x)`).
- **Operations:** `+ - * /` with broadcasting, slicing (`x[:, :16]`), `.reshape(...)` and `.flatten()`. All of them work in
  `forward()` and are kept when the model is saved or exported.
- **Your own trainable values:** `nn.Parameter(values)`.
- **Your own training loop:** inside `with vanilla.enable_grad():` operations are recorded; then call `loss.backward()`, read `p.grad`
  and reset with `p.zero_grad()`. `vanilla.no_grad()` turns recording off.

## 6. Layers

Every layer, with examples that run. Shapes are `(batch, channels, height, width)`.

```python
import vanilla
import vanilla.nn as nn

x = vanilla.zeros(1, 32, 16, 16)
```

### Convolutions

All of them take `in_ch, out_ch, kernel_size, stride=1, dilation=1, padding="same", bias=True`. `kernel_size`, `stride` and
`dilation` are a number or a (height, width) pair.

`padding="same"` gives an output of `ceil(size / stride)`. Odd kernels are padded evenly on both sides (as PyTorch does with
`padding=k//2`); even kernels get the extra pixel at the bottom and right. `"valid"` adds no padding.

| Layer | What it does |
|---|---|
| `Conv2D(in_ch, out_ch, kernel_size)` | An ordinary convolution. |
| `DepthwiseConv2D(in_ch, kernel_size)` | One filter per channel; the output has `in_ch` channels. |
| `SeparableConv2D(in_ch, out_ch, kernel_size)` | Depthwise, then a 1x1 convolution. |
| `GroupConv2D(in_ch, out_ch, kernel_size, groups)` | `groups` independent sets of channels; both channel counts must divide by it. |
| `TransposedConv2D(in_ch, out_ch, kernel_size)` | Learned upsampling: `"same"` gives `size * stride`, `"valid"` gives `(size - 1) * stride + dilation * (kernel_size - 1) + 1`. |
| `DeformableConv2D(in_ch, out_ch, kernel_size)` | The filter's taps move to offsets predicted from the input. Runs layer by layer rather than in the fused plan, has no ONNX form, and leaves the engine's program out of saved files. |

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

| Option | Meaning |
|---|---|
| `kernel_size` | the filter's size: `3` means 3 x 3, `(1, 5)` is 1 high and 5 wide |
| `stride` | how far the filter moves at each step; `2` halves the size |
| `dilation` | gaps between the filter's taps, to see wider at the same cost |
| `padding` | `"same"` or `"valid"`, as above |
| `bias` | add a learned constant; not needed right before a BatchNorm |

### Normalisation and activations

`BatchNorm(ch, momentum=0.1, eps=1e-5)` normalises with the batch while training, and with its running statistics otherwise.

The activations are `ReLU()`, `ReLU6()`, `LeakyReLU(alpha=0.1)`, `SiLU()`, `Sigmoid()`, `Tanh()` and `GELU()` (the exact form).
`Activation(name)` picks one by name: `"relu"`, `"relu6"`, `"leaky_relu"`, `"silu"`, `"swish"`, `"sigmoid"`, `"tanh"` or `"gelu"`.

```python
block = nn.Sequential(nn.Conv2D(32, 32, 3), nn.BatchNorm(32), nn.Activation("silu"))
assert block(x).shape == x.shape
assert len(block) == 3 and isinstance(block[1], nn.BatchNorm)
```

### Pooling and shape

| Layer | |
|---|---|
| `MaxPool2D(kernel_size=2, stride=None, padding="valid")` | the largest value in each window; `stride` defaults to the kernel |
| `AvgPool2D(kernel_size=2, stride=None, padding="valid")` | the mean of each window; padding is not counted |
| `GlobalAvgPool2D()` | `(n, c, h, w)` to `(n, c)` |
| `Upsample2D(scale=2)` | repeats pixels; `scale` may be a pair |
| `Flatten()` | `(n, ...)` to `(n, features)` |
| `Dense(in_features, out_features, bias=True)` | a matrix product on flat input |
| `Dropout(p=0.5)` | zeroes a share `p` of the values while training |

```python
assert nn.MaxPool2D(2)(x).shape == (1, 32, 8, 8)
assert nn.MaxPool2D(3, stride=2, padding="same")(x).shape == (1, 32, 8, 8)
assert nn.AvgPool2D(2)(x).shape == (1, 32, 8, 8)
assert nn.Upsample2D(2)(x).shape == (1, 32, 32, 32)
assert nn.Flatten()(x).shape == (1, 32 * 16 * 16)
assert nn.Dense(32, 10)(nn.GlobalAvgPool2D()(x)).shape == (1, 10)
assert nn.Dropout(0.1)(x).shape == x.shape
```

### Composition

| | |
|---|---|
| `Sequential(*layers)` | runs layers in order; `seq[0]`, `len(seq)` |
| `Backbone(*layers, outputs=[...])` | like `Sequential`, but returns the list of maps after the layers in `outputs` |
| `Neck(*layers)` | the layers between backbone and head |
| `FPN(in_ch=[...], out_ch)` | coarse maps added to finer ones; each map must be half the size of the one before |
| `PAN(ch, levels=3)` | fine maps added back to coarser ones |
| `concat(a, b, ..., axis=1)` | joins channels |
| `add(a, b, ...)` or `a + b` | sums maps |

```python
maps = nn.Backbone(nn.Conv2D(32, 64, 3, stride=2), nn.Conv2D(64, 128, 3, stride=2), outputs=[0, 1])(x)
assert [m.shape for m in maps] == [(1, 64, 8, 8), (1, 128, 4, 4)]
maps = nn.Neck(nn.FPN(in_ch=[64, 128], out_ch=48), nn.PAN(ch=48, levels=2))(maps)
assert [m.shape for m in maps] == [(1, 48, 8, 8), (1, 48, 4, 4)]
assert nn.concat(x, x[:, :8]).shape == (1, 40, 16, 16)
```

### The head

`DetectionHead(in_ch, classes=None)` takes one map, or a list of maps (`in_ch` may then be a list too). For each map it has a 3x3
convolution and a 1x1 convolution to `5 + classes` channels:

| Channels | Meaning, for the cell at column `gx`, row `gy` of a map with stride `s` |
|---|---|
| 0, 1 | centre: `(gx + 0.5 + t) * s`, `(gy + 0.5 + t) * s` |
| 2, 3 | width, height: `4 * s * exp(t)`, with `t` limited to ±6 |
| 4 | objectness, before the sigmoid |
| 5... | one per class, before the sigmoid |

A box's score is sigmoid(objectness) × sigmoid(class). Without `classes=`, they are counted from the first dataset the model meets.

```python
outputs = nn.DetectionHead(in_ch=48, classes=3)(maps)
assert [o.shape for o in outputs] == [(1, 8, 8, 8), (1, 8, 4, 4)]
```

### Keras-style names

`MaxPooling2D`, `AveragePooling2D`, `GlobalAveragePooling2D`, `BatchNormalization`, `UpSampling2D`, `Conv2DTranspose`,
`Convolution2D`, `DepthwiseConvolution2D`, `Concatenate` and `Add` are other names for the layers above, with vanilla's arguments.
A misspelt layer name (`nn.Conv2d`) gets a suggestion (*did you mean nn.Conv2D?*).

## 7. Data

A detector learns from **examples**: pictures in which every object is marked with a box and a name. vanilla calls a folder of these a
**dataset**.

### Built-in datasets

You don't need your own pictures to start. These download (or generate) themselves the first time they're used:

```python
data = vanilla.data.load("vn:shapes")      # 300 pictures of circles, squares and triangles
print(data)
print(data.classes)                        # ['circle', 'square', 'triangle']
```

| Name | What it is |
|---|---|
| `vn:shapes` | 300 generated pictures of three shapes. Nothing to download: start here |
| `vn:pennfudan` | 170 street photos with pedestrians (51 MB) |
| `vn:coco128` | 128 everyday photos with 80 kinds of objects (7 MB). Good for checking that a pipeline runs, too small to learn well from |

Downloads are checked against a SHA-256 and continue where they stopped if interrupted. They are kept in `~/.cache/vanilla/datasets`;
set `VANILLA_DATASETS` to keep them elsewhere. `vanilla.data.datasets()` lists the built-in sets and which are already here;
`vanilla.data.fetch("vn:pennfudan")` downloads one ahead of time.

### Your own pictures

Make a folder with two folders inside it. Every picture in `images/` needs a file with **the same name** in `annotations/`:

```text
my-data/
├── images/
│   ├── cat1.jpg
│   └── cat2.jpg
└── annotations/
    ├── cat1.yml
    └── cat2.yml
```

Each annotation file lists the objects in its picture, each with what it is (`class`) and where it is (`box`):

```yaml
objects:
  - class: cat
    box: [120, 40, 260, 400]
  - class: dog
    box: [300, 60, 380, 410]
```

The four numbers of a box are its **left, top, right and bottom** edges, in pixels from the top-left corner of the picture. A picture
with nothing in it has `objects: []`.

```python
data = vanilla.data.load("my-data/")
```

- **Classes are found for you** from the annotations (here `cat` and `dog`), so there is no list to keep up to date.
- **Formats:** `.png`, `.jpg` and `.jpeg` pictures, of any size.
- **Mismatches:** a picture without an annotation, or the other way round, is an error that names the file.
- **The annotation format:** comments, quoted names (`class: "traffic light"`), the short form `- {class: cat, box: [1, 2, 30, 40]}`
  and extra keys (which are ignored) are all fine. Anything else is an error that gives the file and line.

### The three parts

```python
data.train      # 70%: the pictures it learns from
data.val        # 20%: checked after every epoch, to keep the best version
data.test       # 10%: kept back for a final, honest score
data.all        # everything
data.classes    # the class names
```

The split is a fixed shuffle, the same every time, so runs can be compared. `vanilla.data.load(path, split=(0.8, 0.1, 0.1), seed=0)`
changes the shares and the shuffle.

### One example

```python
sample = data.train[0]
sample["image"]       # the picture: an Image with .shape and .save(path); numpy.asarray(sample["image"]) gives HxWx3 uint8
sample["labels"]      # ['circle', 'square']
sample["boxes"]       # [(class, x1, y1, x2, y2), ...] with coordinates from 0 to 1
sample["source"]      # where it came from
```

## 8. Training

Training is how a detector learns: it looks at the training pictures, compares its answers with the right ones, and adjusts itself a
little each time.

### One line

```python
model.train(data.train, validation=data.val, epochs=30)
```

That's all you need. vanilla chooses the settings that usually matter: how big each adjustment is, how to vary the pictures, and when
to stop. It prints its progress:

```text
lr      auto 0.0016 (range test 1e-05 -> 1 over 100 steps: learning starts at 0.00052, lowest loss at 0.031)
train   210 images, val 60 | cpu (x86_64, avx, 2 threads) | batch 16 | adamw lr 0.0016 | 98,440 trainable params
Epoch 1/30: 100%|████████████████████| 14/14 [00:01<00:00, 9.54it/s, train_loss=7.076, val_loss=7.164, mAP50=0.0254, mAP50-95=0.007309]
...
Epoch 30/30: 100%|████████████████████| 14/14 [00:01<00:00, 9.90it/s, train_loss=3.314, val_loss=2.901, mAP50=0.8194, mAP50-95=0.619]
best    epoch 29: val_loss=2.908, mAP50=0.8195, mAP50-95=0.6219 (the model has these weights)
```

### Reading the output

- **`train_loss`** is how wrong it is on the training pictures. It should go down.
- **`val_loss`** is the same on the validation pictures, which it doesn't learn from. If it stops going down while `train_loss` keeps
  falling, the model is starting to memorise instead of learning.
- **`mAP50`** is the score on the validation pictures, from 0 (useless) to 1 (perfect).
- **`best`**: at the end, the model keeps the weights of its best epoch, not just the last one.

`graph=True` draws the loss curves in the terminal.

### How many epochs?

Start with 30 to 100. More epochs help until the validation score stops improving. You don't have to guess exactly: with validation
pictures, training stops by itself when the score hasn't improved for 30 epochs, and keeps the best version anyway.

### Checkpoints, and continuing after an interruption

```python
model.train(data.train, validation=data.val, epochs=120, checkpoints="runs/main")
```

- **`last.vn`** is written every epoch, and every ten minutes within an epoch.
- **`best.vn`** is written whenever validation improves.
- **`epoch_N.vn`** files are kept every tenth of the run.

Each is a complete model with its training state, and saving never leaves a half-written file. If training is interrupted (Ctrl+C,
`kill`, a crash, a closed laptop), **run the same script again**: it continues where it stopped. The result is bit-identical to a run
that never stopped, on the same machine; that's tested with and without augmentation. Or continue in one line:

```python
vanilla.train("runs/main/last.vn", data)
```

`vanilla.train(checkpoint, data, device="auto", epochs=None, checkpoints=None)` continues a checkpoint with its saved settings and
returns the model.

### What vanilla does for you

- **The learning rate** (how big each adjustment is) comes from a short *range test* before the first epoch. It tries rates from tiny to
  huge, then picks one where learning is fast but stable. Then the rate warms up, follows a cosine down, and is halved whenever the
  validation loss stalls.
- **Augmentation:** every picture is randomly flipped, scaled, moved and recoloured a little each time, so the model sees more variety
  than the dataset has.
- **Averaged weights (EMA):** the weights that are checked and saved are a running average, which is steadier than the latest step.
- **Early stopping:** 30 epochs without a better mAP or validation loss end the run.
- **Gradient clipping** at a norm of 10.

### Changing the settings

Every setting has a name; change any of them:

```python
model.train(data.train, validation=data.val, epochs=50,
            batchSize=32, learningRate=2e-3, optimizer="sgd",
            augment={"flip": 0},             # e.g. digits must not be mirrored
            patience=50,                     # early stopping; None turns it off
            graph=True)                      # draw the loss curves in the terminal
```

Options are written in snake_case, and camelCase (`batchSize`, `learningRate`) works everywhere too. A misspelt option is an error that
suggests the right one.

| Option | Default | |
|---|---|---|
| `epochs` | the model's | |
| `device` | `"auto"` | `"auto"` or `"cpu"` |
| `checkpoints` | `None` | a folder for `last.vn`, `best.vn` and `epoch_N.vn` |
| `batch_size` | 16 | pictures per step |
| `learning_rate` | `"auto"` | the range test and halving when validation stalls; or a number |
| `optimizer` | `"adamw"` | or `"sgd"` (Nesterov momentum) |
| `weight_decay` | 5e-4 | on convolution and dense weights only |
| `momentum` | 0.9 | AdamW's beta 1 |
| `warmup` | 1 | epochs |
| `schedule` | `"cosine"` | `"linear"`, `"constant"`; the first two end at 2% |
| `augment` | `True` | `False`, or a dict over the defaults `flip` 0.5, `scale` 0.25, `translate` 0.1, `brightness` 0.2, `contrast` 0.2, `saturation` 0.3 |
| `ema` | `True` | validate and save averaged weights |
| `patience` | 30 | epochs without a better mAP or validation loss before stopping; `None`: never |
| `save_every` | `"auto"` | a tenth of the run; `None`: no `epoch_N.vn` |
| `autosave` | 10 | minutes between saves inside an epoch; 0: never |
| `on_epoch_end` | `None` | `fn(record)`; returning `False` stops |
| `graph` | `False` | draw the loss curves |
| `qat` | `None` | train for rounded weights: `"int8"`/`"q8"`, `"int4"`/`"q4"`, `"fp16"`/`"half"`, `"bf16"` (see [Quantization](#10-quantization)) |
| `mode` | `"auto"` | `"fast"`: all pictures in memory; `"chunk"`: a part at a time |
| `chunk_size` | `"auto"` | pictures per chunk, or a size like `"2GB"` |
| `seed` | 0 | shuffling, augmentation and dropout |
| `resume` | `True` | continue from the model's own state, or from an interrupted `last.vn` of the same model in `checkpoints` |

### What `train` returns

The history: one dict per epoch, with `epoch`, `loss`, `box_loss`, `object_loss`, `class_loss`, `lr`, `seconds` and `imagesPerSecond`.
With validation it also has `val_loss`, `val_mAP50`, `val_mAP50_95`, `val_precision` and `val_recall`. `model.history` keeps it.

The model ends with the weights of its best epoch: the highest mAP50-95, then the lowest validation loss. Without validation it ends with
the last weights.

### In depth

**The automatic rate** is 3 × the rate at which the loss starts to fall. It is at most a tenth of the rate with the lowest loss, and at
most 0.01 (AdamW) or 0.1 (SGD). When the loss never clearly falls, as with a model that is already trained, it is a tenth of the rate
at which the loss starts to climb. The weights are put back after the test.

**The loss** has three parts, each divided by the number of responsible cells:

- boxes: 5 × (1 − CIoU),
- objectness: binary cross-entropy, with the box's IoU as the target,
- classes: binary cross-entropy.

An object belongs to the level whose stride fits its size, and to any other level within a factor of 2. Within a level, it belongs to
the cells within 1.5 strides of its centre and inside its box. A contested cell takes the smaller object.

**Memory:** pictures are decoded once and kept in memory when they fit in half of it; otherwise a shuffled part is loaded at a time
(`mode="chunk"`). The batches are the same either way.

## 9. Fine-tuning

Training from scratch needs many pictures. **Fine-tuning** starts from a model that is already trained and teaches it something new,
such as your own kind of street photos or a new class. It needs fewer pictures and less time.

```python
base = vanilla.load("runs/main/best.vn")
mine = vanilla.data.load("data/my-street/")

base.fineTune(mine.train, validation=mine.val, epochs=30)
```

It works like training, with gentler settings: the automatic learning rate is kept at 0.001 or lower, so what the model already knows
is refined, not overwritten.

**Freezing.** The early layers of a detector find general things (edges, textures) that are useful in any picture. **Freeze** them so
that only the later layers learn; that's faster and helps when you have few pictures:

```python
base.fineTune(mine.train, validation=mine.val, epochs=30, freeze=["backbone"])
```

The names are the ones `model.summary()` prints (`backbone`, `backbone.0`, `neck`, `head`...). Frozen layers stay exactly the same,
bit for bit.

**New classes.** If your data has different classes, the model adapts: classes it already knows keep what they learnt, and only the
outputs for new ones start from zero.

`model.fine_tune(...)` (or `fineTune`) takes every option of `train` plus `freeze=[paths]`, defaults to 30 epochs, and starts a new
history.

## 10. Quantization

A trained model is mostly numbers (its **weights**), normally stored with 32 bits each. **Quantization** stores them with fewer bits,
so the file gets 2 to 8 times smaller. The catch: rounding the numbers can make the detector a little worse.

```python
small = vanilla.quantize(model, "int8")       # a copy, about 4 times smaller
small.save("model-int8.vn", training=False)
```

| Format | Bits per weight | File | Quality |
|---|---|---|---|
| `fp16` (or `"half"`) | 16 | about 1/2 | practically the same |
| `bf16` | 16 | about 1/2 | practically the same |
| `int8` (or `"q8"`) | 8 | about 1/4 | usually a little lower |
| `int4` (or `"q4"`) | 4 | about 1/8 | can be clearly lower: train for it |

**Training for a small model.** Rounding a finished model to 4 bits can cost a lot. If the model trains *knowing* it will be rounded, it
learns weights that still work afterwards. That's quantization-aware training, and it's one option:

```python
model.train(data.train, validation=data.val, epochs=120, qat="int4")
```

The scores shown while training are already those of the rounded model.

**What it did on a real model:** the [pedestrian detector](#27-tutorial-a-pedestrian-detector), one training run each:

| Weights | File | val mAP50 (34 pictures) | test mAP50 (17 pictures) |
|---|---|---|---|
| float32 | 5.02 MB (9.95 MB with the engine's program, the default) | 0.901 | 0.849 |
| fp16 | 2.57 MB | 0.901 | 0.849 |
| bf16 | 2.57 MB | 0.901 | 0.846 |
| int8 | 1.34 MB | 0.901 | 0.838 |
| int4, rounded after training | 0.73 MB | 0.707 | 0.637 |
| **int4, trained with `qat="int4"`** | 0.73 MB | 0.897 | 0.815 |

`fp16` and `int8` cost little; `int4` needs `qat`. The test set is small, so a few points of difference are noise.

**In depth:**

- **Smaller is not faster:** vanilla still computes in float32.
- **Integer formats** are symmetric, with one scale per output channel; int4 picks the scale with the least squared error.
- **Biases and BatchNorm** stay float32.
- **Which format a model has:** `model.quantization`. Fine-tuning without `qat=` makes the model float32 again.

## 11. Measuring

### How good is it?

```python
result = vanilla.evaluate(model, data.test)
print(result.map50)          # e.g. 0.803
```

| Number | Meaning |
|---|---|
| `map50` | the main score, from 0 to 1; a box counts as right at an overlap (IoU) of at least 0.5 |
| `map50_95` | stricter: averaged over IoU 0.5 to 0.95, so boxes must also be tight |
| `precision_score` | of the boxes found, the share that were right |
| `recall` | of the real objects, the share found |
| `f1` | precision and recall in one number |
| `per_class` | the scores per class |

`vanilla.evaluate(model, dataset, device="auto", batch_size=8)`. A whole dataset is scored on its `val` part, so pass `data.test` (or
any part) to choose.

### The full report: size, speed and quality

```python
report = vanilla.benchmark(model, dataset=data.test)
report.save("bench.json")                    # or .csv
```

```text
eval    cpu (x86_64, avx, 2 threads) | input 320x320 | fp32
metric      value
parameters  1,233,426
model size  5.02 MB
FLOPs       0.953 G
latency     18.52 ± 0.55 ms (batch 1, forward pass)
FPS         54.0
throughput  54.7 img/s (batch 8)
images      17  (vn:pennfudan test)
mAP50       0.849
...
```

That's the pedestrian detector on a laptop CPU. **Latency** is the time for one picture, **FPS** pictures per second, and
**throughput** pictures per second in batches. Run it before and after training: speed and size stay the same, and the scores should go
up a lot.

`vanilla.benchmark(model, dataset=None, device="auto", compare=(), batch_size=8, seconds=2.0, verbose=True)` returns `parameters`,
`bytes`, `flops` (2 per multiply-add, in convolutions and dense layers), `latency_ms`, `latency_std`, `fps` and `throughput`. With a
dataset it adds `map50`, `map50_95`, `precision_score`, `recall`, `f1` and `per_class`.

### Comparing with PyTorch and onnxruntime

The same network with the same weights, timed in PyTorch and onnxruntime too (if they're installed), on the same number of threads:

```python
vanilla.benchmark(model, compare=["pytorch", "onnxruntime"])
```

| On a 2-thread laptop CPU, without AVX2 | ms per picture | largest difference from vanilla's outputs |
|---|---|---|
| vanilla | 18.4 ± 0.4 | |
| PyTorch 2.15 | 26.6 ± 0.9 | 1.1e-05 |
| onnxruntime | **14.2 ± 0.5** | 8.6e-06 |

onnxruntime is faster on that machine. Speed depends on the machine, so measure yours; it's one call.

**How the numbers are computed:** mAP is computed the COCO way (greedy matching, 101 recall points, at most 300 boxes a picture) and
tested against the official `pycocotools`. Precision, recall and F1 are taken at the score threshold with the best F1, at IoU 0.5.
Speed is the mean ± standard deviation after a warm-up.

## 12. Inference

**Inference** means using a trained detector: give it pictures, get back the objects it finds.

```python
detector = vanilla.load("model.vn")
run = detector.infer("photo.jpg")

found = run[0]
print(found.labels)      # ['person', 'person']
print(found.scores)      # [0.91, 0.84]: how sure it is, 0 to 1
print(found.boxes)       # [(120.4, 40.2, 260.1, 399.8), ...]: left, top, right, bottom, in pixels of the photo
```

**A folder, with pictures to look at:**

```python
run = detector.infer("photos/", output="results")
```

That writes `results/annotated/` (every picture with its boxes drawn on), `results/original/` (the pictures themselves) and
`results/predictions.json` (everything as data).

**Other inputs:**

```python
detector.infer(data, limit=8)        # 8 random test pictures of a dataset
detector.infer(picture_array)        # a NumPy array, height x width x 3, uint8
detector.infer(["a.jpg", "b.png"])   # a list of any of these
```

**Fewer or more boxes.** Only boxes scoring at least `conf` (default 0.25) are kept. Lower it to see more, less certain boxes; raise it
to keep only sure ones: `detector.infer("photo.jpg", conf=0.5)`.

`model.infer(source, output=None, conf=0.25, iou=0.45, max_det=300, limit=None, batch_size=8, device="auto")`:

| Option | Default | |
|---|---|---|
| `conf` | 0.25 | the lowest score kept |
| `iou` | 0.45 | boxes of one class that overlap more than this are merged into the best one |
| `max_det` | 300 | at most this many boxes per picture |
| `limit` | `None` | at most this many pictures (random ones, for a dataset) |
| `batch_size` | 8 | pictures computed together |

- **Result:** a list of results with `.boxes`, `.scores`, `.labels` and `.source`. `run.speed` is the milliseconds per picture for
  preparing, computing and decoding.
- **Resizing:** pictures are resized to the model's input size, keeping their shape (with grey borders). The boxes are mapped back to
  the original picture.
- **Speed:** the first call builds an optimised plan of the model, with BatchNorm folded in and layers fused. `VANILLA_PLAN=0` runs
  layer by layer instead.
- **Raw outputs:** `model.predict(x)` gives the outputs for a batch (values 0..1), a list with one map per level, to decode yourself
  (see [the head](#the-head)).
- **Video:** not supported yet. Extract the frames (`ffmpeg -i clip.mp4 frames/%05d.jpg`) and pass the folder.

## 13. Saving, loading, ONNX

```python
model.save("model.vn", training=False)
model = vanilla.load("model.vn")
vanilla.inspectModel("model.vn")       # name, classes, size, epochs, ... without loading it
```

One `.vn` file holds everything: the layers, the weights and the class names. You don't need your Python class to load it.
`training=False` leaves out what only matters for continuing training (such as the optimizer's state), so the file is smaller. Keep the
default, `training=True`, if you want to continue training later. `model.copy()` makes an independent copy in memory.

### ONNX: using the model elsewhere

ONNX is a standard format that many other programs and devices run.

```python
model.onnx("model.onnx")                  # this model
model.onnx("model.vn", "model.onnx")      # a saved one
```

- **The file:** opset 17. The input is `images` (any batch size, values 0..1); the outputs are `level0`, `level1`, ...
- **Metadata:** class names and strides are in its metadata. The decoding of [the head](#the-head) is not part of the file.
- **What's needed:** no `onnx` package. `DeformableConv2D` can't be exported, because ONNX has no such layer.

### The .vn format

A `.vn` file is [vanilla-core's own format](https://github.com/yixuanxu-ai/vanilla-core/blob/main/src/graph/vn.rs): a checksummed header,
then 64-byte-aligned chunks, each with its own CRC-32. vanilla writes:

| Chunk | |
|---|---|
| `META` | name, version, input, classes, strides and weight format, as text |
| `VALS` `WTAB` `IOMP` `PROG` `DATA` | the engine's optimised program (BatchNorm folded, float32 weights), so vanilla-core runs the file on its own |
| `vmdl` | vanilla's model: layers, flow, exact weights (in the model's format), class names and, in checkpoints, the training state. Lower-case tags are optional, so the engine skips it |

`model.save(path, training=True, engine="auto")`:

- **`engine="auto"`** includes the engine's program, except when the model is quantized (in float32 it would be most of the file), the
  file is a checkpoint, or a layer has no engine kernel (`DeformableConv2D`).
- **`engine=True`** insists on including it, and **`engine=False`** leaves it out.

| | The engine's program in the file? |
|---|---|
| a float32 model, `training=False` | yes (about twice the size) |
| a quantized model | no |
| checkpoints (`last.vn`, `best.vn`) | no |
| a model with `DeformableConv2D` | no |

- **Damage:** every part of the file has a checksum, so a damaged file is reported, never half-read.
- **Writing:** saving replaces a file in one step and never leaves a half-written file.
- **Old files:** files from vanilla 0.1 (`.vnl`, which were the `vmdl` part alone) still load, and an interrupted 0.1 run continues from
  its `last.vnl`.
- **The program alone:** `model.export_engine("out.vn")` writes just the engine's program. It's smaller, but vanilla can't train it again.

## 14. Errors

When something is wrong, vanilla stops at once and tells you four things:

```text
error   Conv2D has no option 'kernel_szie'.
why     its options are in_ch, out_ch, kernel_size, stride, dilation, padding, bias.
fix     did you mean 'kernel_size'?
at      model.py:12
```

**error** is what went wrong, **why** the rule that was broken, **fix** what to change, and **at** the line of *your* code that caused it.

### Common ones

**Channels that don't match:**

```text
error   Conv2D(16, 32): in_ch is 16, but the input has 3 channels.
why     the layer's in_ch must equal the channels of the tensor it receives.
fix     use nn.Conv2D(3, 32, ...), or change the layer before it to output 16 channels.
```

**A flat layer on a picture.** `Dense` works on a list of numbers, not a grid:

```text
error   Dense(32, 10) (fc): Dense needs a flat input, got (1, 32, 64, 64).
why     Dense multiplies a vector by a matrix.
fix     put nn.Flatten() or nn.GlobalAvgPool2D() before it.
```

**A missing annotation:**

```text
error   cat7.jpg has no annotation.
why     every image needs annotations/<name>.yml.
fix     create my-data/annotations/cat7.yml; with nothing in the picture: objects: []
```

**Typos in names** get a suggestion: `nn.Conv2d` → *did you mean nn.Conv2D?*

All errors are `vanilla.VanillaError`, more precisely one of `ShapeError`, `ConfigError`, `DataError`, `FormatError` or `EngineError`.
Each has `.message`, `.why`, `.fix` and `.at`. `VANILLA_TRACEBACK=1` shows Python's full traceback as well.

---

# Part 3: blocks

## 15. What blocks is

**blocks** is vanilla's package manager. It shares **blocks**: layers other people wrote, such as a convolution block, a residual stage
or a pyramid-pooling block, ready to put in your own model. It comes with vanilla (from 0.3), so there is nothing else to install.

- **Blocks, not models.** A package holds one or more blocks. `blocks.nn.Model` doesn't exist: the blocks tool is not a model marketplace, and you
  build models from the blocks with `vanilla.nn.Model`.
- **The registry**, where packages are found and published, is **<https://yixuanxu-ai.github.io/blocks/>**. It is laid out like
  pypi.org: search, a page per package with its README, blocks, versions and files.
- **Names** are `publisher/package@version`. The publisher is the GitHub account that uploaded the package.
- **A package file** is a `.blk`: the sources, a README and the metadata, checksummed.
- **Its old name.** Until the rename it was called *scoop* (pyvanilla 0.3.0). Everything made then keeps working: the `scoop`
  command (it says it is `blocks` now), `import vanilla.scoop as scoop` in published packages, `scoop.yml` (read as `blocks.yml`, with
  a warning), `.sop` files (the same format as `.blk`) and the `SCOOP_*` variables. Pulled packages and a saved login move to the new
  folder by themselves.

The whole round trip:

```bash
blocks pull yixuanxu-ai/conv-blocks@0.1.0      # use someone's blocks
blocks init my-blocks                          # start your own package
blocks build                                   # check it and make dist/my-blocks-0.1.0.blk
blocks upload dist/                            # publish it as <your GitHub name>/my-blocks@0.1.0
```

## 16. Using packages

### Pull

In a terminal, pull a package once:

```bash
blocks pull yixuanxu-ai/conv-blocks@0.1.0      # one version
blocks pull yixuanxu-ai/conv-blocks            # the latest release (pre-releases only if there is nothing else)
blocks pull a/x b/y@1.2.0                      # several at once
```

```text
blocks v0.3.0b1
Collecting yixuanxu-ai/conv-blocks@0.1.0
  Downloading conv-blocks-0.1.0.blk (2.8 kB)
  100%|████████████████████| 2.8/2.8 kB [00:00<00:00, 25.5 kB/s]
  Verifying sha256 ... ok
  Checking the code ... ok (4 blocks)
Installing collected packages: yixuanxu-ai/conv-blocks
Successfully installed yixuanxu-ai/conv-blocks@0.1.0
  use: blocks.ConvBlock, blocks.Bottleneck, blocks.CSPBlock, blocks.SPPF

blocks pulled 1/1 packages.
```

A pull downloads the `.blk`, checks its size and SHA-256 against the registry, checks the code again (see
[What a block may use](#22-what-a-block-may-use)), and installs it for your user. A package you already have prints
`Requirement already satisfied`. Pulling another version of the same package makes that version the one in use; the others stay
installed.

### Use

After a pull, the package's blocks are part of `blocks`, by name:

```python
import vanilla
import vanilla.nn as nn
import vanilla.blocks as blocks


class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="shapes", input=[3, 128, 128])
        self.backbone = nn.Sequential(
            blocks.ConvBlock(3, 16, stride=2),
            blocks.ConvBlock(16, 32, stride=2),
            blocks.CSPBlock(32, 32, n=1),
            blocks.ConvBlock(32, 64, stride=2),
            blocks.SPPF(64, 64),
        )
        self.head = nn.DetectionHead(in_ch=64)

    def forward(self, x):
        return self.head(self.backbone(x))


data = vanilla.data.load("vn:shapes")
model = Detector()
model.train(data.train, validation=data.val, epochs=30)
model.save("shapes.vn", training=False)
```

- **Pulled blocks are ordinary blocks:** they mix with `nn` layers, train, quantize and export like any other layer.
- **Saved models don't need the package:** a `.vn` file holds its layers, so it loads even where the package was never pulled.
- **Two packages with the same block name:** `blocks.ConvBlock` is then ambiguous, and the error says which packages have it. Choose with
  `blocks.get("yixuanxu-ai/conv-blocks").ConvBlock`, or `blocks.get("publisher/package@1.0.0")` for an exact version.
- **A block you haven't pulled:** the error suggests near names (*did you mean blocks.ConvBlock?*) or where to search.
- **In Python:** `blocks.pull("publisher/package@version")` pulls from a script and returns the package; its blocks are attributes
  (`pkg.ConvBlock`) and `pkg.blocks` lists them.

### List, remove, search

```text
$ blocks list
blocks v0.3.0b1
~/.local/share/vanilla/blocks
└── yixuanxu-ai/conv-blocks@0.1.0  ConvBlock, Bottleneck, CSPBlock, SPPF
1 package pulled.

$ blocks search conv
blocks v0.3.0b1
NAME                    | DESCRIPTION              | AUTHOR    | DATE       | VERSION | BLOCKS
yixuanxu-ai/conv-blocks | ConvBlock, Bottleneck, … | Yixuan Xu | 2026-12-27 | 0.1.0   | ConvBlock, Bottleneck, CSPBlock, SPPF
1 package found.

$ blocks remove yixuanxu-ai/conv-blocks          # every version; or publisher/package@version for one
```

Search matches package names, descriptions, authors, keywords and block names. The registry website has the same search, and
its discover page lists the blocks of the day (picked at random each day, the same for everyone), the top rated, trending, new and
rising packages.

### Update

```text
$ blocks outdated
PACKAGE                   VERSION  LATEST
yixuanxu-ai/conv-blocks   0.1.0    0.2.0
$ blocks update                                    # every pulled package; or: blocks update publisher/package
Updating yixuanxu-ai/conv-blocks: 0.1.0 -> 0.2.0
...
Successfully installed yixuanxu-ai/conv-blocks@0.2.0
```

`blocks update` pulls the newest release of each pulled package (`--pre` includes pre-releases). The old version stays on disk, so
`blocks pull publisher/package@<old>` goes back without a download.

### Rate

`blocks rate publisher/package 4 -m "Fast and well documented."` rates a package, 1 to 5 stars, with an optional review of at most
1000 characters. It needs a login, as uploads do. Each GitHub account has one rating per package: rating again replaces yours, and 0
stars takes it back. Accounts must be a week old, and publishers (and an organization's members) don't rate their own packages. The
package's page has the same stars: they open the rating as a GitHub issue.

### Where packages are kept

| System | Folder |
|---|---|
| Linux | `~/.local/share/vanilla/blocks` (or under `$XDG_DATA_HOME`) |
| macOS | `~/Library/Application Support/vanilla/blocks` |
| Windows | `%LOCALAPPDATA%\vanilla\blocks` |

`VANILLA_BLOCKS_HOME` puts them elsewhere. Each file's SHA-256 is checked again whenever a package is loaded, so a pulled package that
was changed on disk is reported.

## 17. Making a package

```bash
blocks init my-blocks          # writes blocks.yml, blocks.py and README.md here, to edit (nothing is overwritten)
```

A package is one or more **blocks**: classes that subclass `blocks.nn.Block`. `blocks.nn` is `vanilla.nn` without `Model`.

```python
import vanilla.blocks as blocks


class ConvBlock(blocks.nn.Block):
    """A 3x3 convolution, batch normalisation and SiLU."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = blocks.nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride, bias=False)
        self.bn = blocks.nn.BatchNorm(out_ch)
        self.act = blocks.nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Residual(blocks.nn.Block):
    """Two ConvBlocks with the input added back."""

    def __init__(self, ch):
        super().__init__()
        self.a = ConvBlock(ch, ch)
        self.b = ConvBlock(ch, ch)

    def forward(self, x):
        return x + self.b(self.a(x))
```

- **Blocks:** every public class that subclasses `blocks.nn.Block` (or `blocks.nn.Sequential`, or another block of the package) is a block
  of the package. Names start with a capital letter (CapWords, like `ConvBlock`); a name that starts with `_` stays private.
- **What users see:** the block's docstring and the options of its `__init__` are shown on the package's page and in `blocks build`.
- **Several files:** a package may have several source files, and they may import each other: `from . import layers`, or
  `from .layers import Conv`.
- **Reserved names:** a block can't use one of the blocks module's own names (`Block`, `Sequential`, `nn`, `pull`, `build`, `upload`, `login`,
  `logout`, `whoami`, `get`, `installed`, `remove`, `search`, `init`, `Package`, `BlocksError`, `ScoopError`).
- **The rules:** the code follows the rules in [What a block may use](#22-what-a-block-may-use). `blocks build` tells you the line if
  something isn't allowed.

## 18. blocks.yml

`blocks.yml` describes the package. It sits next to the sources.

```yaml
name: conv-blocks                  # lower case, digits and dashes, at most 64
version: 0.1.0                     # MAJOR.MINOR.PATCH, or 0.2.0b1 for a pre-release ("ver:" works too)
description: Convolution blocks for small detectors.
author: Your Name
source: blocks.py                  # or a list: [blocks.py, layers/more.py]
license: MIT
repo: https://github.com/you/conv-blocks
whitepaper: https://arxiv.org/abs/1911.11929
homepage: https://example.com
keywords: [conv, csp, detection]
readme: README.md                  # the default; shown on the package's page
vanilla: ">=0.3"                   # the vanilla it needs: >=, == or ~=
```

| Field | Required | |
|---|---|---|
| `name` | yes | the package's name; the full name is `<publisher>/<name>` |
| `version` (or `ver`) | yes | `1.2.3`, or with `a1`, `b1` or `rc1` for a pre-release |
| `description` | yes | one line, at most 200 characters; the README holds the rest |
| `author` | yes | at most 100 characters |
| `source` | yes | the Python files, as paths inside the package folder |
| `license` | | an SPDX name such as `MIT` or `Apache-2.0` |
| `repo`, `whitepaper`, `homepage` | | links, which must be `https://` |
| `keywords` | | at most 20, each at most 40 characters |
| `readme` | | default `README.md`, if there is one |
| `vanilla` | | the vanilla version required; `blocks pull` refuses an older vanilla, and says how to update |
| `logo` | | a picture shown beside the package in the registry's lists: PNG, JPEG or WebP, at most 512 KiB, 16 to 4096 pixels a side (square, 256 px, looks best) |
| `images` | | up to 6 pictures for the package's page, as for `logo`; the first is shown large, the rest as thumbnails |

The file is a simple form of YAML: `key: value`, `key: [a, b]`, or `key:` followed by `  - item` lines. `#` starts a comment, and values
may be quoted. Unknown fields, tabs and unclosed quotes are errors that give the line. A `LICENSE` file next to `blocks.yml` goes into
the package too.

## 19. Building

```text
$ blocks build
blocks v0.3.0b1
Building my-blocks@0.1.0 from ./blocks.yml
  Checking the code ... ok
  Importing the blocks ... ok

blocks notice my-blocks@0.1.0
blocks notice === Package contents ===
blocks notice    131B  README.md
blocks notice    645B  sop.json
blocks notice    448B  src/blocks.py
blocks notice === Blocks ===
blocks notice blocks.ConvBlock(in_ch, out_ch, stride=1)
blocks notice === Package details ===
blocks notice name:         my-blocks
blocks notice version:      0.1.0
blocks notice filename:     ./dist/my-blocks-0.1.0.blk
blocks notice package size: 1.1 kB
blocks notice sha256:       88a4d6f71e02c16fea805968c26e1965d12605c8bac4569ec5e772c4969ef375
blocks notice total files:  3

Successfully built ./dist/my-blocks-0.1.0.blk
  try it: blocks pull ./dist/my-blocks-0.1.0.blk    publish it: blocks upload ./dist
```

`blocks build [folder]` does four things:

1. Checks `blocks.yml` and the code (see [What a block may use](#22-what-a-block-may-use)).
2. Imports the blocks, to make sure they are real `blocks.nn.Block`s.
3. Writes **`build/<name>-<version>/`**: the files that go into the package, to look at.
4. Writes **`dist/<name>-<version>.blk`**: the package.

**Builds are reproducible:** the same sources always give the same bytes, and so the same SHA-256.

**Try it before uploading:** `blocks pull dist/my-blocks-0.1.0.blk` installs your file as `local/my-blocks`, so you can use
`blocks.ConvBlock` in a model exactly as others will.

**Limits:** a package is at most 1 MiB, each file at most 256 KiB, and at most 64 files. Packages hold source code, not weights.

### The .blk format

A `.blk` file is a zip archive written the same way every time (sorted entries, fixed dates):

| Entry | |
|---|---|
| `sop.json` | the metadata: blocks.yml's fields, the blocks (name, file, signature, docstring) and the SHA-256 of every other file |
| `src/<file>.py` | the sources |
| `README.md` | optional, shown on the registry |
| `LICENSE` | optional |

When a `.blk` is read (by `blocks pull` and by the registry), it's checked completely:

- only those entries, with no paths that climb out,
- every checksum,
- the code rules,
- a rebuild from its parts, whose list of blocks must match `sop.json`.

## 20. Logging in and API keys

Uploading needs a login. **blocks accounts are GitHub accounts**, so there is no password to make; packages are published under your
GitHub name.

```text
$ blocks login
Use your GitHub CLI login? [Y/n]
Logged in as you on https://github.com.
The key is saved for your user until 2027-01-10 (two weeks).
```

- **If the [GitHub CLI](https://cli.github.com) is logged in,** blocks offers to use its login.
- **Otherwise** it asks for an **API key**: a GitHub token with the `gist` and `public_repo` scopes. Make one at
  <https://github.com/settings/tokens/new?scopes=gist,public_repo&description=blocks>, or from the registry's Log in page. Give it an
  expiry.
- **Uploading while logged out:** `blocks upload` asks for a key, then saves it.
- **The key is checked when it's saved:** a wrong key, or one without those two scopes, is refused with what to fix.
- **It's forgotten after two weeks.** The saved key lasts 14 days; then blocks deletes it and warns `blocks WARN the saved key was two weeks
  old`, so log in again. `blocks whoami` shows who you are and when the key expires. `blocks logout` deletes it now.
- **It's private to you:** stored only readable by your user (mode 600) in `credentials.json`, in `~/.config/vanilla/blocks` on Linux,
  `~/Library/Application Support/vanilla/blocks` on macOS and `%APPDATA%\vanilla\blocks` on Windows. `VANILLA_BLOCKS_CONFIG` moves it.
- **CI and scripts:** set **`BLOCKS_API_KEY`**. A key from the environment is used as it is and never saved. `blocks login --key-stdin`
  reads a key from standard input (so it isn't in your shell history), and `--no-gh` skips the GitHub CLI question.

## 21. Uploading

```text
$ blocks upload dist/
blocks v0.3.0b1
Uploading distributions to https://yixuanxu-ai.github.io/blocks/ as you
Uploading my-blocks-0.1.0.blk
  100%|████████████████████| 1.1/1.1 kB [00:00<00:00, 9.8 kB/s]
  Waiting for the registry's checks (https://github.com/yixuanxu-ai/blocks/issues/7)
  Checks passed ... ok
+ you/my-blocks@0.1.0
View at:
https://yixuanxu-ai.github.io/blocks/p/you/my-blocks/0.1.0/

blocks published 1/1 packages.
```

`blocks upload [dist/]` publishes every `.blk` in the folder (or one file) as `<your GitHub name>/<name>@<version>`, with its
pictures (`dist/<name>-<version>.media/`, made by `blocks build` from `logo` and `images`; they stay out of the `.blk`).

- **Organizations:** `blocks upload dist/ --org my-lab` publishes as `my-lab/<name>@<version>`. Any GitHub organization can publish this
  way, with nothing to sign up for: the registry checks with GitHub that you are a **public** member of it. Each version's page says which
  member uploaded it.
- **Updating a package** is publishing a new version: raise `version`, build, upload. Users get it with `blocks update`.

- **Checked first:** every file is checked on your machine before anything is sent.
- **Speed:** publishing usually takes under a minute, and the package's page appears a minute or two later. If the registry hasn't
  answered after 5 minutes (`--wait 300`), blocks warns and points to the issue where the answer will appear.
- **A published version never changes.** Uploading the same version again is refused before anything is sent. To fix something, raise
  the version in `blocks.yml`, build and upload again.
- **Pre-releases** (`0.2.0b1`) are published like any version. `blocks pull publisher/package` without a version picks the latest
  release.
- **If the registry refuses a package,** the error gives its reason, why and fix, like every vanilla error.

## 22. What a block may use

A block's code may use:

- `vanilla.blocks` and `vanilla.nn` (the public layers: what [Layers](#6-layers) lists), and the package's own modules;
- the pure standard modules `math`, `typing`, `functools`, `itertools`, `collections` (and `collections.abc`), `dataclasses`, `enum`,
  `numbers` and `abc`, through their public names.

It may not use:

- **any other module:** no files, processes or network (`os`, `sys`, `subprocess`, `socket`, ...);
- `eval`, `exec`, `compile`, `__import__`, `open`, `input`, `globals`, `locals`, `vars`, `setattr`, `delattr`, `breakpoint`;
- **Python's internals:** dunder attributes such as `__class__`, `__globals__` and `__subclasses__` (`__init__`, `__name__`,
  `__doc__` and the like are fine), frame and generator attributes (`gi_frame`, `f_globals`, ...), or strings that name them;
- `getattr`/`hasattr` with anything but a plain attribute name in quotes (to choose an activation by name, use
  `blocks.nn.Activation(name)`);
- private attributes of other objects (`self._x` is fine, `other._x` is not);
- a module as a value (`s = blocks`): modules are only used as `module.name`;
- `global` or `nonlocal`;
- code at the top level beyond imports, classes, functions, constants and docstrings: nothing that runs when the package is imported;
- `Model`, from anywhere.

```text
$ blocks build
blocks ERR! blocks.py:15: `import os` is not allowed.
blocks ERR! why blocks packages hold layers only: vanilla.nn, vanilla.blocks, and the pure standard modules abc, collections, ...
```

## 23. How the registry works, and how safe it is

The registry has no server of its own. It is the website plus the GitHub repository
[yixuanxu-ai/blocks](https://github.com/yixuanxu-ai/blocks):

1. `blocks upload` puts the `.blk` in a **secret gist** of yours, and opens an **issue** titled `publish <you>/<name>@<version>` that
   names the gist, the size and the SHA-256.
2. A GitHub Actions workflow checks:
   - that the issue's author is the publisher in the title, and owns the gist;
   - that the file matches the size and SHA-256;
   - that the package passes the same checks as `blocks build` (the code is read, never run);
   - that the version is new.
3. It stores the file in the repository's `registry` branch, answers on the issue, closes it and rebuilds the website. Then
   `blocks upload` deletes the gist.

**The data is public:**

- `api/index.json` lists every package, at <https://yixuanxu-ai.github.io/blocks/api/index.json>.
- `api/<publisher>/<name>.json` gives each package's versions, hashes and metadata.
- `files/<publisher>/<name>/<name>-<version>.blk` are the files.

**Verified and unverified details.** The publisher is verified: it is the GitHub account that uploaded the package. Everything in
`blocks.yml` (author, license, links) is what the package says, and the package's page shows it under *Unverified details*, as
pypi.org does.

**How safe is a package?**

- **Checked three times:** the code passes the rules in [What a block may use](#22-what-a-block-may-use) at `blocks build`, when the
  registry receives it, and at `blocks pull`.
- **Checksums:** every download is checked against the registry's SHA-256, and files are checked again whenever a package is loaded.
- **Immutable:** published versions never change.

The rules are a **filter, not a sandbox**: they keep a block to layers, but can't prove a package harmless. As with any package
manager, pull packages from publishers you trust, and report anything suspicious in an
[issue](https://github.com/yixuanxu-ai/blocks/issues/new).

## 24. blocks commands, Python API and output

### Commands

| Command | |
|---|---|
| `blocks pull <publisher/package[@version]> ...` | download, check and install; without a version, the latest release. A path to a `.blk` installs it as `local/<name>` |
| `blocks list` | the pulled packages, with their blocks |
| `blocks remove <publisher/package[@version]> ...` | every version, or the one given |
| `blocks outdated` | the pulled packages that have a newer release |
| `blocks update [publisher/package ...] [--pre]` | pull the newest release of pulled packages (all, or those given) |
| `blocks rate <publisher/package> <0-5> [-m review]` | rate a package; 0 takes your rating back |
| `blocks search [text]` | search the registry |
| `blocks init <name> [folder]` | start a package: `blocks.yml`, `blocks.py`, `README.md` |
| `blocks build [folder]` | check and pack: `build/` and `dist/<name>-<version>.blk` |
| `blocks upload [dist/] [--wait 300] [--org <org>]` | publish under your GitHub name, or an organization you are a public member of |
| `blocks login [--key-stdin] [--no-gh]` | save a key for two weeks |
| `blocks logout` | forget the saved key |
| `blocks whoami` | who you are logged in as, and until when |
| `blocks --version` | |

`python -m vanilla.blocks ...` is the same as `blocks ...`. The exit status is 0 on success and 1 on an error. For `upload`, it is 2 when
the registry hasn't answered yet.

### Python API

```python
import vanilla.blocks as blocks

pkg = blocks.pull("yixuanxu-ai/conv-blocks@0.1.0")       # returns the package; quiet=True prints nothing
pkg.ConvBlock, pkg.blocks, pkg.version
blocks.ConvBlock                                          # a block of a pulled package, by name
blocks.get("yixuanxu-ai/conv-blocks")                     # a pulled package (the version in use, or @version)
blocks.installed()                                        # {"yixuanxu-ai/conv-blocks": "0.1.0"}
blocks.remove("yixuanxu-ai/conv-blocks")
blocks.outdated()                                         # {"yixuanxu-ai/conv-blocks": ("0.1.0", "0.2.0")}
blocks.update()                                           # or update("publisher/package", pre=True); returns what changed
blocks.rate("yixuanxu-ai/conv-blocks", 5, "Works well.")  # 0 stars takes it back
blocks.search("conv")                                     # a list of dicts from the registry's index
blocks.init("my-blocks", path=".")                        # the files it wrote
blocks.build(".")                                         # the path of the .blk
blocks.upload("dist", wait=300, org=None)                 # one result per file: {"ok": True, "url": ...}
blocks.login(key=None)                                    # the user name
blocks.logout(); blocks.whoami()                           # whoami: (user, expiry) or None
blocks.nn                                                 # vanilla.nn without Model
```

### Output

The blocks tool's output follows pip, npm and Chocolatey:

- **Chocolatey:** a version line first, and a tally last (`blocks pulled 1/1 packages.`, in green when everything worked, in red when not).
- **pip:** `Collecting` / `Downloading` / `Installing collected packages` / `Successfully installed`.
- **npm:** the build report as `blocks notice` lines, `list` as a tree, `search` as a table, `+ publisher/package@version` after
  publishing, and errors as `blocks ERR!` (white on red) with vanilla's *why* and *fix*. Warnings are `blocks WARN` (black on yellow).
- **The download bar** is vanilla's own: yellow while it runs, green when it's done.

Colour is used only on a terminal. `NO_COLOR` turns it off, and `FORCE_COLOR=1` turns it on anywhere (in CI logs, for example).
Terminals without Unicode get `#`, `+--` and `~` in place of the bar, tree and ellipsis.

### The blocks tool's environment variables

| Variable | |
|---|---|
| `BLOCKS_API_KEY` | an API key to use without saving it (for CI) |
| `VANILLA_BLOCKS_HOME` | where pulled packages are kept |
| `VANILLA_BLOCKS_CONFIG` | where the saved key is kept |
| `BLOCKS_REGISTRY` | another registry website (default `https://yixuanxu-ai.github.io/blocks/`) |
| `BLOCKS_REPO` | another registry repository (default `yixuanxu-ai/blocks`) |
| `BLOCKS_GITHUB_API` | another GitHub API address |
| `NO_COLOR`, `FORCE_COLOR` | colour off, or on |

---

# Part 4: reference

## 25. API reference

### `vanilla`

| | |
|---|---|
| `vanilla.load(path)` | a saved `.vn` (or 0.1 `.vnl`) model |
| `vanilla.inspect_model(path)`, `inspectModel` | what a file holds, without loading it |
| `vanilla.quantize(model, to)` | a copy with rounded weights: `"int8"`, `"int4"`, `"fp16"`, `"bf16"` (or `"q8"`, `"q4"`, `"half"`) |
| `vanilla.train(checkpoint, data, device="auto", epochs=None, checkpoints=None)` | continue a checkpoint |
| `vanilla.evaluate(model, dataset, device="auto", batch_size=8)` | quality only |
| `vanilla.benchmark(model, dataset=None, device="auto", compare=(), batch_size=8, seconds=2.0, verbose=True)` | size, speed and quality |
| `vanilla.zeros`, `ones`, `randn`, `tensor`, `manual_seed`, `enable_grad`, `no_grad` | tensors (see [Tensors](#tensors)) |
| `vanilla.nn`, `vanilla.data`, `vanilla.blocks` | layers, datasets, packages |
| `vanilla.VanillaError`, `ShapeError`, `ConfigError`, `DataError`, `FormatError`, `EngineError` | errors |

### `nn.Model`

`nn.Model(name=None, version="1.0.0", task="detect", input=None, epochs=None)`, called from your `__init__`.

| | |
|---|---|
| `model.train(train, validation=None, ...)` | see [Training](#changing-the-settings) |
| `model.fine_tune(...)`, `fineTune` | see [Fine-tuning](#9-fine-tuning) |
| `model.infer(source, ...)` | see [Inference](#12-inference) |
| `model.predict(x)` | raw outputs, one map per level, for a batch with values 0..1 |
| `model.save(path, training=True, engine="auto")` | see [Saving](#the-vn-format) |
| `model.onnx(output)`, `model.onnx(source, output)` | ONNX export |
| `model.export_engine(path)` | the engine's program alone |
| `model.summary()` | data sheet and layer table |
| `model.copy()` | an independent copy |
| `model.named_layers()`, `named_parameters()`, `parameters()`, `num_parameters` | the layers and weights |
| `model.classes`, `quantization`, `history` | |

### `vanilla.data`

| | |
|---|---|
| `load(path, split=None, seed=0)` | a folder with `images/` and `annotations/`, or `"vn:name"`; `split` defaults to `(0.7, 0.2, 0.1)` |
| `datasets()` | the built-in sets |
| `fetch("vn:name")` | download one now |
| `Dataset` | `.train`, `.val`, `.test`, `.all`, `.classes`; each part is indexable: `part[i]` is a dict with `image`, `boxes`, `labels`, `source` |

### Results

| | |
|---|---|
| `infer` | a list of results with `.boxes` (pixels), `.scores`, `.labels`, `.source`; the list's `.speed` |
| `evaluate`, `benchmark` | `.map50`, `.map50_95`, `.precision_score`, `.recall`, `.f1`, `.per_class`; `benchmark` adds `.parameters`, `.bytes`, `.flops`, `.latency_ms`, `.latency_std`, `.fps`, `.throughput` and `.save(path)` |
| `train` | the history: a list of dicts, one per epoch |

## 26. Environment variables

| Variable | |
|---|---|
| `VANILLA_DATASETS` | where built-in datasets are kept (default `~/.cache/vanilla/datasets`) |
| `VANILLA_CACHE` | the cache folder (default `~/.cache/vanilla`) |
| `VANILLA_THREADS` | CPU threads |
| `VANILLA_TRACEBACK=1` | full Python tracebacks with errors |
| `VANILLA_PLAN=0` | run models layer by layer instead of through the fused plan |
| `NO_COLOR` | plain output |
| `VANILLA_NO_NOTICE=1` | no deprecation notice when vanilla is imported |
| `BLOCKS_*`, `VANILLA_BLOCKS_*` | see [The blocks tool's environment variables](#the-blocks-tools-environment-variables) |

## 27. Tutorial: a pedestrian detector

[`examples/pedestrians.py`](https://github.com/yixuanxu-ai/vanilla/blob/main/examples/pedestrians.py) is a whole project in one file. It
uses the built-in Penn-Fudan street photos and a three-level detector, takes a baseline benchmark, trains, benchmarks again, exports to
ONNX and writes annotated predictions.

```python
class PedestrianDetector(nn.Model):
    def __init__(self):
        super().__init__(name="pedestrian-detector", version="1.0.0", task="detect",
                         input=(3, 320, 320), epochs=120)

        self.backbone = nn.Backbone(
            conv(3, 16, stride=2),                         # 0: 160
            conv(16, 32, stride=2),                        # 1: 80
            conv(32, 64, stride=2), conv(64, 64),          # 2, 3: 40, small people
            conv(64, 128, stride=2), conv(128, 128),       # 4, 5: 20, medium
            conv(128, 192, stride=2), conv(192, 192),      # 6, 7: 10, people close to the camera
            outputs=[3, 5, 7],
        )
        self.neck = nn.Neck(nn.FPN(in_ch=[64, 128, 192], out_ch=64), nn.PAN(ch=64))
        self.head = nn.DetectionHead(in_ch=64)             # counts the classes from the data (1: person)

    def forward(self, x):
        return self.head(self.neck(self.backbone(x)))
```

On a 2-thread laptop CPU it trained for 120 epochs in 23 minutes:

```text
lr      auto 0.0025 (range test 1e-05 -> 1 over 100 steps: learning starts at 0.00083, lowest loss at 0.14)
train   119 images, val 34 | cpu (x86_64, avx, 2 threads) | batch 16 | adamw lr 0.0025 | 1,233,426 trainable params
...
best    epoch 101: val_loss=2.585, mAP50=0.9008, mAP50-95=0.4929 (the model has these weights)
...
images      17  (vn:pennfudan test)
mAP50       0.849
mAP50-95    0.528
precision   0.872
recall      0.791
```

17 test pictures is a small set, so expect a few points of difference between runs with other seeds.

## 28. What is not here yet

- **GPUs and Modal.** `device=` accepts `"auto"` and `"cpu"`. The engine runs inference on NVIDIA GPUs, but vanilla has no GPU training.
- **Video and webcams.** Extract frames (`ffmpeg -i clip.mp4 frames/%05d.jpg`) and pass the folder to `infer`.
- **Larger built-in datasets** (COCO, VOC, Open Images, WIDER FACE...). Any dataset in the folder layout works.
- **Tasks other than detection.**
- **blocks:** packages hold blocks only, not trained weights or models, and a published version can't be withdrawn yet.

Asking for something that isn't here is an error that says so.

## 29. Glossary

| Word | Meaning |
|---|---|
| activation | a layer that bends the numbers (SiLU, ReLU, ...), so a model can learn more than straight-line rules |
| augmentation | random changes to the training pictures (flips, scaling, colour) so the model sees more variety |
| batch | the pictures (16 by default) looked at in one training step |
| BatchNorm | a layer that keeps the numbers in a good range |
| block | a group of layers used as one; shared with blocks |
| box | a rectangle around an object: left, top, right, bottom |
| channel | one of the grids of numbers a picture or map is made of |
| checkpoint | a copy saved during training, so you can stop and continue |
| class | what an object is |
| convolution | a layer that slides small filters over the picture to find patterns |
| dataset | pictures with their boxes and classes |
| epoch | one pass over the training pictures |
| fine-tuning | training a trained model further on new data |
| head | the last part of a detector: turns patterns into boxes, classes and scores |
| inference | using a trained detector on new pictures |
| IoU | how much two boxes overlap: the shared area divided by the area they cover together |
| layer | one step of a model |
| learning rate | how big each training adjustment is; vanilla picks it |
| loss | how wrong the model is; goes down while it learns |
| mAP | the score: 0 useless, 1 perfect |
| model | the detector: layers that turn a picture into boxes |
| package | a blocks file of blocks: `publisher/package@version` |
| publisher | the GitHub account that uploaded a blocks package |
| quantization | storing weights with fewer bits, for smaller files |
| `.blk` | a blocks package file |
| stride | how far a filter moves at each step; 2 halves the size |
| training | learning from examples |
| validation | checking on pictures the model does not learn from |
| `.vn` | vanilla's model file, which vanilla-core runs too |
| weights | the numbers a model learns |

## 30. Links and license

- vanilla: <https://github.com/yixuanxu-ai/vanilla>, website <https://yixuanxu-ai.github.io/vanilla/>, PyPI
  <https://pypi.org/project/pyvanilla/>
- The engine: <https://github.com/yixuanxu-ai/vanilla-core>
- The blocks registry: <https://yixuanxu-ai.github.io/blocks/>, repository <https://github.com/yixuanxu-ai/blocks>
- Problems and questions: <https://github.com/yixuanxu-ai/vanilla/issues>; a package problem:
  <https://github.com/yixuanxu-ai/blocks/issues>

vanilla and blocks are AGPL-3.0-or-later, like the engine. Each blocks package has its own license, given in its `blocks.yml`.
