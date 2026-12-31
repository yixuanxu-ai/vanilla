<p align="center">
  <img src="https://raw.githubusercontent.com/yixuanxu-ai/vanilla/main/assets/vanilla-banner.png" alt="vanilla" width="420">
</p>

# vanilla

**Vanilla** is a machine learning framework: build, train, fine-tune, measure and run convolutional object detectors,
on its own compute engine ([vanilla-core](https://github.com/yixuanxu-ai/vanilla-core), written in Rust), with no dependencies.

```bash
pip install pyvanilla
```

> [!WARNING]
> This version of Vanilla is going to be deprecated. A new API frontend will be made as a following update.
> Read more at: https://yixuan.bot.nu/blog/post/?vanillas-new-api

```python
import vanilla
import vanilla.nn as nn
```

> **0.1 runs on the CPU.** GPU and Modal training, video, webcams and the larger built-in datasets are planned and not
> in this release; asking for them is an error that says so. See [what is not here yet](#what-is-not-here-yet).

Contents: [Why](#why-vanilla) · [Install](#install) · [Models](#models) · [Data](#data) · [Training](#training) ·
[Quantization](#quantization) · [Fine-tuning](#fine-tuning) · [Benchmarking](#benchmarking) · [Inference](#inference) ·
[Saving and ONNX](#saving-loading-onnx) · [Errors](#errors-that-tell-you-the-fix) · [Full example](#full-example-a-pedestrian-detector)

New to machine learning? The website explains every idea in plain words, then has a quickstart and the full documentation: **<https://yixuanxu-ai.github.io/vanilla/>**.

Everything about vanilla and blocks in one file, from the basics to every option: **[docs.md](https://github.com/yixuanxu-ai/vanilla/blob/main/docs.md)**.

Every option of every function is in [docs/reference.md](https://github.com/yixuanxu-ai/vanilla/blob/main/docs/reference.md), every layer in
[docs/layers.md](https://github.com/yixuanxu-ai/vanilla/blob/main/docs/layers.md).

## Why vanilla

| You want | vanilla gives you |
|---|---|
| No dependencies | one wheel of about 1 MB. Reading and writing JPEG and PNG is built in; NumPy is optional. |
| Models you can read | a model is a class, the way it is in PyTorch: layers in `__init__`, the flow in `forward()`. |
| No silent quality loss | everything is computed in float32, and the tests check gradients against float64 PyTorch. `vanilla.benchmark(..., compare=["pytorch"])` runs the identical network in PyTorch and reports the largest difference. |
| Training without tuning | `model.train(train, validation, epochs)`: the learning rate, augmentation, averaged weights, early stopping and checkpoints are predefined, and every one can be changed by name. |
| Training that survives | Ctrl+C, `kill` or a crash: run the script again and it continues at the same step, bit for bit. |
| Simple datasets | a folder of images and a folder of matching YAML files. |
| Errors you can act on | what went wrong, why, the fix, and the line of *your* code. |
| To ship the result | one `.vn` file, which vanilla-core also runs on its own, or ONNX for any other runtime. |

## Install

```bash
pip install pyvanilla
```

The package is **pyvanilla**, the import is `vanilla`. PyPI also has an unrelated package called `vanilla` that uses the same
import name: don't install both.

Wheels: Linux (x86_64, aarch64), macOS (Apple silicon, Intel) and Windows (x86_64), Python 3.9 and later. Elsewhere, pip builds it
from source with [Rust](https://rustup.rs).

**Beta releases** come from this repository's own index (the [`simple`](https://github.com/yixuanxu-ai/vanilla/tree/simple) branch):

```bash
pip install --pre pyvanilla --index-url https://yixuanxu-ai.github.io/vanilla/
```

## Models

Layers are created in `__init__` (after `super().__init__()`), and `forward()` says how the picture flows through them.
A whole model is an `nn.Model`, a custom layer an `nn.Block`, a chain of layers an `nn.Sequential`.

```python
def conv(in_ch, out_ch, stride=1):
    return nn.Sequential(
        nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride),
        nn.BatchNorm(out_ch),
        nn.SiLU(),
    )


class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="shapes", task="detect", input=[3, 64, 64])

        self.stage1 = conv(3, 16, stride=2)         # (16, 32, 32)
        self.stage2 = conv(16, 32, stride=2)        # (32, 16, 16)
        self.stage3 = conv(32, 64, stride=2)        # (64, 8, 8)
        self.head = nn.DetectionHead(in_ch=64)      # classes are counted from the data

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


model = Detector()
model.summary()
```

Convolutions take `in_ch, out_ch, kernel_size, stride=1, dilation=1, padding="same"`. Layers can be called on a tensor, inside
`forward()` or outside, and every tensor has a shape:

```python
x = vanilla.zeros(1, 3, 64, 64)
x = nn.Conv2D(3, 32, kernel_size=3, stride=2)(x)
print(x.shape)                                      # (1, 32, 32, 32)
```

### Skips, concat, add

`forward()` is ordinary Python: keep a variable and use it again.

```python
class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="skip-demo", task="detect", input=(3, 256, 256))

        self.down1 = conv(3, 32, stride=2)
        self.down2 = conv(32, 64, stride=2)
        self.reduce = nn.Conv2D(64, 32, kernel_size=1)
        self.up = nn.Upsample2D(2)
        self.fuse = conv(64, 64)
        self.head = nn.DetectionHead(in_ch=64, classes=3)

    def forward(self, x):
        p3 = self.down1(x)                      # (1, 32, 128, 128)
        p4 = self.down2(p3)                     # (1, 64, 64, 64)
        up = self.up(self.reduce(p4))           # (1, 32, 128, 128)
        x = nn.concat(p3, up)                   # (1, 64, 128, 128)
        x = x + self.fuse(x)                    # a residual
        return self.head(x)
```

### Your own layers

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

A saved model loads without your classes: the file holds the layers and the flow between them.

### What's in the box

| Kind | Members |
|---|---|
| Base classes | `nn.Model`, `nn.Block`, `nn.Sequential` |
| Convolution | `Conv2D`, `DepthwiseConv2D`, `SeparableConv2D`, `GroupConv2D`, `TransposedConv2D`, `DeformableConv2D` |
| Normalisation, activation | `BatchNorm`, `ReLU`, `ReLU6`, `LeakyReLU`, `SiLU`, `Sigmoid`, `Tanh`, `GELU`, `Activation("name")` |
| Pooling, shape | `MaxPool2D`, `AvgPool2D`, `GlobalAvgPool2D`, `Upsample2D`, `Flatten`, `Dense`, `Dropout` |
| Composition | `Backbone`, `Neck`, `FPN`, `PAN`, `concat`, `add` |
| Head | `DetectionHead` |

## Data

A dataset is a folder with two subfolders. Every image has an annotation file with the same name:

```text
dataset/
├── images/        1.png, 2.jpg, ...
└── annotations/   1.yml, 2.yml, ...
```

```yaml
objects:
  - class: person
    box: [120, 40, 260, 400]      # x1, y1, x2, y2 in pixels
```

An image with nothing in it has `objects: []`.

```python
data = vanilla.data.load("dataset/")
data.train, data.val, data.test, data.classes
data.train[0]               # {"image": HxWx3 uint8, "boxes": [(class, x1, y1, x2, y2), ...] in 0..1, ...}
```

Classes are discovered from the annotations, and images are split 70 / 20 / 10 with a fixed shuffle. An image without an annotation, or the
reverse, is an error that names the file.

Built-in datasets are downloaded when first needed, checked against a SHA-256, and kept in `~/.cache/vanilla/datasets`:

| | |
|---|---|
| `vn:shapes` | 300 generated pictures, nothing to download |
| `vn:pennfudan` | 170 street photos with pedestrians, 51 MB |
| `vn:coco128` | 128 COCO photos, 80 classes, 7 MB: checks a pipeline, too small to learn from |

## Training

```python
history = model.train(data.train, validation=data.val, epochs=120, checkpoints="runs/main")
```

The learning rate comes from a range test before the first epoch, then warms up, follows a cosine, and is halved when the
validation loss stops improving. Change anything by name:

```python
model.train(data.train, validation=data.val, epochs=50,
            batchSize=32, learningRate=2e-3, optimizer="sgd",
            augment={"flip": 0},             # e.g. digits must not be mirrored
            patience=50,                     # early stopping; None turns it off
            graph=True)                      # draw the loss curves in the terminal
```

`last.vn` is written every epoch and every ten minutes, `best.vn` when validation improves. Each is a complete model and its
training state, and saving never leaves a half-written file. After an interruption run the script again, or:

```python
vanilla.train("runs/main/last.vn", data)
```

The result is bit-identical to a run that never stopped, on the same machine (tested, with and without augmentation).

Pictures are decoded once and kept in memory when they fit in half of it; otherwise a shuffled chunk at a time
(`mode="chunk"`). The batches are the same either way.

## Quantization

```python
small = vanilla.quantize(model, "int8")                    # round a trained model
model.train(..., qat="int4")                               # or train for it
```

Formats: `int8`, `int4` (one scale per filter), `fp16`, `bf16`.

The pedestrian detector from the [full example](#full-example-a-pedestrian-detector), one training run each:

| Weights | File | val mAP50 (34 pictures) | test mAP50 (17 pictures) |
|---|---|---|---|
| float32 | 5.02 MB (9.95 MB with the engine's program, the default) | 0.901 | 0.849 |
| fp16 | 2.57 MB | 0.901 | 0.849 |
| bf16 | 2.57 MB | 0.901 | 0.846 |
| int8 | 1.34 MB | 0.901 | 0.838 |
| int4, rounded after training | 0.73 MB | 0.707 | 0.637 |
| **int4, trained with `qat="int4"`** | 0.73 MB | 0.897 | 0.815 |

Rounding to fp16 or int8 costs little; int4 needs `qat`.

Quantized weights make the **file** smaller. The model still computes in float32, so it is not faster.

## Fine-tuning

```python
base = vanilla.load("runs/main/best.vn")
base.fineTune(mine.train, validation=mine.val, epochs=30, freeze=["backbone"])
```

With different classes only the outputs for new classes start from zero. Frozen layers stay bit for bit the same. Paths are the ones
`model.summary()` prints.

## Benchmarking

```python
ev = vanilla.benchmark(model, dataset=data.test, compare=["pytorch", "onnxruntime"])
ev.map50, ev.map50_95, ev.precision_score, ev.recall, ev.fps
ev.save("bench.json")
```

The pedestrian detector below (1.2 M parameters, 320x320), one picture at a time, float32, all on the same 2 threads of a laptop CPU
without AVX2:

| | ms per picture | largest difference from vanilla's outputs |
|---|---|---|
| vanilla | 18.4 ± 0.4 | |
| PyTorch 2.15 | 26.6 ± 0.9 | 1.1e-05 |
| onnxruntime | **14.2 ± 0.5** | 8.6e-06 |

onnxruntime is faster on this machine. The comparison is one call, so measure yours.

mAP is computed the COCO way, and tested against `pycocotools`.

## Inference

```python
detector = vanilla.load("model.vn")
run = detector.infer("photo.jpg")
run = detector.infer("photos/", output="results")       # original/, annotated/, predictions.json
run = detector.infer(array)                             # HxWx3 uint8

run[0].boxes, run[0].scores, run[0].labels              # pixels of the original picture
run.speed                                               # ms per picture
```

`model.predict(x)` gives the raw outputs.

## Saving, loading, ONNX

```python
model.save("model.vn", training=False)                 # without the training state: smaller
model = vanilla.load("model.vn")
vanilla.inspectModel("model.vn")
model.onnx("model.vn", "model.onnx")                   # opset 17, any batch size
```

A `.vn` file is vanilla-core's own format. A float32 model saved with `training=False` also holds the engine's optimized program,
so a program that uses vanilla-core alone can run the file as it is. vanilla's layers, flow and training state are in a section
the engine skips. Quantized models leave the program out (it would be most of the file), and so do checkpoints; `engine=True` or
`engine=False` decides. Every part of the file has a checksum. Files from vanilla 0.1 (`.vnl`) still load.

The ONNX export needs no `onnx` package; `DeformableConv2D` cannot be exported.

## Errors that tell you the fix

```
error   Conv2D has no option 'kernel_szie'.
why     its options are in_ch, out_ch, kernel_size, stride, dilation, padding, bias.
fix     did you mean 'kernel_size'?
at      model.py:12
```

Shapes are checked when the model is created, by running `forward()` once. `VANILLA_TRACEBACK=1` shows the full traceback.

## Sharing blocks: blocks

blocks, vanilla's package manager, comes with it. It shares blocks (layers), not models. The registry is
<https://blocks.yixuan.bot.nu/>.

```bash
blocks pull yixuanxu-ai/conv-blocks@0.1.0
```

```python
import vanilla.blocks as blocks

stem = blocks.ConvBlock(3, 16, stride=2)        # a block from the pulled package, in any model
```

To share your own, write classes that subclass `blocks.nn.Block`, describe them in `blocks.yml`, then run `blocks build` (it writes
`build/` and `dist/<name>-<version>.blk`) and `blocks upload dist/`. Uploads need a registry account (`blocks signup`); `blocks login` saves its key for
two weeks. See [the blocks page](https://yixuanxu-ai.github.io/vanilla/blocks.html).

## Full example: a pedestrian detector

[examples/pedestrians.py](https://github.com/yixuanxu-ai/vanilla/blob/main/examples/pedestrians.py) is a whole project in one file: a built-in dataset, a
three-level detector, a baseline, training, a second benchmark, export and annotated predictions.

On that laptop CPU it trained for 120 epochs in 23 minutes:

```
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

17 test pictures is a small set: expect a few points of difference between runs with other seeds.

## What is not here yet

- **GPUs and Modal.** `device=` accepts `"auto"` and `"cpu"`. The engine runs inference on NVIDIA GPUs, but has no GPU training.
- **Video and webcams.** Extract frames (`ffmpeg -i clip.mp4 frames/%05d.jpg`) and pass the folder to `infer`.
- **Larger built-in datasets** (COCO, VOC, Open Images, WIDER FACE...). Any dataset in the folder layout works.
- **Tasks other than detection.**

## License

AGPL-3.0-or-later, like the engine.
