# Models

A **model** is the detector itself: the layers that turn a picture into boxes. In vanilla a model is a Python class with two
parts:

- `__init__` lists the layers, like the parts in a kit,
- `forward()` says in which order the picture goes through them.

## Your first model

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

1. **`input=[3, 128, 128]`** is the picture size the model works on: 3 colour channels, 128 high, 128 wide. Any picture you give it
   later is resized to fit.
2. **Channels must match.** Each layer takes `in_ch` channels and makes `out_ch`. The next layer's `in_ch` must be the previous
   layer's `out_ch` (3 → 16, then 16 → 32). If they don't match, vanilla tells you which line to fix.
3. **The head counts the classes for you.** You don't write how many kinds of objects there are: it finds out from your data.

`model.summary()` prints every layer and the size of what comes out of it.

## Seeing the shapes

Every tensor (grid of numbers) has a `.shape`: `(pictures, channels, height, width)`. Call a layer on a tensor to see what it does:

```python
x = vanilla.zeros(1, 3, 64, 64)                     # one picture, 3 channels, 64 x 64
print(x.shape)                                      # (1, 3, 64, 64)

x = nn.Conv2D(3, 32, kernel_size=3)(x)
print(x.shape)                                      # (1, 32, 64, 64): more channels, same size

x = nn.Conv2D(32, 64, kernel_size=3, stride=2)(x)
print(x.shape)                                      # (1, 64, 32, 32): stride 2 halves the size
```

You can put `print(x.shape)` inside `forward()` too.

## A better building block

On its own, a convolution learns slowly. The usual recipe is convolution, then **BatchNorm** (keeps the numbers in a good range),
then an **activation** such as **SiLU** (lets the model learn curved, not just straight, rules). `nn.Sequential` chains them:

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

This is a good model to start with. The rest of this page is for when you want more.

## In more detail

### Small and large objects

Small objects are easiest to find in the early, detailed maps; big ones in the late, coarse maps. A detector can look at several
at once: `nn.Backbone` hands on the maps you list in `outputs=`, `nn.FPN` and `nn.PAN` mix them, and `nn.DetectionHead` predicts
on each.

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

The layers are named after their attributes and positions (`backbone.3`, `neck.0`, `head`). `model.summary()` prints those
names, and [fine-tuning](fine-tuning.html) uses them to freeze parts.

### Skips: reusing an earlier result

`forward()` is ordinary Python, so you can keep a result in a variable and use it again. `nn.concat(a, b)` stacks two maps'
channels; `a + b` (or `nn.add`) adds maps of the same shape.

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

### Your own layers

Write a layer once as an `nn.Block` (the same pattern, without the model's settings) and use it like a built-in one.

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

A saved model loads without your classes: the file holds the layers and the order they run in.

### Convolution options

Every convolution takes `in_ch, out_ch, kernel_size, stride=1, dilation=1, padding="same"`.

| Option | Meaning |
|---|---|
| `kernel_size` | the filter's size: `3` means 3 x 3, `(1, 5)` is 1 high and 5 wide |
| `stride` | how far the filter moves each step; `2` halves the size |
| `dilation` | gaps between the filter's taps, to see wider with the same cost |
| `padding` | `"same"`: the output is `size / stride` (rounded up); `"valid"`: no border, slightly smaller output |

Every layer, with an example, is on the [Layers](layers.html) page.
