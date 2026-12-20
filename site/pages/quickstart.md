# Quickstart

This page builds, trains, measures and uses an object detector in one file. On a laptop CPU it runs in about a minute.

## Install

```bash
pip install pyvanilla
```

The package is `pyvanilla` and the import is `vanilla`. Nothing else is installed with it. See [Install](install.html) for platforms and beta
releases.

## The whole program

{{include examples/quickstart.py}}

Run it with `python quickstart.py`. Here is what it printed on a 2-thread laptop CPU:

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

## Step by step

**1. Data.** `vanilla.data.load("vn:shapes")` makes 300 pictures of circles, squares and triangles the first time, and keeps them in
`~/.cache/vanilla/datasets`. `data.train`, `data.val` and `data.test` are a fixed 70 / 20 / 10 split, and `data.classes` lists the classes
it found. For your own pictures, use a folder with `images/` and `annotations/`: see [Data](data.html).

**2. The model.** `nn.Model` takes the input shape; `forward()` runs once when the model is created, so a shape mistake is reported at once,
at your line. `nn.DetectionHead` counts the classes when it meets the data. See [Models](models.html) and [Layers](layers.html).

**3. Training.** Before the first epoch a range test picks the learning rate; then warm-up, a cosine schedule, augmentation and an
average of the weights. The model ends with the weights of its best validation epoch. Pass `checkpoints="runs/x"` to be able to
continue after an interruption. See [Training](training.html).

**4. Measuring.** `vanilla.evaluate` gives mAP50, mAP50-95, precision and recall; `vanilla.benchmark` adds size, speed and a comparison
with PyTorch and onnxruntime. See [Benchmarking](benchmarking.html).

**5. Using it.** `model.save` writes one `.vn` file; `vanilla.load` needs no Python class. `infer` takes a picture, a folder, an array or a
dataset, and with `output=` writes the annotated pictures and `predictions.json`. See [Inference](inference.html) and
[Saving, loading, ONNX](files.html).

## Next

- [A pedestrian detector](pedestrian-detector.html): three scales, real photos, export to ONNX.
- [Fine-tuning](fine-tuning.html): start from a trained model.
- [Quantization](quantization.html): files 4 to 8 times smaller.
