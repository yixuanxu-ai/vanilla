# Saving, loading, ONNX

## Save and load

```python
model.save("model.vn", training=False)
model = vanilla.load("model.vn")
```

One `.vn` file holds everything: the layers, the weights, and the class names. You don't need your Python class to load it.

`training=False` leaves out what only matters for continuing training (the optimizer's memory), so the file is smaller. Leave
it out (the default is `training=True`) if you want to continue training later.

To see what's in a file without loading it:

```python
vanilla.inspectModel("model.vn")       # name, classes, size, epochs trained, ...
```

## Using the model somewhere else: ONNX

ONNX is a standard format that many other programs and devices can run.

```python
model.onnx("model.vn", "model.onnx")
```

The ONNX file takes pictures as `images` (any number at once, values 0 to 1) and gives one output per level. Class names and the
details needed to read the outputs are in its metadata. `DeformableConv2D` can't be exported, because ONNX has no such layer.

## In more detail

A `.vn` file is [vanilla-core's own format](https://github.com/yixuanxu-ai/vanilla-core/blob/main/src/graph/vn.rs). A float32 model
saved with `training=False` also holds the engine's optimised program, so a program that uses vanilla-core on its own can run the
file as it is. vanilla's own part (layers, flow, exact weights, training state) sits in a section the engine skips.

| | Engine's program in the file? |
|---|---|
| float32 model, `training=False` | yes (about twice the size) |
| quantized model | no: it would be most of the file |
| checkpoints (`last.vn`, `best.vn`) | no |
| a model with `DeformableConv2D` | no: the engine has no kernel for it |

`engine=True` or `engine=False` in `save` decides yourself. Every part of the file has a checksum, so a damaged file is reported,
never half-read, and saving never leaves a half-written file. Files from vanilla 0.1 (`.vnl`) still load. The format is described
in the [reference](reference.html#files).
