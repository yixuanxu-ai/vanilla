# Reference

Options are written in snake_case; camelCase (`batchSize`, `learningRate`) is accepted everywhere. A misspelt option is
an error that suggests the right one. Layers are in [layers.md](layers.md).

## Tensors

`vanilla.zeros(*shape)`, `ones(*shape)`, `randn(*shape)`, `tensor(data, requires_grad=False)`: float32.
`manual_seed(n)` makes weight initialisation and `randn` repeatable.

`x.shape`, `x.ndim`, `x.size`, `x.tolist()`, `x.item()`, `x.numpy()` (also `numpy.asarray(x)`).

For your own training loops: inside `with vanilla.enable_grad():` operations are recorded; then `loss.backward()`,
`p.grad`, `p.zero_grad()`.

## `nn.Model(name=None, version="1.0.0", task="detect", input=None, epochs=None)`

Called from your `__init__`. `input` is `[3, height, width]`, the size pictures are letterboxed to. `epochs` is the
default for `train`.

| | |
|---|---|
| `model.summary()` | data sheet and layer table |
| `model.named_layers()`, `named_parameters()`, `parameters()`, `num_parameters` | |
| `model.classes`, `quantization`, `history` | |
| `model.predict(x)` | raw outputs, a list with one map per level, for a batch with values 0..1 |
| `model.copy()` | an independent copy |

## `vanilla.data`

`load(path, split=None, seed=0)`: a folder with `images/` and `annotations/`, or `"vn:name"`. `split` is the shares of
train, val and test (default 0.7, 0.2, 0.1). Returns a `Dataset` with `.train`, `.val`, `.test`, `.all`,
`.classes`.

`split[i]` is a dict: `image` (an `Image`: `.shape`, `.save(path)`, `numpy.asarray(image)`), `boxes`
(`(class, x1, y1, x2, y2)`, coordinates 0..1), `labels`, `source`.

`datasets()` lists the built-in sets, `fetch("vn:name")` downloads one.

### Annotation files

`objects:` is a list; each object has `class` and `box: [x1, y1, x2, y2]` in pixels. Comments, quoted names, `{class: x, box: [...]}`
and extra keys are fine. Anything else is an error with the file and line.

## `model.train(train, validation=None, ...)`

| Option | Default | |
|---|---|---|
| `epochs` | the model's | |
| `device` | `"auto"` | `"auto"` or `"cpu"` |
| `checkpoints` | `None` | folder for `last.vn`, `best.vn`, `epoch_N.vn` |
| `batch_size` | 16 | |
| `learning_rate` | `"auto"` | range test, and halving when the validation loss stalls; or a number |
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
| `qat` | `None` | `"int8"`/`"q8"`, `"int4"`/`"q4"`, `"fp16"`/`"half"`, `"bf16"` |
| `mode` | `"auto"` | `"fast"`: all pictures in memory; `"chunk"`: part at a time |
| `chunk_size` | `"auto"` | pictures per chunk, or a size like `"2GB"` |
| `seed` | 0 | shuffling, augmentation and dropout |
| `resume` | `True` | continue from the model's own state, or from an interrupted `last.vn` of the same model in `checkpoints` |

Returns the history, one dict per epoch: `epoch`, `loss`, `box_loss`, `object_loss`, `class_loss`, `lr`, `seconds`,
`imagesPerSecond`, and with validation `val_loss`, `val_mAP50`, `val_mAP50_95`, `val_precision`, `val_recall`.

The model ends with the weights of its best epoch: highest mAP50-95, then lowest validation loss. Without
validation, with the last ones. Gradients are clipped to a norm of 10.

**The automatic rate** is 3 × the rate at which the loss starts to fall, at most a tenth of the rate with the lowest loss, and at most 0.01
(AdamW) or 0.1 (SGD). When the loss never falls clearly, as in a model that is already trained, it is a tenth of the rate at which the
loss starts to climb. The weights are put back after the test.

**The loss.** 5 × (1 − CIoU) for boxes, and binary cross-entropy for objectness (the target is the box's IoU) and classes, each divided by
the number of responsible cells. An object belongs to the level whose stride fits its size, and to any other level
within a factor of 2, at the cells within 1.5 strides of its centre and inside its box. A contested cell takes the smaller object.

`model.fine_tune(...)` (or `fineTune`) has the same options plus `freeze=[paths]`, defaults to 30 epochs, starts a new history
and limits the automatic rate to 1e-3.

`vanilla.train(checkpoint, data, device="auto", epochs=None, checkpoints=None)` continues a checkpoint with its
saved settings, and returns the model.

## Quantization

`vanilla.quantize(model, to)` returns a copy with rounded weights. Integers are symmetric with one scale per output
channel; int4 picks the scale with the least squared error. Biases and BatchNorm stay float32. A quantized
model is *stored* small and *computed* in float32: it is not faster.

## Measuring

`vanilla.benchmark(model, dataset=None, device="auto", compare=(), batch_size=8, seconds=2.0, verbose=True)` returns a report:
`parameters`, `bytes`, `flops` (2 per multiply-add, convolutions and dense layers), `latency_ms`, `latency_std`, `fps`, `throughput`, and with a dataset `map50`,
`map50_95`, `precision_score`, `recall`, `f1`, `per_class`. `compare` takes `"pytorch"` and `"onnxruntime"` (both run the
same weights on the same number of threads). `report.save("x.json")` or `.csv`.

`vanilla.evaluate(model, dataset)` measures only quality.

A dataset is scored on its `val` split; pass `data.test` to choose. mAP is COCO's (greedy matching, 101 recall points, at most 300
boxes a picture). Precision, recall and F1 are at the score with the best F1, at IoU 0.5.

## `model.infer(source, output=None, conf=0.25, iou=0.45, max_det=300, limit=None, batch_size=8, device="auto")`

`source`: a picture, a folder, an HxWx3 uint8 array, a dataset (its test split) or a list of these. Returns a list
of results with `.boxes` (pixels of the original picture), `.scores`, `.labels`, `.source`, and `run.speed` in ms per
picture. `output` writes `original/`, `annotated/` and `predictions.json`.

## Files

`model.save(path, training=True, engine="auto")`, `vanilla.load(path)`, `vanilla.inspect_model(path)` (or `inspectModel`).

A `.vn` file is [vanilla-core's format](https://github.com/yixuanxu-ai/vanilla-core/blob/main/src/graph/vn.rs): a checksummed header and
64-byte-aligned chunks, each with its own CRC-32. vanilla writes:

| Chunk | |
|---|---|
| `META` | name, version, input, classes, strides and weight format, as text |
| `VALS` `WTAB` `IOMP` `PROG` `DATA` | the engine's optimized program (BatchNorm folded, float32 weights), so vanilla-core runs the file on its own |
| `vmdl` | vanilla's model: layers, flow, exact weights (in the model's format), class names and, in checkpoints, the training state. Lower-case tags are optional, so the engine skips it |

`engine="auto"` includes the program unless the model is quantized (in float32 it would be most of the file), the file is a
checkpoint, or a layer has no engine kernel (`DeformableConv2D`). `engine=True` insists, `engine=False` leaves it out.
Saving replaces a file in one step. Files from vanilla 0.1 (`.vnl`, which were the `vmdl` part alone) still load, and an
interrupted 0.1 run continues from its `last.vnl`.

`model.onnx("out.onnx")` exports the model, `model.onnx("in.vn", "out.onnx")` a saved one: opset 17, input
`images` (any batch size, values 0..1), outputs `level0`, `level1`, ... The decoding in [layers.md](layers.md#the-head) is not part of the file;
class names and strides are in its metadata.

`model.export_engine("out.vn")` writes the engine's program alone: smaller, but vanilla cannot train it again.

## Errors

All are `vanilla.VanillaError`, with `.message`, `.why`, `.fix`, `.at`: `ShapeError`, `ConfigError`, `DataError`,
`FormatError`, `EngineError`.

## Environment

| Variable | |
|---|---|
| `VANILLA_DATASETS` | where built-in datasets are kept (default `~/.cache/vanilla/datasets`) |
| `VANILLA_CACHE` | the cache folder (default `~/.cache/vanilla`) |
| `VANILLA_THREADS` | CPU threads |
| `VANILLA_TRACEBACK=1` | full tracebacks |
| `VANILLA_PLAN=0` | run models layer by layer instead of through the fused plan |
| `NO_COLOR` | plain output |
