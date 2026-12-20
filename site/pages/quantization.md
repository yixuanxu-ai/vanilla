# Quantization

A trained model is mostly numbers (its **weights**), normally stored with 32 bits each. **Quantization** stores them with fewer bits,
so the file gets 2 to 8 times smaller. The catch: rounding the numbers can make the detector a little worse.

## Make a model smaller

```python
small = vanilla.quantize(model, "int8")       # about 4 times smaller
small.save("model-int8.vn", training=False)
```

| Format | Bits per weight | File | Quality |
|---|---|---|---|
| `fp16` | 16 | about 1/2 | practically the same |
| `bf16` | 16 | about 1/2 | practically the same |
| `int8` | 8 | about 1/4 | usually a little lower |
| `int4` | 4 | about 1/8 | can be clearly lower: train for it (below) |

## Training for a small model

Rounding a finished model to 4 bits can cost a lot. If the model trains *knowing* it will be rounded, it learns weights that still work
afterwards. That is quantization-aware training (QAT), and it's one option:

```python
model.train(data.train, validation=data.val, epochs=120, qat="int4")
```

The scores you see while training are already those of the rounded model.

## What it did on a real model

The pedestrian detector from the [tutorial](pedestrian-detector.html), one training run each, scored on 17 test photos (a small
set: a few points of difference is noise):

| Weights | File | test mAP50 |
|---|---|---|
| float32 (normal) | 5.02 MB | 0.849 |
| fp16 | 2.57 MB | 0.849 |
| bf16 | 2.57 MB | 0.846 |
| int8 | 1.34 MB | 0.838 |
| int4, rounded after training | 0.73 MB | 0.637 |
| **int4, trained with `qat="int4"`** | 0.73 MB | **0.815** |

So: `fp16` and `int8` are nearly free, and `int4` needs `qat`.

## In more detail

- Smaller files are **not faster**: vanilla still computes in float32.
- Integer formats use one scale per filter, symmetric around zero; int4 picks the scale with the least error. Biases and BatchNorm
  stay float32.
- `model.quantization` says which format a model has. Fine-tuning without `qat=` makes it float32 again.
- The float32 file in the table was saved with `engine=False`; by default a float32 model also carries the engine's own copy (see
  [Saving, loading, ONNX](files.html)).
