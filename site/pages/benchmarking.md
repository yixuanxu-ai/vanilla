# Benchmarking

After training you want to know two things: **how good** the detector is, and **how fast and big** it is.

## How good is it?

```python
result = vanilla.evaluate(model, data.test)
print(result.map50)          # e.g. 0.803
```

`data.test` holds pictures the model never saw, so this is an honest score. The numbers:

| Number | Meaning |
|---|---|
| `map50` | the main score, from 0 (useless) to 1 (perfect). A box counts as right when it overlaps the real one by at least half |
| `map50_95` | stricter: the boxes must also be tight |
| `precision_score` | of the boxes it found, the share that were right |
| `recall` | of the real objects, the share it found |

More about these on [Object detection, explained](basics.html#how-good-is-it-map).

## The full report

`vanilla.benchmark` measures everything at once: size, speed, and (with a dataset) the scores.

```python
report = vanilla.benchmark(model, dataset=data.test)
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

That is the pedestrian detector from the [tutorial](pedestrian-detector.html), on a laptop CPU. **Latency** is the time for one
picture; **FPS** is pictures per second.

Run it before training and after: speed and size stay the same, the scores should go up a lot.

`report.save("bench.json")` (or `.csv`) keeps the numbers.

## Comparing with other libraries

The same network, with the same weights, timed in PyTorch and onnxruntime too (if they are installed):

```python
vanilla.benchmark(model, compare=["pytorch", "onnxruntime"])
```

On that laptop: vanilla 18.4 ms per picture, PyTorch 26.6 ms, onnxruntime 14.2 ms. The outputs agreed to about 0.00001. Speed
depends on the machine, so measure yours.

## In more detail

- A whole dataset is scored on its `val` part; pass `data.test` (or any part) to choose.
- mAP is computed the way COCO does it (101 recall points, at most 300 boxes a picture), and tested against the official `pycocotools`.
- Precision, recall and F1 are taken at the score threshold where F1 is best.
- Speed is the mean ± standard deviation after a warm-up.
