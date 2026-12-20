# Inference

**Inference** means using a trained detector: give it pictures, get back the objects it finds.

## One picture

```python
detector = vanilla.load("model.vn")
run = detector.infer("photo.jpg")

found = run[0]
print(found.labels)      # ['person', 'person']
print(found.scores)      # [0.91, 0.84]: how sure it is, 0 to 1
print(found.boxes)       # [(120.4, 40.2, 260.1, 399.8), ...]: left, top, right, bottom, in pixels of the photo
```

## A folder, with pictures to look at

```python
run = detector.infer("photos/", output="results")
```

`results/annotated/` gets a copy of every picture with the boxes drawn on it, `results/original/` the pictures themselves, and
`results/predictions.json` everything as data.

![Boxes drawn by infer on a test picture of vn:shapes](assets/annotated-example.png)

## Other inputs

```python
detector.infer(data, limit=8)        # 8 random test pictures of a dataset
detector.infer(picture_array)        # a NumPy array, height x width x 3, uint8
detector.infer(["a.jpg", "b.png"])   # a list
```

## Fewer or more boxes

Each box has a score. Only boxes scoring at least `conf` are kept (default 0.25). Lower it to see more, less certain boxes; raise
it to keep only sure ones:

```python
detector.infer("photo.jpg", conf=0.5)
```

## In more detail

| Option | Default | |
|---|---|---|
| `conf` | 0.25 | the lowest score kept |
| `iou` | 0.45 | boxes of one class overlapping more than this are merged into the best one |
| `max_det` | 300 | at most this many boxes per picture |
| `batch_size` | 8 | pictures computed together |

- Pictures are resized to the model's input size, keeping their shape (with grey borders), and the boxes are mapped back to the original.
- The first call builds an optimised plan of the model (BatchNorm folded in, layers fused). `run.speed` gives the milliseconds per
  picture for preparing, computing and decoding.
- `model.predict(x)` gives the raw outputs for a batch, if you want to decode them yourself.
- Videos and webcams are not supported yet: extract the frames (`ffmpeg -i clip.mp4 frames/%05d.jpg`) and pass the folder.
